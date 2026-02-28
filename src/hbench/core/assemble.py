"""Global assembly routines with symmetric hanging-node projection (Eq. 8,
Wang, de Sturler & Paulino 2010)."""
import numpy as np
import jax.numpy as jnp
from scipy import sparse
from collections import defaultdict
from .stiffness import compute_all_stiffness


# ------------------------------------------------------------------
# Hanging-node detection (unchanged)
# ------------------------------------------------------------------

def _find_hanging_node_constraints(
    mesh_nodes: np.ndarray,
    mesh_elems: np.ndarray,
    tol: float = 1e-10,
    decimals: int = 12,
) -> dict[int, dict[int, float]]:
    """
    Detect hanging nodes and return linear constraints.

    Returns
    -------
    dict:
        slave_node -> {master_node: weight, ...}
        such that u_slave = sum(weight_i * u_master_i), component-wise.
    """
    n_nodes = len(mesh_nodes)
    if n_nodes == 0 or len(mesh_elems) == 0:
        return {}

    # Unique topological element edges.
    edges = set()
    for conn in mesh_elems:
        for i in range(4):
            a = int(conn[i])
            b = int(conn[(i + 1) % 4])
            edges.add((a, b) if a < b else (b, a))

    # Buckets for axis-aligned queries.
    x_bucket = defaultdict(list)
    y_bucket = defaultdict(list)
    for nid, (x, y) in enumerate(mesh_nodes):
        x_bucket[round(float(x), decimals)].append((float(y), nid))
        y_bucket[round(float(y), decimals)].append((float(x), nid))

    x_sorted = {}
    y_sorted = {}
    for key, vals in x_bucket.items():
        vals.sort(key=lambda t: t[0])
        coords = np.array([v for v, _ in vals], dtype=float)
        nids = np.array([i for _, i in vals], dtype=np.int64)
        x_sorted[key] = (coords, nids)
    for key, vals in y_bucket.items():
        vals.sort(key=lambda t: t[0])
        coords = np.array([v for v, _ in vals], dtype=float)
        nids = np.array([i for _, i in vals], dtype=np.int64)
        y_sorted[key] = (coords, nids)

    # Keep the coarsest (longest) master edge per slave candidate.
    best = {}  # slave -> (len_sq, a, b, t)

    for a, b in edges:
        pa = mesh_nodes[a]
        pb = mesh_nodes[b]
        dx = float(pb[0] - pa[0])
        dy = float(pb[1] - pa[1])
        len_sq = dx * dx + dy * dy
        if len_sq <= tol:
            continue

        if abs(dx) <= tol:
            key = round(float(0.5 * (pa[0] + pb[0])), decimals)
            packed = x_sorted.get(key)
            if packed is None:
                continue
            coords, nids = packed
            lo = min(float(pa[1]), float(pb[1])) + tol
            hi = max(float(pa[1]), float(pb[1])) - tol
            if lo >= hi:
                continue
            i0 = int(np.searchsorted(coords, lo, side="left"))
            i1 = int(np.searchsorted(coords, hi, side="right"))
            denom = float(pb[1] - pa[1])
            for j in range(i0, i1):
                nid = int(nids[j])
                if nid == a or nid == b:
                    continue
                t = (float(mesh_nodes[nid, 1]) - float(pa[1])) / denom
                if t <= tol or t >= 1.0 - tol:
                    continue
                prev = best.get(nid)
                if prev is None or len_sq > prev[0] + tol:
                    best[nid] = (len_sq, a, b, t)
        elif abs(dy) <= tol:
            key = round(float(0.5 * (pa[1] + pb[1])), decimals)
            packed = y_sorted.get(key)
            if packed is None:
                continue
            coords, nids = packed
            lo = min(float(pa[0]), float(pb[0])) + tol
            hi = max(float(pa[0]), float(pb[0])) - tol
            if lo >= hi:
                continue
            i0 = int(np.searchsorted(coords, lo, side="left"))
            i1 = int(np.searchsorted(coords, hi, side="right"))
            denom = float(pb[0] - pa[0])
            for j in range(i0, i1):
                nid = int(nids[j])
                if nid == a or nid == b:
                    continue
                t = (float(mesh_nodes[nid, 0]) - float(pa[0])) / denom
                if t <= tol or t >= 1.0 - tol:
                    continue
                prev = best.get(nid)
                if prev is None or len_sq > prev[0] + tol:
                    best[nid] = (len_sq, a, b, t)

    if not best:
        return {}

    raw = {}
    for slave, (_len_sq, a, b, t) in best.items():
        raw[slave] = [(int(a), float(1.0 - t)), (int(b), float(t))]

    # Resolve recursively so masters are non-slave root nodes.
    memo = {}

    def resolve(node: int, stack: set[int]) -> dict[int, float]:
        if node not in raw:
            return {node: 1.0}
        if node in memo:
            return memo[node]
        if node in stack:
            return {node: 1.0}

        out = {}
        next_stack = set(stack)
        next_stack.add(node)
        for master, w in raw[node]:
            sub = resolve(master, next_stack)
            for k, v in sub.items():
                out[k] = out.get(k, 0.0) + w * v

        out = {k: v for k, v in out.items() if abs(v) > 1e-12}
        s = sum(out.values())
        if abs(s) > 1e-12:
            out = {k: v / s for k, v in out.items()}
        memo[node] = out
        return out

    constraints = {}
    for slave in raw:
        weights = resolve(slave, set())
        weights.pop(slave, None)
        if weights:
            constraints[int(slave)] = weights
    return constraints


# ------------------------------------------------------------------
# Symmetric projection for hanging-node constraints (Eq. 6-8)
# ------------------------------------------------------------------

def _build_constraint_projection(
    n_dof: int,
    constraints: dict[int, dict[int, float]],
    fixed_dofs_set: set[int],
) -> tuple[sparse.csc_matrix, set[int]]:
    """
    Build the transformation matrix C such that u = C v (Eq. 6).

    For free DOF i:      C[i, i] = 1
    For slave DOF s:     C[s, m_j] = w_j  (linear interpolation from masters)
    For Dirichlet DOFs:  C[d, d] = 1 (identity; Dirichlet handled separately)

    Returns (C, slave_dofs).
    """
    rows, cols, vals = [], [], []
    slave_dofs: set[int] = set()

    for slave_node, master_weights in constraints.items():
        for comp in (0, 1):
            sdof = 2 * int(slave_node) + comp
            if sdof in fixed_dofs_set:
                # Dirichlet row: keep identity, constraint ignored.
                rows.append(sdof)
                cols.append(sdof)
                vals.append(1.0)
                continue
            slave_dofs.add(sdof)
            for master_node, w in master_weights.items():
                mdof = 2 * int(master_node) + comp
                rows.append(sdof)
                cols.append(mdof)
                vals.append(float(w))

    # Identity for all non-slave DOFs
    for i in range(n_dof):
        if i not in slave_dofs:
            rows.append(i)
            cols.append(i)
            vals.append(1.0)

    C = sparse.csc_matrix((vals, (rows, cols)), shape=(n_dof, n_dof))
    return C, slave_dofs


def _apply_symmetric_constraints(
    K_global: sparse.csc_matrix,
    F_global: np.ndarray,
    constraints: dict[int, dict[int, float]],
    fixed_dofs: np.ndarray,
) -> tuple[sparse.csc_matrix, np.ndarray, sparse.csc_matrix | None]:
    """
    Enforce hanging-node constraints using the symmetric projection from
    Section 6, Eq. 8 of Wang, de Sturler & Paulino (2010).

    Projected system:
        (C^T K C + I_slave) v = C^T f       (Eq. 8, with I_slave on slave DOFs)

    After solving, recover physical displacements: u = C v  (Eq. 9).

    Returns (K_proj, F_proj, C).
    """
    if not constraints:
        return K_global, F_global, None

    n_dof = K_global.shape[0]
    fixed_set = set(int(d) for d in np.asarray(fixed_dofs, dtype=int).tolist())

    C, slave_dofs = _build_constraint_projection(n_dof, constraints, fixed_set)

    # K_proj = C^T K C  (symmetric because K is symmetric)
    K_proj = C.T @ K_global @ C
    F_proj = np.asarray(C.T @ F_global).ravel()

    # Add identity on slave DOFs to remove singularity (Eq. 8)
    # Vectorised: zero all slave rows/cols at once, then place 1s on diagonal.
    if slave_dofs:
        slave_arr = np.array(sorted(slave_dofs), dtype=np.int64)

        # Build a diagonal mask: 1.0 on free DOFs, 0.0 on slave DOFs
        mask = np.ones(n_dof, dtype=float)
        mask[slave_arr] = 0.0
        D_mask = sparse.diags(mask, format="csc")

        # Zero slave rows and columns in one sparse product
        K_proj = D_mask @ K_proj @ D_mask

        # Place 1.0 on the diagonal for slave DOFs
        ones_slave = sparse.csc_matrix(
            (np.ones(len(slave_arr)), (slave_arr, slave_arr)),
            shape=(n_dof, n_dof),
        )
        K_proj = K_proj + ones_slave

        F_proj[slave_arr] = 0.0
        K_proj = K_proj.tocsc()

    return K_proj, F_proj, C


# ------------------------------------------------------------------
# Cache for hanging-node constraints (recompute only when mesh changes)
# ------------------------------------------------------------------

_hanging_cache_nodes = None
_hanging_cache_elems = None
_hanging_cache_constraints = None


def _get_hanging_constraints_cached(mesh_nodes, mesh_elems):
    """Return hanging-node constraints; reuse cached result when mesh
    ndarray objects are unchanged.

    Uses object identity (not id tuples) to avoid stale hits from id reuse.
    """
    global _hanging_cache_nodes, _hanging_cache_elems, _hanging_cache_constraints
    if (
        mesh_nodes is _hanging_cache_nodes
        and mesh_elems is _hanging_cache_elems
        and _hanging_cache_constraints is not None
    ):
        return _hanging_cache_constraints
    _hanging_cache_nodes = mesh_nodes
    _hanging_cache_elems = mesh_elems
    _hanging_cache_constraints = _find_hanging_node_constraints(mesh_nodes, mesh_elems)
    return _hanging_cache_constraints


def build_hanging_node_projection(mesh_nodes, mesh_elems, bc_fixed_dofs):
    """
    Build only the hanging-node projection matrix C (no K assembly).
    Used to count free unknowns without a full assemble+solve.
    Uses the same constraint cache as assemble_global_system.
    """
    n_dof = len(mesh_nodes) * 2
    fixed_dofs = (
        np.array(bc_fixed_dofs, dtype=int)
        if len(bc_fixed_dofs)
        else np.array([], dtype=int)
    )
    constraints = _get_hanging_constraints_cached(mesh_nodes, mesh_elems)
    if not constraints:
        return None
    fixed_set = set(int(d) for d in fixed_dofs.tolist())
    C, _ = _build_constraint_projection(n_dof, constraints, fixed_set)
    return C


# ------------------------------------------------------------------
# Global assembly
# ------------------------------------------------------------------

def assemble_global_system(
    mesh_nodes,
    mesh_elems,
    material_props,
    thickness,
    loads_func,
    bc_fixed_dofs,
    elem_stiffness_scale=None,
):
    """
    Build global K matrix, F vector, and hanging-node projection C.
    Computes element stiffness once; returns unscaled K0_elems for reuse in compliance.

    Parameters
    ----------
    mesh_nodes : (N, 2) array
    mesh_elems : (M, 4) array
    material_props : (3,3) constitutive matrix D
    thickness : float
    loads_func : callable(n_dof, nodes) -> F vector
    bc_fixed_dofs : array of DOF indices to fix (not node indices)
    elem_stiffness_scale : optional (M,) array of per-element scale factors

    Returns
    -------
    K_global : scipy.sparse.csc_matrix
    F_global : np.ndarray
    C_proj : scipy.sparse.csc_matrix or None
        Projection for hanging-node constraints.  After solving
        K v = F, recover displacements via  u = C_proj @ v.
        None when there are no hanging nodes.
    K0_elems : (M, 8, 8) np.ndarray
        Unscaled element stiffness matrices for reuse in element_compliance_terms.
    """
    n_nodes = len(mesh_nodes)
    n_dof = n_nodes * 2

    # 1. Compute element matrices once (unscaled)
    j_nodes = jnp.array(mesh_nodes)
    j_elems = jnp.array(mesh_elems)
    j_mat = jnp.array(material_props)
    K_elems = compute_all_stiffness(j_nodes, j_elems, j_mat, thickness)
    K0_elems_np = np.array(K_elems)

    K_elems_np = K0_elems_np.copy()
    if elem_stiffness_scale is not None:
        scale = np.asarray(elem_stiffness_scale, dtype=float).reshape((-1, 1, 1))
        if scale.shape[0] != K_elems_np.shape[0]:
            raise ValueError(
                "elem_stiffness_scale size mismatch: "
                f"got {scale.shape[0]}, expected {K_elems_np.shape[0]}"
            )
        K_elems_np = K_elems_np * scale

    # 2. Sparse Assembly
    n_elems = len(mesh_elems)
    el_dofs = np.zeros((n_elems, 8), dtype=int)
    for i in range(4):
        nodes = mesh_elems[:, i]
        el_dofs[:, 2 * i] = 2 * nodes
        el_dofs[:, 2 * i + 1] = 2 * nodes + 1

    rows = np.repeat(el_dofs, 8, axis=1).flatten()
    cols = np.tile(el_dofs, (1, 8)).flatten()
    data = K_elems_np.flatten()

    K_global = sparse.csc_matrix((data, (rows, cols)), shape=(n_dof, n_dof))

    # 3. Build Load Vector
    F_global = loads_func(n_dof, mesh_nodes)

    # 4. Fixed DOFs (already DOF indices, not node indices)
    fixed_dofs = (
        np.array(bc_fixed_dofs, dtype=int)
        if len(bc_fixed_dofs)
        else np.array([], dtype=int)
    )

    # 5. Symmetric hanging-node projection (Eq. 8); use cached constraints
    hanging_constraints = _get_hanging_constraints_cached(mesh_nodes, mesh_elems)
    K_global, F_global, C_proj = _apply_symmetric_constraints(
        K_global, F_global, hanging_constraints, fixed_dofs
    )

    # 6. Apply Dirichlet BCs (zero row/col + unit diagonal) — vectorised
    if fixed_dofs.size > 0:
        mask = np.ones(n_dof, dtype=float)
        mask[fixed_dofs] = 0.0
        D_mask = sparse.diags(mask, format="csc")
        K_global = D_mask @ K_global @ D_mask
        K_global = K_global + sparse.csc_matrix(
            (np.ones(len(fixed_dofs)), (fixed_dofs, fixed_dofs)),
            shape=(n_dof, n_dof),
        )
        F_global[fixed_dofs] = 0.0

    return K_global, F_global, C_proj, K0_elems_np
