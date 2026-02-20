"""h-Refinement logic (Pure Python/NumPy)."""
import numpy as np
from .mesh import Mesh


def _group_depth(gid: int, group_parent: dict[int, int], memo: dict[int, int]) -> int:
    """Recursively compute the refinement depth of a group."""
    if gid in memo:
        return memo[gid]
    parent = int(group_parent.get(gid, -1))
    if parent < 0 or parent == gid:
        memo[gid] = 0
        return 0
    depth = 1 + _group_depth(parent, group_parent, memo)
    memo[gid] = depth
    return depth


def element_refinement_levels(mesh: Mesh) -> np.ndarray:
    """Per-element refinement level (0 = root, 1 = one refinement, etc.)."""
    gid = mesh.elem_group_id
    if gid is None or len(gid) == 0:
        return np.zeros(mesh.num_elems, dtype=np.int64)
    group_parent = mesh.group_parent if mesh.group_parent else {}
    memo: dict[int, int] = {}
    return np.array(
        [_group_depth(int(g), group_parent, memo) for g in np.asarray(gid, dtype=int)],
        dtype=np.int64,
    )


def max_refinement_level(mesh: Mesh) -> int:
    """Maximum refinement level across all elements."""
    levels = element_refinement_levels(mesh)
    return int(levels.max()) if len(levels) > 0 else 0


# Keep the old private name as an alias for internal use
_element_levels = element_refinement_levels


def _geometric_neighbors(nodes: np.ndarray, connectivity: np.ndarray) -> dict[int, set[int]]:
    """
    For each element, set of element indices that share a geometric edge with it.
    Treats a coarse edge (n1, n2) and fine sub-edges (n1, m), (m, n2) on the same
    segment as the same interface, so level jumps across hanging nodes are detected.
    """
    n_elems = len(connectivity)
    out: dict[int, set[int]] = {e: set() for e in range(n_elems)}
    if n_elems == 0:
        return out

    _eps = 1e-10

    # Collect (line_id, t_lo, t_hi, elem) for every element edge.
    # line_id uses both direction and line offset so only truly collinear
    # segments are grouped (parallel edges on different lines stay separate).
    # Points on line are parameterized by t = dot(P, d).
    segments: list[tuple[tuple[float, float], float, float, int]] = []

    for e in range(n_elems):
        conn = connectivity[e]
        for i in range(4):
            ia, ib = int(conn[i]), int(conn[(i + 1) % 4])
            A = nodes[ia]
            B = nodes[ib]
            d = B - A
            L = float(np.linalg.norm(d))
            if L < _eps:
                continue
            d = d / L
            # Canonical direction: first nonzero positive, or (1,0) / (0,1)
            if d[0] < -_eps or (abs(d[0]) <= _eps and d[1] < -_eps):
                d = -d
            n = np.array([-d[1], d[0]], dtype=float)
            s_a = float(np.dot(A, n))
            s_b = float(np.dot(B, n))
            s = 0.5 * (s_a + s_b)  # robust to tiny endpoint noise
            line_id = (
                float(round(d[0], 12)),
                float(round(d[1], 12)),
                float(round(s, 12)),
            )
            # Parameterize along line: t = dot(P, d)
            t_a = float(np.dot(A, d))
            t_b = float(np.dot(B, d))
            t_lo = min(t_a, t_b)
            t_hi = max(t_a, t_b)
            segments.append((line_id, t_lo, t_hi, e))

    # Group by line_id, then merge overlapping intervals and collect elements.
    segments.sort(key=lambda x: (x[0], x[1], x[2]))

    i = 0
    while i < len(segments):
        line_id = segments[i][0]
        group: list[tuple[float, float, int]] = []
        while i < len(segments) and segments[i][0] == line_id:
            _, t_lo, t_hi, e = segments[i]
            group.append((t_lo, t_hi, e))
            i += 1
        # Merge strictly-overlapping intervals.
        # Intervals that only touch at a single endpoint are NOT merged:
        # touching-at-point does not imply edge adjacency.
        group.sort(key=lambda x: x[0])
        merged: list[tuple[float, float, set[int]]] = []
        for t_lo, t_hi, e in group:
            elems_here = {e}
            if merged:
                prev_lo, prev_hi, prev_elems = merged[-1]
                overlap = min(prev_hi, t_hi) - max(prev_lo, t_lo)
            else:
                overlap = -np.inf
            if merged and overlap > _eps:
                prev_lo, prev_hi, prev_elems = merged.pop()
                merged.append((
                    prev_lo,
                    max(prev_hi, t_hi),
                    prev_elems | elems_here,
                ))
            else:
                merged.append((t_lo, t_hi, elems_here))
        for _lo, _hi, elem_set in merged:
            for e in elem_set:
                out[e] |= elem_set
                out[e].discard(e)
    return out


def _closure_1_irregular(
    connectivity: np.ndarray,
    elem_levels: np.ndarray,
    geometric_neighbors: dict[int, set[int]],
    marked_indices: list[int],
) -> set[int]:
    """
    Expand the refine set so that after refinement no two neighbors differ by
    more than one level (1-irregular / level-1 incompatibility only).
    Uses geometric neighbors so coarse-long and fine-split edges are treated as one.
    """
    refine_set = set(int(e) for e in marked_indices if 0 <= int(e) < len(connectivity))
    n_elems = len(connectivity)
    if n_elems == 0 or len(elem_levels) != n_elems:
        return refine_set

    while True:
        to_add: set[int] = set()
        for e in refine_set:
            L = int(elem_levels[e])
            for n in geometric_neighbors.get(e, set()):
                if n in refine_set:
                    continue
                if int(elem_levels[n]) <= L - 1:
                    to_add.add(n)
        if not to_add:
            break
        refine_set |= to_add
    return refine_set


def check_1_irregular(mesh: Mesh) -> None:
    """
    Verify that the mesh is 1-irregular: for every pair of elements sharing a
    geometric edge (including coarse edge vs fine sub-edges), |level(e1) - level(e2)| <= 1.
    Raises AssertionError if any violation is found.
    """
    if mesh.num_elems == 0:
        return
    elem_levels = _element_levels(mesh)
    geo = _geometric_neighbors(mesh.nodes, mesh.elems)
    violations: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    for e1 in range(mesh.num_elems):
        for e2 in geo.get(e1, set()):
            if (e1, e2) in seen or (e2, e1) in seen:
                continue
            seen.add((min(e1, e2), max(e1, e2)))
            L1, L2 = int(elem_levels[e1]), int(elem_levels[e2])
            if abs(L1 - L2) > 1:
                violations.append((e1, e2, L1, L2))
    if violations:
        msg = (
            "1-irregular mesh violation: neighboring elements differ by more than one level. "
            f"First few: {violations[:5]}"
        )
        raise AssertionError(msg)


def refine_marked_elements(
    mesh: Mesh,
    marked_indices: list,
    return_elem_sources: bool = False,
):
    """
    Perform 1-to-4 isotropic refinement on the marked quadrilateral elements.

    Enforces a 1-irregular mesh: refinement is expanded (closure) so that no two
    neighboring elements differ by more than one refinement level, matching the
    paper's requirement and avoiding level-2 hanging nodes.
    """
    nodes = mesh.nodes
    connectivity = mesh.elems
    n_nodes = len(nodes)
    n_elems = len(connectivity)

    if mesh.elem_group_id is None:
        group_id = np.arange(n_elems, dtype=np.int64)
    else:
        group_id = np.array(mesh.elem_group_id, dtype=np.int64, copy=True)

    group_parent = mesh.group_parent.copy() if mesh.group_parent else {}
    if not group_parent:
        for gid in np.unique(group_id):
            group_parent[int(gid)] = -1

    if mesh.next_group_id is None:
        next_group_id = int(np.max(group_id)) + 1 if len(group_id) else 0
    else:
        next_group_id = int(mesh.next_group_id)

    # 1-irregular closure: expand marked set so |level(neighbor)| <= 1 after refine
    elem_levels = _element_levels(mesh)
    geo = _geometric_neighbors(mesh.nodes, connectivity)
    refine_set = _closure_1_irregular(
        connectivity, elem_levels, geo,
        [int(e) for e in marked_indices if 0 <= int(e) < n_elems],
    )
    elements_to_refine = sorted(refine_set)
    if not elements_to_refine:
        if return_elem_sources:
            return mesh.copy(), [[e] for e in range(n_elems)]
        return mesh.copy()

    def get_edge_key(n1, n2):
        return tuple(sorted((int(n1), int(n2))))

    # 1. Mid-edge nodes for all edges belonging to refined elements.
    edges_to_split = set()
    for e_idx in elements_to_refine:
        conn = connectivity[e_idx]
        for i in range(4):
            edges_to_split.add(get_edge_key(conn[i], conn[(i + 1) % 4]))

    new_node_coords = []
    new_edge_nodes = {}
    current_node_id = n_nodes

    for edge in sorted(edges_to_split):
        n1, n2 = edge
        midpoint = 0.5 * (nodes[n1] + nodes[n2])
        new_node_coords.append(midpoint)
        new_edge_nodes[edge] = current_node_id
        current_node_id += 1

    # 2. One centroid node per refined element.
    new_elem_centroids = {}
    for e_idx in elements_to_refine:
        conn = connectivity[e_idx]
        centroid = np.mean(nodes[conn], axis=0)
        new_node_coords.append(centroid)
        new_elem_centroids[e_idx] = current_node_id
        current_node_id += 1

    if new_node_coords:
        new_nodes_array = np.vstack([nodes, np.array(new_node_coords)])
    else:
        new_nodes_array = nodes.copy()

    # 3. Rebuild connectivity and lineage-aware group ids.
    new_connectivity = []
    new_elem_group_id = []
    elem_sources = [] if return_elem_sources else None

    for e_idx in range(n_elems):
        old_gid = int(group_id[e_idx])
        if e_idx in refine_set:
            if old_gid not in group_parent:
                group_parent[old_gid] = -1
            child_gid = next_group_id
            next_group_id += 1
            group_parent[child_gid] = old_gid

            n0, n1, n2, n3 = connectivity[e_idx]
            m0 = new_edge_nodes[get_edge_key(n0, n1)]
            m1 = new_edge_nodes[get_edge_key(n1, n2)]
            m2 = new_edge_nodes[get_edge_key(n2, n3)]
            m3 = new_edge_nodes[get_edge_key(n3, n0)]
            c = new_elem_centroids[e_idx]

            # Four children in CCW order.
            new_connectivity.append([n0, m0, c, m3])
            new_elem_group_id.append(child_gid)
            if return_elem_sources:
                elem_sources.append([e_idx])
            new_connectivity.append([m0, n1, m1, c])
            new_elem_group_id.append(child_gid)
            if return_elem_sources:
                elem_sources.append([e_idx])
            new_connectivity.append([c, m1, n2, m2])
            new_elem_group_id.append(child_gid)
            if return_elem_sources:
                elem_sources.append([e_idx])
            new_connectivity.append([m3, c, m2, n3])
            new_elem_group_id.append(child_gid)
            if return_elem_sources:
                elem_sources.append([e_idx])
        else:
            new_connectivity.append(connectivity[e_idx])
            new_elem_group_id.append(old_gid)
            if return_elem_sources:
                elem_sources.append([e_idx])

    new_mesh = Mesh(
        nodes=new_nodes_array,
        elems=np.array(new_connectivity, dtype=int),
        elem_group_id=np.array(new_elem_group_id, dtype=np.int64),
        group_parent=group_parent,
        next_group_id=next_group_id,
    )
    if return_elem_sources:
        return new_mesh, elem_sources
    return new_mesh
