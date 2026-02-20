"""
Unified benchmark: SIMP topology optimisation + h-adaptive refinement/coarsening.

Implements the Dynamic AMR strategy from:
  Wang, de Sturler & Paulino (2010), "Dynamic Adaptive Mesh Refinement
  for Topology Optimization", arXiv:1009.4975v1.

Two modes
---------
  dynamic : Continual refinement + derefinement  (paper's proposed method).
  static  : Sequential refine-only               (Costa & Alves / Stainko baseline).
"""

import argparse
import csv
import glob
import os
from time import time

import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from hbench.common import get_constitutive_matrix
from hbench.core import assemble_global_system, compute_all_stiffness, solve_linear_system
from hbench.mesh import (
    check_1_irregular,
    coarsen_marked_groups,
    filter_coarsen_groups_1_irregular,
    generate_uniform_mesh,
    get_coarsenable_groups,
    refine_marked_elements,
)
from hbench.problems import CantileverProblem, MBBProblem
from hbench.utils import (
    plot_adaptivity_marks,
    plot_amr_convergence_efficiency,
    plot_bc_load_schematic,
    plot_density_design,
    plot_edge_density,
    plot_initial_mesh,
    plot_mesh_transition,
)


# ===================================================================
# Helpers
# ===================================================================

def _make_problem(name: str):
    if name == "cantilever":
        return CantileverProblem()
    if name == "mbb":
        return MBBProblem()
    raise ValueError(f"Unknown problem '{name}'.")


def _element_dofs(mesh_elems: np.ndarray) -> np.ndarray:
    n_elems = len(mesh_elems)
    el_dofs = np.zeros((n_elems, 8), dtype=np.int64)
    for i in range(4):
        nd = mesh_elems[:, i]
        el_dofs[:, 2 * i] = 2 * nd
        el_dofs[:, 2 * i + 1] = 2 * nd + 1
    return el_dofs


def _count_free_unknowns(n_dof: int, fixed_dofs, C_proj) -> int:
    """Number of independent unknowns after removing Dirichlet and
    hanging-node slave DOFs.  This matches the paper's #unknowns in
    Table 2 (reduced system size)."""
    n_fixed = len(np.unique(np.asarray(fixed_dofs, dtype=int)))
    n_slave = 0
    if C_proj is not None:
        diag = np.abs(np.asarray(C_proj.diagonal()).ravel())
        fixed_set = set(int(d) for d in np.asarray(fixed_dofs, dtype=int))
        n_slave = int(np.sum(diag < 0.5)) - sum(
            1 for d in fixed_set if d < len(diag) and diag[d] < 0.5
        )
        n_slave = max(n_slave, 0)
    return n_dof - n_fixed - n_slave


def _element_areas(mesh) -> np.ndarray:
    polys = mesh.nodes[mesh.elems]
    x = polys[:, :, 0]
    y = polys[:, :, 1]
    area = 0.5 * np.abs(
        np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1)
    )
    return np.asarray(area, dtype=float)


def _element_centroids(mesh) -> np.ndarray:
    return np.asarray(np.mean(mesh.nodes[mesh.elems], axis=1), dtype=float)


def _element_compliance_terms(mesh_nodes, mesh_elems, u_global, D, thickness):
    """ce[e] = u_e^T K0_e u_e   (unit-material element stiffness)."""
    K0_elems = np.array(
        compute_all_stiffness(
            jnp.array(mesh_nodes),
            jnp.array(mesh_elems),
            jnp.array(D),
            thickness,
        )
    )
    dofs = _element_dofs(np.asarray(mesh_elems, dtype=np.int64))
    u_e = np.asarray(u_global)[dofs]
    return np.einsum("ei,eij,ej->e", u_e, K0_elems, u_e)


# ------------------------------------------------------------------
# Sensitivity filter (Eq. 5, Wang et al. 2010)
# ------------------------------------------------------------------

def _filter_sensitivities(
    mesh,
    rho: np.ndarray,
    dc: np.ndarray,
    rmin: float,
    elem_areas: np.ndarray,
) -> np.ndarray:
    """
    Mesh-aware sensitivity filter with area weighting for nonuniform meshes
    (Eq. 5 of the paper).  Warns when rmin is smaller than the minimum
    element size (filter effectively deactivated on coarse elements).
    """
    if rmin <= 0.0:
        return dc

    centroids = _element_centroids(mesh)

    # --- Filter deactivation warning (#15) ---
    min_h = float(np.sqrt(np.min(elem_areas)))
    if rmin < min_h:
        print(
            f"  [WARNING] Filter radius rmin={rmin:.4f} < min element size "
            f"h_min={min_h:.4f}; filter may be inactive on coarse elements."
        )

    tree = cKDTree(centroids)
    dc_f = np.zeros_like(dc, dtype=float)
    eps = 1e-12

    for i, c in enumerate(centroids):
        idx = tree.query_ball_point(c, r=rmin)
        if not idx:
            dc_f[i] = dc[i]
            continue

        nb = np.asarray(idx, dtype=np.int64)
        dist = np.linalg.norm(centroids[nb] - c, axis=1)
        w = np.maximum(0.0, rmin - dist)

        vol_w = w * elem_areas[nb]
        num = np.sum(vol_w * rho[nb] * dc[nb])
        den = max(eps, max(rho[i], 1e-3) * np.sum(vol_w))
        dc_f[i] = num / den

    return dc_f


# ------------------------------------------------------------------
# OC update
# ------------------------------------------------------------------

def _oc_update(
    rho: np.ndarray,
    dc: np.ndarray,
    areas: np.ndarray,
    volfrac_target: float,
    move: float = 0.08,
    rho_min: float = 1e-3,
) -> np.ndarray:
    """Optimality Criteria update for SIMP density field."""
    l1, l2 = 0.0, 1e9
    rho_new = rho.copy()

    for _ in range(100):
        lmid = 0.5 * (l1 + l2)
        ratio = -dc / (lmid + 1e-30)
        ratio = np.maximum(ratio, 1e-30)

        candidate = rho * np.sqrt(ratio)
        candidate = np.minimum(rho + move, np.maximum(rho - move, candidate))
        candidate = np.clip(candidate, rho_min, 1.0)

        vol_num = float(np.sum(candidate * areas))
        vol_den = max(float(np.sum(areas)), 1e-14)
        if vol_num / vol_den > volfrac_target:
            l1 = lmid
        else:
            l2 = lmid

        rho_new = candidate
        if (l2 - l1) / (l2 + l1 + 1e-30) < 1e-3:
            break

    return rho_new


# ------------------------------------------------------------------
# Field mapping (refine / coarsen)
# ------------------------------------------------------------------

def _map_field_by_sources(
    field: np.ndarray,
    elem_sources: list[list[int]],
    source_weights: np.ndarray | None = None,
) -> np.ndarray:
    f = np.asarray(field, dtype=float)
    if source_weights is None:
        return np.array([float(np.mean(f[src])) for src in elem_sources], dtype=float)

    w = np.asarray(source_weights, dtype=float)
    out = []
    for src in elem_sources:
        ws = w[src]
        denom = float(np.sum(ws))
        if denom <= 1e-14:
            out.append(float(np.mean(f[src])))
        else:
            out.append(float(np.sum(f[src] * ws) / denom))
    return np.asarray(out, dtype=float)


# ------------------------------------------------------------------
# Refinement-level helpers
# ------------------------------------------------------------------

def _group_depth(gid: int, group_parent: dict[int, int], memo: dict[int, int]) -> int:
    if gid in memo:
        return memo[gid]
    parent = int(group_parent.get(gid, -1))
    if parent < 0 or parent == gid:
        memo[gid] = 0
        return 0
    depth = 1 + _group_depth(parent, group_parent, memo)
    memo[gid] = depth
    return depth


def _max_refinement_level(mesh) -> int:
    gid = mesh.elem_group_id
    if gid is None or len(gid) == 0:
        return 0
    group_parent = mesh.group_parent if mesh.group_parent is not None else {}
    memo: dict[int, int] = {}
    return int(
        max(_group_depth(int(g), group_parent, memo) for g in np.asarray(gid, dtype=int))
    )


def _element_refinement_levels(mesh) -> np.ndarray:
    gid = mesh.elem_group_id
    if gid is None or len(gid) == 0:
        return np.zeros(mesh.num_elems, dtype=np.int64)
    group_parent = mesh.group_parent if mesh.group_parent is not None else {}
    memo: dict[int, int] = {}
    levels = np.array(
        [_group_depth(int(g), group_parent, memo) for g in np.asarray(gid, dtype=int)],
        dtype=np.int64,
    )
    return levels


# ------------------------------------------------------------------
# Output helpers
# ------------------------------------------------------------------

def _select_evenly_spaced(items: list[dict], n_keep: int) -> list[dict]:
    if n_keep <= 0:
        return []
    if len(items) <= n_keep:
        return items
    idx = np.linspace(0, len(items) - 1, n_keep, dtype=int)
    uniq = []
    seen: set[int] = set()
    for i in idx.tolist():
        if i not in seen:
            uniq.append(i)
            seen.add(i)
    if 0 not in seen:
        uniq.insert(0, 0)
    if (len(items) - 1) not in seen:
        uniq.append(len(items) - 1)
    uniq = sorted(set(uniq))
    while len(uniq) > n_keep:
        uniq.pop(len(uniq) // 2)
    return [items[i] for i in uniq]


def _write_amr_table(file_name: str, rows: list[dict]):
    headers = ["opt_step", "lmax", "num_elem", "num_unknowns", "compliance"]
    with open(file_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "opt_step": int(r["step"]),
                    "lmax": int(r["lmax"]),
                    "num_elem": int(r["elems"]),
                    "num_unknowns": int(r["dofs"]),
                    "compliance": f"{float(r['compliance']):.6e}",
                }
            )


def _write_table2(file_name: str, rows: list[dict]):
    """Write paper Table 2 (adaptation-event rows with Eq. 10 D metric)."""
    headers = ["opt_step", "lmax", "num_elem", "num_unknowns", "rel_L1_diff_pct"]
    with open(file_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "opt_step": int(r["step"]),
                    "lmax": int(r["lmax"]),
                    "num_elem": int(r["elems"]),
                    "num_unknowns": int(r["dofs"]),
                    "rel_L1_diff_pct": f"{float(r['D_pct']):.2f}",
                }
            )
    print(f"  Table 2 written: {file_name}")


def _cleanup_previous_outputs(prefix: str):
    patterns = [
        f"{prefix}_initial_mesh.png",
        f"{prefix}_step_*_design.png",
        f"{prefix}_step_*_marks.png",
        f"{prefix}_step_*_mesh.png",
        f"{prefix}_final_binary.png",
        f"{prefix}_history.png",
        f"{prefix}_error_convergence.png",
        f"{prefix}_snapshot_*.png",
        f"{prefix}_dynamic_amr_curve.png",
        f"{prefix}_dynamic_amr_table.csv",
        f"{prefix}_amr_table.csv",
        f"{prefix}_table2.csv",
        f"{prefix}_fig4*.png",
        f"{prefix}_fig6*.png",
        f"{prefix}_bc_load.png",
    ]
    for pat in patterns:
        for path in glob.glob(pat):
            try:
                os.remove(path)
            except OSError:
                pass


def _effective_fine_resolution(init_nex: int, init_ney: int, max_lmax: int):
    """Compute the uniform-fine-mesh resolution that corresponds to the
    deepest AMR level, and print it for traceability (#4)."""
    fine_nex = init_nex * (2 ** max_lmax)
    fine_ney = init_ney * (2 ** max_lmax)
    fine_elems = fine_nex * fine_ney
    fine_dofs = (fine_nex + 1) * (fine_ney + 1) * 2
    print(
        f"  Effective finest resolution (max_lmax={max_lmax}): "
        f"{fine_nex}x{fine_ney} = {fine_elems} elems, {fine_dofs} DOFs"
    )
    print(
        f"  -> A uniform reference mesh at this resolution has the same "
        f"element size as the finest AMR elements."
    )
    return fine_nex, fine_ney


def _refine_mesh_to_uniform(mesh, rho: np.ndarray, target_lmax: int):
    """Refine every sub-max-level element until the entire mesh is at
    *target_lmax*.  Children inherit the parent's density (no
    averaging), exactly as described in the paper for Eq. 10 evaluation.

    Returns
    -------
    uniform_mesh, uniform_rho
    """
    cur_mesh = mesh.copy()
    cur_rho = np.asarray(rho, dtype=float).copy()

    for _ in range(target_lmax):
        levels = _element_refinement_levels(cur_mesh)
        to_refine = np.flatnonzero(levels < target_lmax).tolist()
        if not to_refine:
            break
        new_mesh, src = refine_marked_elements(
            cur_mesh, to_refine, return_elem_sources=True,
        )
        # Inherit: source_weights=None → mean of sources → parent value
        cur_rho = _map_field_by_sources(cur_rho, src)
        cur_mesh = new_mesh

    return cur_mesh, cur_rho


def _match_and_compare_uniform(mesh_ref, rho_ref, mesh_cmp, rho_cmp):
    """Compute design difference D (Eq. 10) between two designs that
    live on *uniform* meshes of the same resolution.

    Element correspondence is established by snapping centroids to an
    integer grid index and sorting lexicographically by (row, col).
    No spatial lookup / KD-tree is needed — this is exact for any two
    uniform axis-aligned quad meshes covering the same domain.

    Returns
    -------
    D : float
        Relative design difference (Eq. 10).
    rho_cmp_matched : ndarray
        rho_cmp reordered to match mesh_ref's element order (useful for
        plotting the difference field).
    """
    rho_ref = np.asarray(rho_ref, dtype=float)
    rho_cmp = np.asarray(rho_cmp, dtype=float)

    if len(rho_ref) != len(rho_cmp):
        raise RuntimeError(
            f"Uniform meshes must have the same element count for Eq. 10: "
            f"{len(rho_ref)} vs {len(rho_cmp)}"
        )

    c_ref = _element_centroids(mesh_ref)
    c_cmp = _element_centroids(mesh_cmp)
    areas = _element_areas(mesh_ref)

    # Determine element size for robust grid snapping
    polys = mesh_ref.nodes[mesh_ref.elems]
    hx = float(np.median(polys[:, :, 0].max(axis=1) - polys[:, :, 0].min(axis=1)))
    hy = float(np.median(polys[:, :, 1].max(axis=1) - polys[:, :, 1].min(axis=1)))

    # Integer grid indices (col, row).  Use floor, NOT rint: centroids
    # sit at (i+0.5)*h, and banker's rounding (rint) maps adjacent
    # half-integers to the same even value, creating duplicate keys.
    # floor(i+0.5) = i for all i, giving a unique index per element.
    gi_ref = np.floor(c_ref[:, 0] / hx).astype(np.int64)
    gj_ref = np.floor(c_ref[:, 1] / hy).astype(np.int64)
    gi_cmp = np.floor(c_cmp[:, 0] / hx).astype(np.int64)
    gj_cmp = np.floor(c_cmp[:, 1] / hy).astype(np.int64)

    # Verify grid-key sets are identical (fail loudly if meshes diverge)
    keys_ref = set(zip(gi_ref.tolist(), gj_ref.tolist()))
    keys_cmp = set(zip(gi_cmp.tolist(), gj_cmp.tolist()))
    if keys_ref != keys_cmp:
        only_ref = keys_ref - keys_cmp
        only_cmp = keys_cmp - keys_ref
        raise RuntimeError(
            f"Grid-key mismatch between uniform meshes — meshes do not "
            f"cover the same domain at the same resolution.\n"
            f"  Keys only in ref ({len(only_ref)}): {sorted(only_ref)[:5]}...\n"
            f"  Keys only in cmp ({len(only_cmp)}): {sorted(only_cmp)[:5]}..."
        )

    # Lexicographic sort by (row, col) → canonical element order
    order_ref = np.lexsort((gi_ref, gj_ref))
    order_cmp = np.lexsort((gi_cmp, gj_cmp))

    rho_ref_s = rho_ref[order_ref]
    rho_cmp_s = rho_cmp[order_cmp]
    areas_s = areas[order_ref]

    D = _compute_design_difference(rho_ref_s, rho_cmp_s, areas_s)

    # Build rho_cmp reordered to mesh_ref's element ordering
    inv_ref = np.empty_like(order_ref)
    inv_ref[order_ref] = np.arange(len(order_ref))
    rho_cmp_matched = rho_cmp_s[inv_ref]

    return D, rho_cmp_matched


def _compute_design_difference(
    rho_ref: np.ndarray,
    rho_cmp: np.ndarray,
    areas: np.ndarray,
) -> float:
    """Relative design difference D(rho_ref, rho_cmp) from Eq. 10 of
    Wang et al. (2010):
        D = integral |rho_ref - rho_cmp| dOmega  /  integral rho_ref dOmega
    """
    rho1 = np.asarray(rho_ref, dtype=float)
    rho2 = np.asarray(rho_cmp, dtype=float)
    a = np.asarray(areas, dtype=float)
    num = float(np.sum(np.abs(rho1 - rho2) * a))
    den = float(np.sum(rho1 * a))
    return num / max(den, 1e-30)


# ===================================================================
# Paper-style deterministic AMR marking  (Section 4)
# ===================================================================

def _select_paper_marks(
    mesh,
    rho: np.ndarray,
    rmin: float,
    rho_s: float,
    amr_band_scale: float,
):
    """
    Deterministic AMR marking per Section 4 of Wang et al. (2010).

    Refinement  — mark ALL elements that are:
      * solid  (rho_e >= rho_s), OR
      * within distance  r_AMR = amr_band_scale * rmin  from a solid element.

    Derefinement — mark ALL coarsenable sibling groups where EVERY child is:
      * void   (rho_e < rho_s), AND
      * far from any solid element  (distance > r_AMR).

    No fractional selection, no error-based weighting, no interface term.
    """
    n_elems = mesh.num_elems
    if n_elems == 0:
        return [], []

    rho = np.clip(np.asarray(rho, dtype=float), 0.0, 1.0)
    centroids = _element_centroids(mesh)

    solid = rho >= rho_s
    if np.any(solid):
        tree = cKDTree(centroids[solid])
        dist_to_solid = tree.query(centroids, k=1)[0]
    else:
        dist_to_solid = np.full(n_elems, np.inf, dtype=float)

    r_amr = max(1e-12, amr_band_scale * rmin)

    # --- Refinement: all solid + all within band ---
    near_solid = dist_to_solid <= r_amr
    marked_refine = np.flatnonzero(solid | near_solid).tolist()

    # --- Derefinement: all void sibling groups far from solid ---
    marked_coarsen: list[list[int]] = []
    coarsenable = get_coarsenable_groups(mesh)
    for grp in coarsenable:
        g = np.asarray(grp, dtype=np.int64)
        # Every child must be void
        if float(np.max(rho[g])) >= rho_s:
            continue
        # Every child must be far from solid
        if float(np.min(dist_to_solid[g])) <= r_amr:
            continue
        marked_coarsen.append([int(e) for e in g.tolist()])

    # Do not refine elements we are about to coarsen
    coarsen_set = {int(e) for grp in marked_coarsen for e in grp}
    marked_refine = [int(e) for e in marked_refine if int(e) not in coarsen_set]

    return marked_refine, marked_coarsen


# ===================================================================
# Adaptation trigger  (Section 4, CASE i & ii)
# ===================================================================

def _should_adapt(
    step: int,
    last_adapt_step: int,
    rel_comp_change: float,
    adapt_start_step: int,
    adapt_min_interval: int,
    adapt_max_interval: int,
    comp_tol: float,
) -> bool:
    """
    CASE (i): compliance change < threshold  AND  min steps since last adapt.
    CASE (ii): max steps since last adapt reached.
    """
    if step < adapt_start_step:
        return False

    since_last = step - last_adapt_step

    # CASE (i)
    if since_last >= adapt_min_interval and rel_comp_change < comp_tol:
        return True

    # CASE (ii)
    if since_last >= adapt_max_interval:
        return True

    return False


# ===================================================================
# Dynamic AMR  (paper's proposed method)
# ===================================================================

def run_topopt_h_adaptive(
    problem_name: str = "cantilever",
    max_steps: int = 200,
    volfrac: float = 0.50,
    penal_init: float = 1.0,
    penal_final: float = 3.0,
    penal_step: float = 0.5,
    rmin: float = 0.04,
    density_tol: float = 0.01,
    max_dofs: int = 120000,
    rho_s: float = 0.50,
    amr_band_scale: float = 1.0,
    adapt_start_step: int = 3,
    adapt_min_interval: int = 5,
    adapt_max_interval: int = 10,
    adapt_comp_tol: float = 1e-2,
    move_limit: float = 0.08,
    max_lmax: int = 3,
    num_key_figs: int = 0,
    save_debug_plots: bool = False,
    init_nex: int = 64,
    init_ney: int = 32,
):
    """
    Dynamic AMR topology optimisation following Wang et al. (2010).

    Key features aligned with the paper:
      * Deterministic marking (ALL solid + band, ALL void groups).
      * Continual refinement + derefinement on every level.
      * p-continuation (penal_init -> penal_final).
      * Single density threshold rho_s.
      * Adaptation triggered by compliance convergence only.
      * r_AMR = amr_band_scale * rmin  (paper: amr_band_scale = 1.0).
      * Timing: adapt_min_interval=5, adapt_max_interval=10.
      * Diagonal rescaling in the linear solver.
      * Symmetric hanging-node projection (Eq. 8).
    """
    problem = _make_problem(problem_name)
    mesh = generate_uniform_mesh(problem.L, problem.H, nex=init_nex, ney=init_ney)

    E, nu = problem.get_material_props()
    D = get_constitutive_matrix(E, nu)

    min_elems = mesh.num_elems
    rho = np.full(mesh.num_elems, volfrac, dtype=float)
    rho_min = 1e-3
    penal = penal_init

    step_hist: list[int] = []
    dof_hist: list[int] = []
    lmax_hist: list[int] = []
    rel_l1_hist: list[float] = []
    amr_rows: list[dict] = []
    key_states: list[dict] = []
    amr_event_states: list[dict] = []  # Table 2: only adaptation events
    last_snapshot_lmax: int | None = None

    prefix = f"results_{problem_name}"
    _cleanup_previous_outputs(prefix)
    last_adapt_step = 0
    prev_compliance: float | None = None

    fine_nex, fine_ney = _effective_fine_resolution(init_nex, init_ney, max_lmax)

    print(
        f"\n--- TO + Dynamic h-Adaptivity ({problem_name}) --- "
        f"volfrac={volfrac}, penal={penal_init}->{penal_final}, rmin={rmin}"
    )

    # --- Save initial mesh figure ---
    plot_initial_mesh(
        mesh,
        title=(
            f"{problem_name} — initial mesh  "
            f"({init_nex}x{init_ney} = {mesh.num_elems} elems, "
            f"{mesh.num_nodes * 2} DOFs)"
        ),
        file_name=f"{prefix}_initial_mesh.png",
    )

    for step in range(max_steps):
        n_dof = mesh.num_nodes * 2
        if n_dof > max_dofs:
            print(f"Step {step}: [STOP] DOFs {n_dof} > max_dofs {max_dofs}")
            break

        print(f"Step {step}: elems={mesh.num_elems}, dofs={n_dof}, penal={penal:.1f}")

        # --- FE analysis ---
        fixed_dofs = problem.get_fixed_dofs(mesh)
        load_fn = lambda nd, nodes: problem.get_loads(nd, nodes)

        elem_scale = rho_min + (1.0 - rho_min) * rho ** penal

        t0 = time()
        K, F, C_proj = assemble_global_system(
            mesh.nodes,
            mesh.elems,
            D,
            problem.t,
            load_fn,
            fixed_dofs,
            elem_stiffness_scale=elem_scale,
        )
        u_raw = solve_linear_system(K, F)
        u = C_proj @ u_raw if C_proj is not None else u_raw
        solve_time = time() - t0

        n_free = _count_free_unknowns(n_dof, fixed_dofs, C_proj)

        # Fill deferred DOF count from previous adaptation event
        if amr_event_states and amr_event_states[-1]["dofs"] is None:
            amr_event_states[-1]["dofs"] = n_free

        # --- Compliance & sensitivities ---
        elem_areas = _element_areas(mesh)
        ce = _element_compliance_terms(mesh.nodes, mesh.elems, u, D, problem.t)
        compliance = float(np.sum(elem_scale * ce))

        dc = -penal * (1.0 - rho_min) * np.maximum(rho, rho_min) ** (penal - 1.0) * ce
        dc = _filter_sensitivities(mesh, rho, dc, rmin=rmin, elem_areas=elem_areas)

        # --- OC update ---
        rho_prev = rho.copy()
        rho_new = _oc_update(
            rho,
            dc,
            areas=elem_areas,
            volfrac_target=volfrac,
            move=move_limit,
            rho_min=rho_min,
        )

        rho_delta = np.abs(rho_new - rho_prev)
        density_change = float(np.max(rho_delta))
        rel_l1_diff_pct = (
            100.0
            * float(np.sum(rho_delta * elem_areas))
            / max(float(np.sum(np.abs(rho_prev) * elem_areas)), 1e-14)
        )
        rho = rho_new

        vol_now = float(np.sum(rho * elem_areas) / max(np.sum(elem_areas), 1e-14))
        lmax_now = _max_refinement_level(mesh)
        rel_comp_change = (
            np.inf
            if prev_compliance is None
            else float(
                abs(compliance - prev_compliance) / max(abs(prev_compliance), 1e-14)
            )
        )
        prev_compliance = compliance

        # --- Logging ---
        step_hist.append(step)
        dof_hist.append(n_free)
        lmax_hist.append(lmax_now)
        rel_l1_hist.append(rel_l1_diff_pct)
        amr_rows.append(
            {
                "step": step,
                "lmax": lmax_now,
                "elems": mesh.num_elems,
                "dofs": n_free,
                "compliance": compliance,
            }
        )

        rel_comp_txt = (
            "n/a" if not np.isfinite(rel_comp_change) else f"{100 * rel_comp_change:.2f}%"
        )
        print(
            f"  solve={solve_time:.3f}s | lmax={lmax_now} | "
            f"comp={compliance:.4e} | vol={vol_now:.3f} | "
            f"d_rho={density_change:.4f} | dL1={rel_l1_diff_pct:.2f}% | dC={rel_comp_txt}"
        )

        if save_debug_plots:
            plot_density_design(
                mesh,
                rho,
                iteration=step,
                title=(
                    f"{problem_name} | step {step} | "
                    f"N={mesh.num_elems} | penal={penal:.1f}"
                ),
                file_name=f"{prefix}_step_{step:02d}_design.png",
                threshold=None,
                cmap="gray_r",
            )

        # Snapshot on: first step, lmax change, or every ~20 steps
        take_snap = (
            last_snapshot_lmax is None
            or lmax_now != last_snapshot_lmax
            or (step > 0 and step % 20 == 0)
        )
        if take_snap:
            key_states.append(
                {
                    "step": step,
                    "lmax": lmax_now,
                    "mesh": mesh.copy(),
                    "rho": rho.copy(),
                    "rel_l1": rel_l1_diff_pct,
                    "elems": mesh.num_elems,
                    "dofs": n_free,
                }
            )
            last_snapshot_lmax = lmax_now

        # --- Convergence / p-continuation check ---
        converged = density_change < density_tol and rel_comp_change < adapt_comp_tol
        if converged and step >= 12:
            if penal < penal_final:
                penal = min(penal + penal_step, penal_final)
                print(f"  [P-CONTINUATION] penal -> {penal:.1f}")
                prev_compliance = None  # reset tracking after p change
            else:
                print(
                    f"  [CONVERGED] d_rho={density_change:.4f} < {density_tol} and "
                    f"dC={100 * rel_comp_change:.2f}% < {100 * adapt_comp_tol:.2f}%"
                )
                break

        if step >= max_steps - 1:
            break

        # --- Mesh adaptation ---
        do_adapt = _should_adapt(
            step=step,
            last_adapt_step=last_adapt_step,
            rel_comp_change=rel_comp_change,
            adapt_start_step=adapt_start_step,
            adapt_min_interval=adapt_min_interval,
            adapt_max_interval=adapt_max_interval,
            comp_tol=adapt_comp_tol,
        )
        if not do_adapt:
            continue

        # ==============================================================
        # Single-pass adaptation (Section 4, Fix #5)
        # 1. Mark on current mesh  2. Compatibility  3. Apply both
        # ==============================================================
        marked_refine, marked_coarsen = _select_paper_marks(
            mesh,
            rho,
            rmin=rmin,
            rho_s=rho_s,
            amr_band_scale=amr_band_scale,
        )
        if max_lmax >= 0 and marked_refine:
            elem_levels = _element_refinement_levels(mesh)
            marked_refine = [e for e in marked_refine if int(elem_levels[e]) < max_lmax]

        if save_debug_plots:
            plot_adaptivity_marks(
                mesh,
                refine_indices=marked_refine,
                coarsen_groups=marked_coarsen,
                title=f"{problem_name} step {step}",
                file_name=f"{prefix}_step_{step:02d}_marks.png",
            )

        # Compatibility sweep: drop coarsen groups that violate 1-irregular
        marked_coarsen = filter_coarsen_groups_1_irregular(mesh, marked_coarsen)
        coarsen_set = {int(e) for grp in marked_coarsen for e in grp}

        mesh_before = mesh.copy()
        changed = False

        # ---- Apply coarsening ----
        if marked_coarsen and mesh.num_elems > min_elems:
            areas_before = _element_areas(mesh)
            mesh_c, src_c = coarsen_marked_groups(
                mesh, marked_coarsen, return_elem_sources=True,
            )
            if mesh_c.num_elems < mesh.num_elems:
                rho = _map_field_by_sources(rho, src_c, source_weights=areas_before)

                # Map original refine marks through old->new index mapping
                old_to_new: dict[int, int] = {}
                for new_i, srcs in enumerate(src_c):
                    if len(srcs) == 1:
                        old_to_new[int(srcs[0])] = new_i
                marked_refine = [
                    old_to_new[e]
                    for e in marked_refine
                    if e not in coarsen_set and e in old_to_new
                ]

                mesh = mesh_c
                changed = True
                check_1_irregular(mesh)
                print(f"  Coarsened -> elems={mesh.num_elems}, dofs={mesh.num_nodes * 2}")

        # ---- Apply refinement (using original/mapped marks, no re-mark) ----
        if mesh.num_nodes * 2 >= int(0.92 * max_dofs):
            marked_refine = []
        if max_lmax >= 0 and marked_refine:
            elem_levels = _element_refinement_levels(mesh)
            marked_refine = [e for e in marked_refine if int(elem_levels[e]) < max_lmax]

        if marked_refine:
            areas_before = _element_areas(mesh)
            mesh_r, src_r = refine_marked_elements(
                mesh, marked_refine, return_elem_sources=True,
            )
            if mesh_r.num_elems > mesh.num_elems:
                rho = _map_field_by_sources(rho, src_r, source_weights=areas_before)
                mesh = mesh_r
                changed = True
                check_1_irregular(mesh)
                print(f"  Refined  -> elems={mesh.num_elems}, dofs={mesh.num_nodes * 2}")

        if changed:
            # Defer DOF recording: we have post-adaptation mesh/rho/elems
            # but n_free was computed for the *pre-adaptation* mesh.  Store
            # the snapshot without dofs; it will be filled at the next
            # step's FE solve (which assembles the adapted mesh).
            _pending_event = {
                "step": step,
                "lmax": _max_refinement_level(mesh),
                "mesh": mesh.copy(),
                "rho": rho.copy(),
                "elems": mesh.num_elems,
                "dofs": None,  # filled after next assembly
            }
            amr_event_states.append(_pending_event)
            if save_debug_plots:
                plot_mesh_transition(
                    mesh_before,
                    mesh,
                    operation="h-adapt",
                    step=step,
                    file_name=f"{prefix}_step_{step:02d}_mesh.png",
                )
            last_adapt_step = step
        else:
            print("  Adaptivity trigger hit, but no mesh changes from current marks.")
            last_adapt_step = step

        if len(rho) != mesh.num_elems:
            raise RuntimeError(
                "Density/mesh size mismatch after adaptation: "
                f"len(rho)={len(rho)}, elems={mesh.num_elems}"
            )

    # --- Post-processing ---
    actual_lmax = _max_refinement_level(mesh)

    # Flush any pending event DOF that was never filled (adaptation on last step).
    # Compute the reduced DOF count for the final (post-adaptation) mesh directly.
    if amr_event_states and amr_event_states[-1]["dofs"] is None:
        _flush_ndof = mesh.num_nodes * 2
        _flush_fixed = problem.get_fixed_dofs(mesh)
        _, _, _flush_C = assemble_global_system(
            mesh.nodes, mesh.elems, D, problem.t,
            lambda nd, nodes: problem.get_loads(nd, nodes),
            _flush_fixed,
            elem_stiffness_scale=np.ones(mesh.num_elems),
        )
        amr_event_states[-1]["dofs"] = _count_free_unknowns(
            _flush_ndof, _flush_fixed, _flush_C,
        )

    # Ensure final state is captured (n_free from last iteration)
    if step_hist:
        final_state = {
            "step": step_hist[-1],
            "lmax": actual_lmax,
            "mesh": mesh.copy(),
            "rho": rho.copy(),
            "rel_l1": rel_l1_hist[-1],
            "elems": mesh.num_elems,
            "dofs": dof_hist[-1],
        }
        if not key_states or key_states[-1]["step"] != final_state["step"]:
            key_states.append(final_state)

    # -- Snapshots (edge-only density, paper style) --
    if num_key_figs is not None and int(num_key_figs) > 0:
        selected_states = _select_evenly_spaced(key_states, int(num_key_figs))
    else:
        selected_states = key_states
    for i, st in enumerate(selected_states, start=1):
        plot_edge_density(
            st["mesh"],
            st["rho"],
            title=(
                f"{problem_name} | step {st['step']} | "
                f"lmax={st['lmax']} | elems={st['elems']} | "
                f"unknowns={st['dofs']} | rel L1={st['rel_l1']:.2f}%"
            ),
            file_name=f"{prefix}_snapshot_{i:02d}.png",
            rho_min=rho_min,
        )

    _write_amr_table(f"{prefix}_dynamic_amr_table.csv", amr_rows)
    plot_amr_convergence_efficiency(
        step_hist, rel_l1_hist, dof_hist, lmax_hist=lmax_hist,
        title=f"{problem_name}: Dynamic AMR",
        file_name=f"{prefix}_dynamic_amr_curve.png",
    )

    # -- Figure 4(a): BC / load schematic --
    plot_bc_load_schematic(
        problem.get_schematic(),
        file_name=f"{prefix}_fig4a_bc_load.png",
    )

    # -- Figure 6: edge-only density plots --
    # Build a separate list for fig6 so amr_event_states (Table 2) stays
    # strictly adaptation-event-only.
    fig6_pool = list(amr_event_states)  # shallow copy
    final_step = step_hist[-1] if step_hist else -1
    if fig6_pool:
        if final_step > fig6_pool[-1]["step"]:
            fig6_pool.append({
                "step": final_step,
                "lmax": actual_lmax,
                "mesh": mesh.copy(),
                "rho": rho.copy(),
                "elems": mesh.num_elems,
            })
    elif step_hist:
        fig6_pool.append({
            "step": final_step,
            "lmax": actual_lmax,
            "mesh": mesh.copy(),
            "rho": rho.copy(),
            "elems": mesh.num_elems,
        })

    if fig6_pool:
        fig6_picks = _select_evenly_spaced(fig6_pool, 3)
        for i, st in enumerate(fig6_picks, start=1):
            tag = chr(ord("a") + i - 1)
            plot_edge_density(
                st["mesh"],
                st["rho"],
                title=(
                    f"{problem_name} | step {st['step']} | "
                    f"lmax={st['lmax']} | {st['elems']} elems"
                ),
                file_name=f"{prefix}_fig6{tag}.png",
                rho_min=rho_min,
            )

    print(
        f"Saved outputs: {prefix}_snapshot_*.png, "
        f"{prefix}_dynamic_amr_curve.png, {prefix}_dynamic_amr_table.csv, "
        f"{prefix}_fig4a_bc_load.png, {prefix}_fig6*.png"
    )
    print(f"  Actual reached refinement level: lmax={actual_lmax}")
    return mesh, rho, actual_lmax, amr_event_states


# ===================================================================
# Static / Sequential AMR  (Costa & Alves / Stainko baseline)
# ===================================================================

def run_topopt_static_amr(
    problem_name: str = "cantilever",
    converge_steps: int = 200,
    volfrac: float = 0.50,
    penal: float = 3.0,
    rmin: float = 0.04,
    density_tol: float = 0.01,
    max_dofs: int = 120000,
    rho_s: float = 0.50,
    amr_band_scale: float = 1.0,
    move_limit: float = 0.08,
    max_lmax: int = 3,
    num_key_figs: int = 0,
    save_debug_plots: bool = False,
    init_nex: int = 64,
    init_ney: int = 32,
    comp_tol: float = 1e-2,
):
    """
    Sequential / static AMR baseline reproducing the approach of
    Costa & Alves (2003) and Stainko (2006), as critiqued in Section 2
    of Wang et al. (2010).

    Procedure
    ---------
    For each refinement level 0 .. max_lmax:
      1. Run topology optimisation to convergence on the *fixed* mesh.
      2. Refine solid and near-solid elements (no derefinement).
      3. Map densities to the new mesh and proceed.

    The coarse-level design is never revisited after refinement, which
    may confine the fine-level design to a suboptimal topology.
    """
    problem = _make_problem(problem_name)
    mesh = generate_uniform_mesh(problem.L, problem.H, nex=init_nex, ney=init_ney)

    E, nu = problem.get_material_props()
    D = get_constitutive_matrix(E, nu)

    rho = np.full(mesh.num_elems, volfrac, dtype=float)
    rho_min = 1e-3

    prefix = f"results_{problem_name}_static"
    _cleanup_previous_outputs(prefix)
    amr_rows: list[dict] = []
    key_states: list[dict] = []
    global_step = 0

    _effective_fine_resolution(init_nex, init_ney, max_lmax)

    print(
        f"\n--- TO + Static h-Refinement ({problem_name}) --- "
        f"volfrac={volfrac}, penal={penal}, rmin={rmin}"
    )

    # --- Save initial mesh figure ---
    plot_initial_mesh(
        mesh,
        title=(
            f"{problem_name} static — initial mesh  "
            f"({init_nex}x{init_ney} = {mesh.num_elems} elems)"
        ),
        file_name=f"{prefix}_initial_mesh.png",
    )

    rel_l1_diff_pct = 0.0  # initialise for logging
    n_free = 0  # safe default if DOF cap triggers before first solve

    for level in range(max_lmax + 1):
        print(f"\n=== Level {level}: elems={mesh.num_elems}, dofs={mesh.num_nodes * 2} ===")
        prev_compliance: float | None = None

        for local_step in range(converge_steps):
            n_dof = mesh.num_nodes * 2
            if n_dof > max_dofs:
                print(f"  Step {global_step}: [STOP] DOFs > max_dofs")
                break

            fixed_dofs = problem.get_fixed_dofs(mesh)
            load_fn = lambda nd, nodes: problem.get_loads(nd, nodes)
            elem_scale = rho_min + (1.0 - rho_min) * rho ** penal

            K, F, C_proj = assemble_global_system(
                mesh.nodes, mesh.elems, D, problem.t, load_fn, fixed_dofs,
                elem_stiffness_scale=elem_scale,
            )
            u_raw = solve_linear_system(K, F)
            u = C_proj @ u_raw if C_proj is not None else u_raw

            n_free = _count_free_unknowns(n_dof, fixed_dofs, C_proj)

            elem_areas = _element_areas(mesh)
            ce = _element_compliance_terms(mesh.nodes, mesh.elems, u, D, problem.t)
            compliance = float(np.sum(elem_scale * ce))

            dc = -penal * (1.0 - rho_min) * np.maximum(rho, rho_min) ** (penal - 1.0) * ce
            dc = _filter_sensitivities(mesh, rho, dc, rmin=rmin, elem_areas=elem_areas)

            rho_prev = rho.copy()
            rho = _oc_update(
                rho, dc, areas=elem_areas, volfrac_target=volfrac,
                move=move_limit, rho_min=rho_min,
            )

            density_change = float(np.max(np.abs(rho - rho_prev)))
            rel_comp_change = (
                np.inf if prev_compliance is None
                else float(abs(compliance - prev_compliance) / max(abs(prev_compliance), 1e-14))
            )
            prev_compliance = compliance

            lmax_now = _max_refinement_level(mesh)
            rel_l1_diff_pct = (
                100.0 * float(np.sum(np.abs(rho - rho_prev) * elem_areas))
                / max(float(np.sum(np.abs(rho_prev) * elem_areas)), 1e-14)
            )
            amr_rows.append({
                "step": global_step,
                "lmax": lmax_now,
                "elems": mesh.num_elems,
                "dofs": n_free,
                "compliance": compliance,
            })

            if local_step % 20 == 0 or density_change < density_tol:
                print(
                    f"  Step {global_step} (L{level}.{local_step}): "
                    f"comp={compliance:.4e} | d_rho={density_change:.4f}"
                )

            global_step += 1

            if (density_change < density_tol and rel_comp_change < comp_tol
                    and local_step > 10):
                print(f"  [CONVERGED on level {level}] d_rho={density_change:.4f}")
                break

        # Snapshot at end of this level
        key_states.append({
            "step": global_step - 1,
            "lmax": _max_refinement_level(mesh),
            "mesh": mesh.copy(),
            "rho": rho.copy(),
            "rel_l1": rel_l1_diff_pct,
            "elems": mesh.num_elems,
            "dofs": n_free,
        })

        # Refine (no derefinement) for next level
        if level < max_lmax:
            centroids = _element_centroids(mesh)
            solid = rho >= rho_s
            if np.any(solid):
                tree = cKDTree(centroids[solid])
                dist_to_solid = tree.query(centroids, k=1)[0]
            else:
                dist_to_solid = np.full(mesh.num_elems, np.inf)

            r_amr = amr_band_scale * rmin
            marked_refine = np.flatnonzero(
                (rho >= rho_s) | (dist_to_solid <= r_amr)
            ).tolist()

            if marked_refine:
                areas_before = _element_areas(mesh)
                mesh_r, src_r = refine_marked_elements(
                    mesh, marked_refine, return_elem_sources=True,
                )
                if mesh_r.num_elems > mesh.num_elems:
                    rho = _map_field_by_sources(rho, src_r, source_weights=areas_before)
                    mesh = mesh_r
                    print(f"  Refined -> elems={mesh.num_elems}, dofs={mesh.num_nodes * 2}")

    # --- Post-processing ---
    _write_amr_table(f"{prefix}_amr_table.csv", amr_rows)
    if num_key_figs is not None and int(num_key_figs) > 0:
        selected_states = _select_evenly_spaced(key_states, int(num_key_figs))
    else:
        selected_states = key_states
    for i, st in enumerate(selected_states, start=1):
        plot_edge_density(
            st["mesh"],
            st["rho"],
            title=(
                f"{problem_name} static | step {st['step']} | "
                f"lmax={st['lmax']} | elems={st['elems']}"
            ),
            file_name=f"{prefix}_snapshot_{i:02d}.png",
            rho_min=rho_min,
        )

    print(f"Saved outputs: {prefix}_snapshot_*.png, {prefix}_amr_table.csv")
    return mesh, rho


# ===================================================================
# Uniform reference run  (for Eq. 10 comparison)
# ===================================================================

def run_topopt_uniform(
    problem_name: str = "cantilever",
    max_steps: int = 300,
    volfrac: float = 0.50,
    penal_init: float = 1.0,
    penal_final: float = 3.0,
    penal_step: float = 0.5,
    rmin: float = 0.04,
    density_tol: float = 0.01,
    move_limit: float = 0.08,
    fine_nex: int = 256,
    fine_ney: int = 128,
    max_dofs: int = 500_000,
):
    """
    Run SIMP topology optimisation on a fixed uniform mesh at the finest
    resolution.  Used as the reference design for the D metric (Eq. 10).

    Parameters
    ----------
    max_dofs : int
        Safety guard — abort before solve if the uniform mesh exceeds
        this DOF count (direct sparse solve can exhaust memory).

    Returns
    -------
    mesh, rho, compliance, snapshots :
        Final mesh, density field, compliance, and a list of snapshots
        (intermediate + final) for Figure 4 uniform-track rendering.
    """
    problem = _make_problem(problem_name)
    mesh = generate_uniform_mesh(problem.L, problem.H, nex=fine_nex, ney=fine_ney)
    n_dof = mesh.num_nodes * 2

    if n_dof > max_dofs:
        raise RuntimeError(
            f"Uniform fine mesh {fine_nex}x{fine_ney} has {n_dof} DOFs, "
            f"exceeding max_dofs={max_dofs}.  Reduce max_lmax, reduce "
            f"init_nex/init_ney, or raise --max-dofs."
        )

    E, nu = problem.get_material_props()
    D = get_constitutive_matrix(E, nu)

    rho = np.full(mesh.num_elems, volfrac, dtype=float)
    rho_min = 1e-3
    penal = penal_init

    prefix = f"results_{problem_name}_uniform"
    _cleanup_previous_outputs(prefix)
    prev_compliance: float | None = None

    print(
        f"\n--- TO on Uniform Fine Mesh ({problem_name}) --- "
        f"{fine_nex}x{fine_ney} = {mesh.num_elems} elems, "
        f"{n_dof} DOFs, "
        f"volfrac={volfrac}, penal={penal_init}->{penal_final}, rmin={rmin}"
    )

    intermediate_state: dict | None = None
    midpoint_rho: np.ndarray | None = None
    final_step = 0

    for step in range(max_steps):
        n_dof = mesh.num_nodes * 2
        if step % 20 == 0:
            print(f"Step {step}: elems={mesh.num_elems}, dofs={n_dof}, penal={penal:.1f}")

        # --- FE analysis ---
        fixed_dofs = problem.get_fixed_dofs(mesh)
        load_fn = lambda nd, nodes: problem.get_loads(nd, nodes)
        elem_scale = rho_min + (1.0 - rho_min) * rho ** penal

        K, F, C_proj = assemble_global_system(
            mesh.nodes, mesh.elems, D, problem.t, load_fn, fixed_dofs,
            elem_stiffness_scale=elem_scale,
        )
        u_raw = solve_linear_system(K, F)
        u = C_proj @ u_raw if C_proj is not None else u_raw

        # --- Compliance & sensitivities ---
        elem_areas = _element_areas(mesh)
        ce = _element_compliance_terms(mesh.nodes, mesh.elems, u, D, problem.t)
        compliance = float(np.sum(elem_scale * ce))

        dc = -penal * (1.0 - rho_min) * np.maximum(rho, rho_min) ** (penal - 1.0) * ce
        dc = _filter_sensitivities(mesh, rho, dc, rmin=rmin, elem_areas=elem_areas)

        # --- OC update ---
        rho_prev = rho.copy()
        rho = _oc_update(
            rho, dc, areas=elem_areas, volfrac_target=volfrac,
            move=move_limit, rho_min=rho_min,
        )

        density_change = float(np.max(np.abs(rho - rho_prev)))
        rel_comp_change = (
            np.inf if prev_compliance is None
            else float(abs(compliance - prev_compliance) / max(abs(prev_compliance), 1e-14))
        )
        prev_compliance = compliance
        final_step = step

        # Capture midpoint snapshot for fallback intermediate
        if step == max_steps // 2 and midpoint_rho is None:
            midpoint_rho = rho.copy()

        # --- Convergence / p-continuation ---
        converged = density_change < density_tol and rel_comp_change < 1e-2
        if converged and step >= 12:
            if penal < penal_final:
                penal = min(penal + penal_step, penal_final)
                print(f"  [P-CONTINUATION] penal -> {penal:.1f}")
                prev_compliance = None
                if intermediate_state is None:
                    intermediate_state = {
                        "step": step, "mesh": mesh.copy(),
                        "rho": rho.copy(), "elems": mesh.num_elems,
                    }
            else:
                print(
                    f"  [CONVERGED] step {step}: d_rho={density_change:.4f}, "
                    f"comp={compliance:.4e}"
                )
                break

    # Fallback: use midpoint snapshot if no p-continuation event occurred
    if intermediate_state is None and final_step > 0:
        mid_rho = midpoint_rho if midpoint_rho is not None else rho.copy()
        intermediate_state = {
            "step": final_step // 2, "mesh": mesh.copy(),
            "rho": mid_rho, "elems": mesh.num_elems,
        }

    # Save final design
    plot_edge_density(
        mesh, rho,
        title=(
            f"{problem_name} uniform | {fine_nex}x{fine_ney} | "
            f"comp={compliance:.4e}"
        ),
        file_name=f"{prefix}_final.png",
        rho_min=rho_min,
    )
    print(
        f"Uniform reference done: {fine_nex}x{fine_ney}, "
        f"compliance={compliance:.4e}"
    )

    uniform_snapshots = []
    if intermediate_state is not None:
        uniform_snapshots.append(intermediate_state)
    uniform_snapshots.append({
        "step": final_step, "mesh": mesh.copy(),
        "rho": rho.copy(), "elems": mesh.num_elems,
    })

    return mesh, rho, compliance, uniform_snapshots


# ===================================================================
# Compare: AMR vs uniform reference  (Eq. 10)
# ===================================================================

def run_compare(
    problem_name: str,
    amr_kwargs: dict,
    uniform_kwargs: dict,
    init_nex: int = 64,
    init_ney: int = 32,
    max_dofs_uniform: int = 500_000,
):
    """Run dynamic AMR and uniform fine-mesh TO, then compute the
    relative design difference D (Eq. 10).

    The uniform reference resolution is set to match the *actually
    reached* AMR finest level (not the requested max_lmax), so the
    comparison is strictly apples-to-apples even when AMR stops early
    due to a DOF cap.
    """

    print("\n" + "=" * 60)
    print(f"  COMPARISON RUN: {problem_name}")
    print("=" * 60)

    # 1. Run AMR
    amr_mesh, amr_rho, actual_lmax, amr_event_states = run_topopt_h_adaptive(
        problem_name=problem_name, **amr_kwargs,
    )

    # 2. Compute uniform reference resolution from *actual* reached level
    fine_nex = init_nex * (2 ** actual_lmax)
    fine_ney = init_ney * (2 ** actual_lmax)
    print(
        f"\n  AMR reached lmax={actual_lmax} -> "
        f"uniform reference: {fine_nex}x{fine_ney}"
    )

    uniform_kwargs_actual = {**uniform_kwargs, "fine_nex": fine_nex, "fine_ney": fine_ney,
                             "max_dofs": max_dofs_uniform}

    # 3. Run uniform reference at the *actual* finest resolution
    fine_mesh, fine_rho, fine_comp, uniform_snapshots = run_topopt_uniform(
        problem_name=problem_name, **uniform_kwargs_actual,
    )

    # 4. Compute D for the final AMR design (Eq. 10)
    print(f"\n  Refining AMR mesh to uniform (lmax={actual_lmax}) for Eq. 10...")
    amr_uniform_mesh, amr_uniform_rho = _refine_mesh_to_uniform(
        amr_mesh, amr_rho, target_lmax=actual_lmax,
    )
    print(
        f"  Refined AMR mesh: {amr_uniform_mesh.num_elems} elems  "
        f"(uniform ref: {fine_mesh.num_elems} elems)"
    )

    D_metric, rho_diff_field = _match_and_compare_uniform(
        fine_mesh, fine_rho, amr_uniform_mesh, amr_uniform_rho,
    )

    print("\n" + "-" * 60)
    print(
        f"  D(rho_uniform, rho_AMR) = {D_metric:.4f}  "
        f"({100.0 * D_metric:.2f}%)"
    )
    print(
        f"  (Eq. 10 of Wang et al. 2010: "
        f"integral |rho_ref - rho_AMR| / integral rho_ref)"
    )
    print(
        f"  Uniform ref: {fine_nex}x{fine_ney}  |  "
        f"AMR actual lmax: {actual_lmax}"
    )
    print("-" * 60)

    # 5. Compute per-event D for Table 2
    prefix = f"results_{problem_name}"
    table2_rows: list[dict] = []
    if amr_event_states:
        print(f"\n  Computing Eq. 10 for {len(amr_event_states)} adaptation events...")
        for ev in amr_event_states:
            ev_uni_mesh, ev_uni_rho = _refine_mesh_to_uniform(
                ev["mesh"], ev["rho"], target_lmax=actual_lmax,
            )
            D_ev, _ = _match_and_compare_uniform(
                fine_mesh, fine_rho, ev_uni_mesh, ev_uni_rho,
            )
            table2_rows.append({
                "step": ev["step"],
                "lmax": ev["lmax"],
                "elems": ev["elems"],
                "dofs": ev["dofs"],
                "D_pct": 100.0 * D_ev,
            })
            print(
                f"    step {ev['step']:4d} | lmax={ev['lmax']} | "
                f"elems={ev['elems']:6d} | D={100 * D_ev:.2f}%"
            )
        _write_table2(f"{prefix}_table2.csv", table2_rows)

    # 6. Save difference map
    plot_edge_density(
        fine_mesh, np.abs(fine_rho - rho_diff_field),
        title=(
            f"{problem_name} | |rho_uniform - rho_AMR| | "
            f"D = {D_metric:.4f}"
        ),
        file_name=f"{prefix}_design_diff.png",
        rho_min=1e-6,
    )

    # 7. Figure 4(b)(c): edge-density on uniform ref (intermediate + final)
    for i, ust in enumerate(uniform_snapshots):
        tag = chr(ord("b") + i)  # b = intermediate, c = final
        label = "intermediate" if i == 0 else "final"
        plot_edge_density(
            ust["mesh"], ust["rho"],
            title=f"{problem_name} uniform {label} | step {ust['step']}",
            file_name=f"{prefix}_fig4{tag}_uniform_edge.png",
        )

    print(f"\n  All comparison outputs saved to {prefix}_*")
    return D_metric


# ===================================================================
# CLI
# ===================================================================

def _parse_args():
    parser = argparse.ArgumentParser(
        description="TO + h-adaptivity benchmark (Wang et al. 2010)"
    )
    parser.add_argument(
        "--problem", type=str, default="cantilever",
        choices=["cantilever", "mbb", "all"],
        help="Which benchmark to run",
    )
    parser.add_argument(
        "--mode", type=str, default="dynamic",
        choices=["dynamic", "static", "uniform", "compare", "both"],
        help=(
            "AMR mode: 'dynamic' (paper), 'static' (Costa/Stainko baseline), "
            "'uniform' (fine reference), 'compare' (dynamic + uniform + D metric), "
            "'both' (dynamic + static)"
        ),
    )
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--volfrac", type=float, default=0.50)
    parser.add_argument(
        "--penal-init", type=float, default=1.0,
        help="Initial SIMP penalisation (p-continuation start)",
    )
    parser.add_argument(
        "--penal-final", type=float, default=3.0,
        help="Final SIMP penalisation",
    )
    parser.add_argument(
        "--penal-step", type=float, default=0.5,
        help="Penalisation increment per continuation step",
    )
    parser.add_argument("--rmin", type=float, default=0.04)
    parser.add_argument("--density-tol", type=float, default=0.01)
    parser.add_argument("--max-dofs", type=int, default=300000)
    parser.add_argument(
        "--rho-s", type=float, default=0.50,
        help="Single density threshold separating solid from void",
    )
    parser.add_argument(
        "--amr-band-scale", type=float, default=1.0,
        help="r_AMR = amr_band_scale * rmin  (paper: 1.0)",
    )
    parser.add_argument("--adapt-start-step", type=int, default=3)
    parser.add_argument(
        "--adapt-min-interval", type=int, default=5,
        help="Min optimisation steps between adaptations (paper: 5)",
    )
    parser.add_argument(
        "--adapt-max-interval", type=int, default=10,
        help="Max optimisation steps between adaptations (paper: 10)",
    )
    parser.add_argument("--adapt-comp-tol", type=float, default=1e-2)
    parser.add_argument("--move-limit", type=float, default=0.08)
    parser.add_argument("--max-lmax", type=int, default=3)
    parser.add_argument(
        "--num-key-figs", type=int, default=0,
        help="Cap for snapshot count. 0 = save all lmax-milestone snapshots.",
    )
    parser.add_argument("--save-debug-plots", action="store_true")
    parser.add_argument("--init-nex", type=int, default=16)
    parser.add_argument("--init-ney", type=int, default=8)
    return parser.parse_args()


def main():
    args = _parse_args()
    problems = ["cantilever", "mbb"] if args.problem == "all" else [args.problem]

    fine_nex = args.init_nex * (2 ** args.max_lmax)
    fine_ney = args.init_ney * (2 ** args.max_lmax)

    # Shared kwarg dicts for AMR and uniform runs
    amr_kwargs = dict(
        max_steps=args.max_steps,
        volfrac=args.volfrac,
        penal_init=args.penal_init,
        penal_final=args.penal_final,
        penal_step=args.penal_step,
        rmin=args.rmin,
        density_tol=args.density_tol,
        max_dofs=args.max_dofs,
        rho_s=args.rho_s,
        amr_band_scale=args.amr_band_scale,
        adapt_start_step=args.adapt_start_step,
        adapt_min_interval=args.adapt_min_interval,
        adapt_max_interval=args.adapt_max_interval,
        adapt_comp_tol=args.adapt_comp_tol,
        move_limit=args.move_limit,
        max_lmax=args.max_lmax,
        num_key_figs=args.num_key_figs,
        save_debug_plots=args.save_debug_plots,
        init_nex=args.init_nex,
        init_ney=args.init_ney,
    )
    uniform_kwargs = dict(
        max_steps=args.max_steps,
        volfrac=args.volfrac,
        penal_init=args.penal_init,
        penal_final=args.penal_final,
        penal_step=args.penal_step,
        rmin=args.rmin,
        density_tol=args.density_tol,
        move_limit=args.move_limit,
        fine_nex=fine_nex,
        fine_ney=fine_ney,
    )

    modes = ["dynamic", "static"] if args.mode == "both" else [args.mode]

    for pname in problems:
        for mode in modes:
            if mode == "dynamic":
                run_topopt_h_adaptive(problem_name=pname, **amr_kwargs)
            elif mode == "static":
                run_topopt_static_amr(
                    problem_name=pname,
                    converge_steps=args.max_steps,
                    volfrac=args.volfrac,
                    penal=args.penal_final,
                    rmin=args.rmin,
                    density_tol=args.density_tol,
                    max_dofs=args.max_dofs,
                    rho_s=args.rho_s,
                    amr_band_scale=args.amr_band_scale,
                    move_limit=args.move_limit,
                    max_lmax=args.max_lmax,
                    num_key_figs=args.num_key_figs,
                    save_debug_plots=args.save_debug_plots,
                    init_nex=args.init_nex,
                    init_ney=args.init_ney,
                    comp_tol=args.adapt_comp_tol,
                )
            elif mode == "uniform":
                run_topopt_uniform(
                    problem_name=pname,
                    max_dofs=args.max_dofs,
                    **uniform_kwargs,
                )
            elif mode == "compare":
                run_compare(
                    problem_name=pname,
                    amr_kwargs=amr_kwargs,
                    uniform_kwargs=uniform_kwargs,
                    init_nex=args.init_nex,
                    init_ney=args.init_ney,
                    max_dofs_uniform=args.max_dofs,
                )


if __name__ == "__main__":
    main()
