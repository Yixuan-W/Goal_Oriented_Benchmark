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
import tempfile
from time import time


def _ensure_writable_cache_env():
    """Make Matplotlib/fontconfig cache dirs writable on clusters with read-only $HOME.

    Only sets env vars if they are not already set by the user.
    """
    tmp = tempfile.gettempdir()
    get_uid = getattr(os, "getuid", None)
    tag = str(get_uid() if callable(get_uid) else os.getpid())
    for var, sub in (
        ("MPLCONFIGDIR", f"hbench-mpl-{tag}"),
        ("XDG_CACHE_HOME", f"hbench-xdg-{tag}"),
    ):
        if var in os.environ:
            continue
        path = os.path.join(tmp, sub)
        os.environ[var] = path
        try:
            os.makedirs(path, exist_ok=True)
        except OSError:
            # If creation fails (e.g., restrictive TMPDIR), fall back to default behavior.
            pass


_ensure_writable_cache_env()

import numpy as np
from scipy.spatial import cKDTree

from hbench.common import get_constitutive_matrix
from hbench.core import (
    assemble_global_system,
    build_hanging_node_projection,
    compute_r_amr,
    count_free_unknowns,
    element_compliance_terms,
    filter_sensitivities,
    oc_update,
    select_paper_marks,
    should_adapt,
    solve_linear_system,
)
from hbench.mesh import (
    check_1_irregular,
    coarsen_marked_groups,
    element_areas,
    element_centroids,
    element_refinement_levels,
    filter_coarsen_groups_1_irregular,
    generate_uniform_mesh,
    map_field_by_sources,
    max_refinement_level,
    refine_marked_elements,
)
from hbench.problems import available_problem_names, make_problem
from hbench.utils import (
    plot_adaptivity_marks,
    plot_amr_convergence_efficiency,
    plot_bc_load_schematic,
    plot_edge_density,
    plot_initial_mesh,
    plot_mesh_transition,
)


# ===================================================================
# Helpers
# ===================================================================

_DEFAULT_PROBLEM_NAME = available_problem_names()[0]

# Global, problem-agnostic AMR controller policy used by default benchmark runs.
# These are intentionally fixed (not exposed as CLI knobs) to keep comparisons
# consistent across problems.
_GLOBAL_AMR_UTILITY_MIN_IMPROVE = 2e-3
_GLOBAL_AMR_UTILITY_PATIENCE = 3


def _make_problem(name: str):
    return make_problem(name)


def _paper_lmax(lmax_internal: int) -> int:
    """Map internal level indexing (0-based) to paper table indexing (1-based)."""
    return int(lmax_internal) + 1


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
    """Write AMR summary table.

    Note: output column ``lmax`` uses paper convention (1-based), not internal
    mesh-level indexing (0-based).
    """
    headers = ["opt_step", "lmax", "num_elem", "num_unknowns", "compliance"]
    with open(file_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            lmax_paper = int(r.get("lmax_paper", _paper_lmax(int(r["lmax"]))))
            writer.writerow(
                {
                    "opt_step": int(r["step"]),
                    "lmax": lmax_paper,
                    "num_elem": int(r["elems"]),
                    "num_unknowns": int(r["dofs"]),
                    "compliance": f"{float(r['compliance']):.6e}",
                }
            )


def _write_amr_events(
    file_name: str,
    event_states: list[dict],
    d_pct_by_step: dict[int, float] | None = None,
):
    """Write single AMR events CSV.

    Columns: opt_step, lmax, num_elem, num_unknowns, compliance_amr, D_pct_eq10.
    Note: output column ``lmax`` uses paper convention (1-based), not internal
    mesh-level indexing (0-based).
    d_pct_by_step maps step -> D (%%); if None, D_pct_eq10 is written as empty.
    """
    headers = [
        "opt_step", "lmax", "num_elem", "num_unknowns",
        "compliance_amr", "D_pct_eq10",
    ]
    with open(file_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for ev in event_states:
            step = int(ev["step"])
            dofs = ev.get("dofs")
            if dofs is None:
                dofs = 0
            lmax_paper = int(ev.get("lmax_paper", _paper_lmax(int(ev["lmax"]))))
            comp = ev.get("compliance")
            comp_txt = ""
            if comp is not None:
                try:
                    comp_f = float(comp)
                    if np.isfinite(comp_f):
                        comp_txt = f"{comp_f:.6e}"
                except (TypeError, ValueError):
                    comp_txt = ""
            row = {
                "opt_step": step,
                "lmax": lmax_paper,
                "num_elem": int(ev["elems"]),
                "num_unknowns": int(dofs),
                "compliance_amr": comp_txt,
                "D_pct_eq10": "",
            }
            if d_pct_by_step is not None and step in d_pct_by_step:
                row["D_pct_eq10"] = f"{float(d_pct_by_step[step]):.2f}"
            writer.writerow(row)
    print(f"  AMR events written: {file_name}")


def _write_uniform_summary(file_name: str, snapshots: list[dict]):
    """Write uniform summary CSV: 3 rows (early, mid, final). Columns:
    stage, opt_step, num_elem, num_unknowns, compliance, resolution_nex, resolution_ney."""
    headers = [
        "stage", "opt_step", "num_elem", "num_unknowns",
        "compliance", "resolution_nex", "resolution_ney",
    ]
    with open(file_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for s in snapshots:
            writer.writerow({
                "stage": s.get("stage", ""),
                "opt_step": int(s.get("step", 0)),
                "num_elem": int(s.get("elems", 0)),
                "num_unknowns": int(s.get("num_unknowns", 0)),
                "compliance": f"{float(s.get('compliance', 0)):.6e}",
                "resolution_nex": int(s.get("resolution_nex", 0)),
                "resolution_ney": int(s.get("resolution_ney", 0)),
            })
    print(f"  Uniform summary written: {file_name}")


def _write_controller_kpi(file_name: str, row: dict):
    """Write one-row controller KPI summary CSV."""
    headers = [
        "problem",
        "termination_reason",
        "final_step",
        "final_penal",
        "p_final_reached",
        "p_updates",
        "amr_mesh_changes",
        "amr_trigger_case_i",
        "amr_trigger_case_ii",
        "amr_trigger_case_iii",
        "mean_solve_time",
        "total_solve_time",
        "final_elems",
        "final_dofs",
        "final_compliance",
        "final_d_rho",
        "final_dC_pct",
        "remesh_counts_by_penal",
        "hard_max_multiplier",
        "coarsen_hysteresis",
        "rmin_filter_effective",
        "amr_utility_locks",
        "amr_utility_min_improve",
        "amr_utility_patience",
        "amr_utility_min_remeshes",
    ]
    with open(file_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in headers})
    print(f"  Controller KPI written: {file_name}")


def _cleanup_previous_outputs(prefix: str):
    patterns = [
        f"{prefix}_initial_mesh.png",
        f"{prefix}_step_*_marks.png",
        f"{prefix}_step_*_mesh.png",
        f"{prefix}_amr_*_filled.png",
        f"{prefix}_amr_*_binary.png",
        f"{prefix}_uniform_*_filled.png",
        f"{prefix}_uniform_*_binary.png",
        f"{prefix}_design_diff_filled.png",
        f"{prefix}_amr_uniform_final_*.png",
        f"{prefix}_history.png",
        f"{prefix}_error_convergence.png",
        f"{prefix}_snapshot_*.png",
        f"{prefix}_dynamic_amr_curve.png",
        f"{prefix}_amr_table.csv",
        f"{prefix}_amr_events.csv",
        f"{prefix}_controller_kpi.csv",
        f"{prefix}_uniform_summary.csv",
        f"{prefix}_amr_early.png",
        f"{prefix}_amr_mid.png",
        f"{prefix}_amr_final.png",
        f"{prefix}_uniform_early.png",
        f"{prefix}_uniform_mid.png",
        f"{prefix}_uniform_final.png",
        f"{prefix}_problem_schematic.png",
        f"{prefix}_bc_load.png",
        f"{prefix}_final.png",
        f"{prefix}_design_diff.png",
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
        f"  Effective finest resolution (max_lmax_internal={max_lmax}, "
        f"paper_lmax={_paper_lmax(max_lmax)}): "
        f"{fine_nex}x{fine_ney} = {fine_elems} elems, {fine_dofs} DOFs"
    )
    print(
        f"  -> A uniform reference mesh at this resolution has the same "
        f"element size as the finest AMR elements."
    )
    return fine_nex, fine_ney


def _effective_filter_rmin(
    rmin_user: float,
    rmin_min_elems: float,
    mesh,
    *,
    context: str = "",
) -> float:
    """Return filter radius with optional coarse-grid floor.

    The floor enforces at least ``rmin_min_elems`` element widths on the
    current base mesh to keep filtering active and problem-agnostic.
    """
    rmin_user = max(float(rmin_user), 0.0)
    rmin_min_elems = max(float(rmin_min_elems), 0.0)
    if rmin_min_elems <= 0.0:
        return rmin_user

    h_min = float(np.sqrt(np.min(element_areas(mesh))))
    rmin_floor = rmin_min_elems * h_min
    rmin_eff = max(rmin_user, rmin_floor)
    if rmin_eff > rmin_user + 1e-12:
        ctx = f" ({context})" if context else ""
        print(
            f"  [FILTER{ctx}] effective rmin raised from {rmin_user:.4f} to "
            f"{rmin_eff:.4f} to cover >= {rmin_min_elems:.2f} coarse elements "
            f"(h_min={h_min:.4f})."
        )
    return rmin_eff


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
        levels = element_refinement_levels(cur_mesh)
        to_refine = np.flatnonzero(levels < target_lmax).tolist()
        if not to_refine:
            break
        new_mesh, src = refine_marked_elements(
            cur_mesh, to_refine, return_elem_sources=True,
        )
        cur_rho = map_field_by_sources(cur_rho, src)
        cur_rho = np.clip(cur_rho, 1e-3, 1.0)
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

    c_ref = element_centroids(mesh_ref)
    c_cmp = element_centroids(mesh_cmp)
    areas = element_areas(mesh_ref)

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

def _evaluate_compliance_once(
    problem_name: str,
    mesh,
    rho: np.ndarray,
    penal: float,
    *,
    linear_solver: str = "minres",
    linear_rtol: float = 1e-8,
    linear_maxiter: int = 4000,
) -> tuple[float, dict]:
    """Compute compliance for a fixed density field on a given mesh.

    Used in compare-mode to evaluate AMR densities on the uniform reference mesh
    (apples-to-apples compliance).
    """
    problem = _make_problem(problem_name)
    E, nu = problem.get_material_props()
    D = get_constitutive_matrix(E, nu)

    rho = np.asarray(rho, dtype=float)
    rho_min = 1e-3
    fixed_dofs = problem.get_fixed_dofs(mesh)
    load_fn = lambda nd, nodes: problem.get_loads(nd, nodes)

    elem_scale = rho_min + (1.0 - rho_min) * np.maximum(rho, rho_min) ** float(penal)
    K, F, C_proj, K0_elems = assemble_global_system(
        mesh.nodes,
        mesh.elems,
        D,
        problem.t,
        load_fn,
        fixed_dofs,
        elem_stiffness_scale=elem_scale,
    )
    u_raw, lin_info = solve_linear_system(
        K,
        F,
        solver=linear_solver,
        minres_rtol=linear_rtol,
        minres_maxiter=linear_maxiter,
        warm_start_u=None,
        return_info=True,
    )
    u = C_proj @ u_raw if C_proj is not None else u_raw

    ce = element_compliance_terms(mesh.nodes, mesh.elems, u, D, problem.t, K0_elems=K0_elems)
    compliance = float(np.sum(elem_scale * ce))

    n_dof = mesh.num_nodes * 2
    lin_info = dict(lin_info or {})
    lin_info["num_unknowns"] = count_free_unknowns(n_dof, fixed_dofs, C_proj)
    return compliance, lin_info


# ===================================================================
# Dynamic AMR  (paper's proposed method)
# ===================================================================

def run_topopt_h_adaptive(
    problem_name: str = _DEFAULT_PROBLEM_NAME,
    max_steps: int = 1000,
    volfrac: float = 0.50,
    penal_init: float = 1.0,
    penal_final: float = 3.0,
    penal_step: float = 0.5,
    rmin: float = 0.04,
    density_tol: float = 0.01,
    velocity_tol: float = 0.003,
    d_rho_final_tol: float = 0.02,
    max_dofs: int = 500000,
    rho_s: float = 0.50,
    amr_band_scale: float = 1.0,
    coarsen_hysteresis: float = 1.25,
    adapt_start_step: int = 3,
    adapt_min_interval: int = 5,
    adapt_max_interval: int = 10,
    adapt_comp_tol: float = 1e-2,
    move_limit: float = 0.08,
    max_lmax: int = 2,
    save_debug_plots: bool = False,
    init_nex: int = 64,
    init_ney: int = 32,
    linear_solver: str = "minres",
    linear_rtol: float = 1e-8,
    linear_maxiter: int = 4000,
    linear_warm_start: bool = True,
    hard_max_multiplier: float = 3.0,
    post_adapt_cooldown_steps: int = 5,
    continuation_mesh_gap_steps: int = 5,
    rmin_min_elems: float = 1.5,
):
    """
    Dynamic AMR topology optimisation following Wang et al. (2010).

    Key features aligned with the paper:
      * Deterministic marking (ALL solid + band, ALL void groups).
      * Continual refinement + derefinement on every level.
      * p-continuation using area-weighted velocity (penal_init -> penal_final).
      * Single density threshold rho_s.
      * Paper-like adaptation triggers: CASE(i) compliance-stable,
        CASE(ii) unconditional max-interval, CASE(iii) starvation escape.
      * Global AMR band: r_AMR = amr_band_scale * rmin.
      * Coarsen hysteresis (coarsen at 1.25*r_AMR) to prevent mesh churn.
      * Timing: paper baseline uses adapt_min_interval=5, adapt_max_interval=10.
      * Utility-based remesh lock (last-resort safeguard, never blocks
        reaching target lmax at least once).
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
    move_limit = max(float(move_limit), 1e-14)
    hard_max_multiplier = max(float(hard_max_multiplier), 1.0)
    post_adapt_cooldown_steps = max(int(post_adapt_cooldown_steps), 0)
    continuation_mesh_gap_steps = max(int(continuation_mesh_gap_steps), 0)
    rmin_min_elems = max(float(rmin_min_elems), 0.0)
    post_penal_cooldown_steps = adapt_min_interval
    amr_utility_min_improve = float(_GLOBAL_AMR_UTILITY_MIN_IMPROVE)
    amr_utility_patience = int(_GLOBAL_AMR_UTILITY_PATIENCE)
    amr_utility_min_remeshes = max(
        6,
        2 * (int(max_lmax) + 1),
    )
    rmin_filter = _effective_filter_rmin(
        rmin_user=rmin,
        rmin_min_elems=rmin_min_elems,
        mesh=mesh,
        context="dynamic",
    )

    step_hist: list[int] = []
    dof_hist: list[int] = []
    lmax_hist: list[int] = []
    rel_l1_hist: list[float] = []
    amr_rows: list[dict] = []
    amr_event_states: list[dict] = []  # adaptation events only (for Table 2 / fig6_pool)
    pending_event_state: dict | None = None

    prefix = f"results_{problem_name}"
    _cleanup_previous_outputs(prefix)
    last_adapt_step = 0
    prev_compliance: float | None = None
    prev_u_raw: np.ndarray | None = None
    prev_mesh_nodes = None
    prev_mesh_elems = None
    lin_total_calls = 0
    lin_fallback_calls = 0
    lin_iter_hist: list[int] = []
    lin_res_hist: list[float] = []

    _effective_fine_resolution(init_nex, init_ney, max_lmax)

    print(
        f"\n--- TO + Dynamic h-Adaptivity ({problem_name}) --- "
        f"volfrac={volfrac}, penal={penal_init}->{penal_final}, rmin={rmin}"
    )
    if rmin_filter > float(rmin) + 1e-12:
        print(f"  Using effective filter radius rmin_eff={rmin_filter:.4f}")
    print(
        f"  [AMR CONTROL] paper-like triggers, "
        f"coarsen_hysteresis={coarsen_hysteresis:.2f}, "
        f"utility_patience={amr_utility_patience}"
    )
    last_p_change_step: int | None = None
    last_mesh_change_step: int | None = None
    remesh_count_by_penal: dict[float, int] = {}
    utility_lock_announced: set[float] = set()
    utility_low_gain_streak_by_penal: dict[float, int] = {}
    amr_trigger_counts = {
        "case_i_comp_stable": 0,
        "case_ii_max_interval": 0,
        "case_iii_starvation_escape": 0,
    }
    amr_utility_locks = 0
    last_adapt_precomp: float | None = None
    last_adapt_penal: float | None = None
    velocity_ratio_hist: list[float] = []
    solve_time_hist: list[float] = []
    termination_reason = "max_steps"
    num_p_updates = 0
    last_density_change = float("nan")
    last_rel_comp_change = float("nan")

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
            termination_reason = "dof_cap"
            break

        print(f"Step {step}: elems={mesh.num_elems}, dofs={n_dof}, penal={penal:.1f}")

        # --- FE analysis ---
        fixed_dofs = problem.get_fixed_dofs(mesh)
        load_fn = lambda nd, nodes: problem.get_loads(nd, nodes)

        elem_scale = rho_min + (1.0 - rho_min) * np.maximum(rho, rho_min) ** penal

        t0 = time()
        K, F, C_proj, K0_elems = assemble_global_system(
            mesh.nodes,
            mesh.elems,
            D,
            problem.t,
            load_fn,
            fixed_dofs,
            elem_stiffness_scale=elem_scale,
        )
        same_mesh = (
            linear_warm_start
            and prev_u_raw is not None
            and prev_mesh_nodes is mesh.nodes
            and prev_mesh_elems is mesh.elems
        )
        warm_start_u = prev_u_raw if same_mesh else None
        u_raw, lin_info = solve_linear_system(
            K,
            F,
            solver=linear_solver,
            minres_rtol=linear_rtol,
            minres_maxiter=linear_maxiter,
            warm_start_u=warm_start_u,
            return_info=True,
        )
        prev_u_raw = u_raw
        prev_mesh_nodes = mesh.nodes
        prev_mesh_elems = mesh.elems
        u = C_proj @ u_raw if C_proj is not None else u_raw
        solve_time = time() - t0

        if linear_solver == "minres":
            lin_total_calls += 1
            lin_fallback_calls += int(bool(lin_info.get("fallback_to_direct", False)))
            lin_iter_hist.append(int(lin_info.get("iterations", 0)))
            rr = float(lin_info.get("rel_residual", np.nan))
            if np.isfinite(rr):
                lin_res_hist.append(rr)

        n_free = count_free_unknowns(n_dof, fixed_dofs, C_proj)

        # --- Compliance & sensitivities ---
        elem_areas = element_areas(mesh)
        ce = element_compliance_terms(
            mesh.nodes, mesh.elems, u, D, problem.t, K0_elems=K0_elems
        )
        compliance = float(np.sum(elem_scale * ce))

        # Finalise previous adapt-event row with the first post-adaptation solve.
        if pending_event_state is not None:
            pending_event_state["dofs"] = n_free
            pending_event_state["compliance"] = compliance
            amr_event_states.append(pending_event_state)
            pending_event_state = None

        dc = -penal * (1.0 - rho_min) * np.maximum(rho, rho_min) ** (penal - 1.0) * ce
        dc = filter_sensitivities(mesh, rho, dc, rmin=rmin_filter, elem_areas=elem_areas)

        # --- OC update ---
        rho_prev = rho.copy()
        rho_new = oc_update(
            rho,
            dc,
            areas=elem_areas,
            volfrac_target=volfrac,
            move=move_limit,
            rho_min=rho_min,
        )

        rho_delta = np.abs(rho_new - rho_prev)
        # d_rho (max element change) is useful for SIMP/OC convergence and is
        # bounded by the OC move limit. For AMR triggering, we additionally
        # track an area-weighted mean change as a less outlier-sensitive
        # "velocity" signal on nonuniform meshes.
        abs_l1_change = float(np.sum(rho_delta * elem_areas))
        density_change = float(np.max(rho_delta))
        density_change_vel = abs_l1_change / max(float(np.sum(elem_areas)), 1e-14)
        velocity_ratio = density_change / move_limit
        rel_l1_diff_pct = (
            100.0
            * abs_l1_change
            / max(float(np.sum(np.abs(rho_prev) * elem_areas)), 1e-14)
        )
        rho = rho_new

        vol_now = float(np.sum(rho * elem_areas) / max(np.sum(elem_areas), 1e-14))
        lmax_now = max_refinement_level(mesh)
        lmax_paper_now = _paper_lmax(lmax_now)
        rel_comp_change = (
            np.inf
            if prev_compliance is None
            else float(
                abs(compliance - prev_compliance) / max(abs(prev_compliance), 1e-14)
            )
        )
        prev_compliance = compliance
        last_density_change = density_change
        last_rel_comp_change = rel_comp_change
        velocity_ratio_hist.append(velocity_ratio)
        solve_time_hist.append(solve_time)

        # --- Logging ---
        step_hist.append(step)
        dof_hist.append(n_free)
        lmax_hist.append(lmax_now)
        rel_l1_hist.append(rel_l1_diff_pct)
        amr_rows.append(
            {
                "step": step,
                "lmax": lmax_now,
                "lmax_paper": lmax_paper_now,
                "elems": mesh.num_elems,
                "dofs": n_free,
                "compliance": compliance,
            }
        )

        rel_comp_txt = (
            "n/a" if not np.isfinite(rel_comp_change) else f"{100 * rel_comp_change:.2f}%"
        )
        lin_txt = ""
        if linear_solver == "minres":
            iters = int(lin_info.get("iterations", 0))
            rr = float(lin_info.get("rel_residual", np.nan))
            rr_txt = f"{rr:.1e}" if np.isfinite(rr) else "n/a"
            ws = "1" if bool(lin_info.get("warm_start_used", False)) else "0"
            fb = "1" if bool(lin_info.get("fallback_to_direct", False)) else "0"
            lin_txt = f" | lin[it={iters},r={rr_txt},ws={ws},fb={fb}]"

        print(
            f"  solve={solve_time:.3f}s | lmax={lmax_paper_now} | "
            f"comp={compliance:.4e} | vol={vol_now:.3f} | "
            f"d_rho={density_change:.4f} | dL1={rel_l1_diff_pct:.2f}% | dC={rel_comp_txt}"
            f"{lin_txt}"
        )

        # --- Convergence / p-continuation check ---
        vel_converged = density_change_vel < velocity_tol
        comp_converged = rel_comp_change < adapt_comp_tol
        recent_mesh_change = (
            last_mesh_change_step is not None
            and (step - last_mesh_change_step) < continuation_mesh_gap_steps
        )

        # For p-advancement: use compliance convergence only.
        # Density velocity is unreliable during continuous AMR because every
        # remesh perturbs the field, keeping velocity artificially high.
        recent_p_change = (
            last_p_change_step is not None
            and (step - last_p_change_step) < post_penal_cooldown_steps
        )
        if comp_converged and step >= 12:
            if penal < penal_final:
                if not recent_mesh_change and not recent_p_change:
                    penal = min(penal + penal_step, penal_final)
                    num_p_updates += 1
                    print(f"  [P-CONTINUATION] penal -> {penal:.1f}")
                    prev_compliance = None
                    last_p_change_step = step
                    last_adapt_precomp = None
                    last_adapt_penal = None
            elif vel_converged and density_change < d_rho_final_tol:
                print(
                    f"  [CONVERGED] d_rho_vel={density_change_vel:.5f} < {velocity_tol}"
                    f", d_rho={density_change:.4f} < {d_rho_final_tol}"
                    f", dC={100 * rel_comp_change:.2f}% < {100 * adapt_comp_tol:.2f}%"
                )
                termination_reason = "converged"
                break

        if step >= max_steps - 1:
            termination_reason = "max_steps"
            break

        # --- Mesh adaptation ---
        # Short post-remesh cooldown (all triggers suppressed).
        if last_mesh_change_step is not None:
            if step - last_mesh_change_step < post_adapt_cooldown_steps:
                continue

        do_adapt, adapt_reason = should_adapt(
            step=step,
            last_adapt_step=last_adapt_step,
            rel_comp_change=rel_comp_change,
            adapt_start_step=adapt_start_step,
            adapt_min_interval=adapt_min_interval,
            adapt_max_interval=adapt_max_interval,
            comp_tol=adapt_comp_tol,
            hard_max_multiplier=hard_max_multiplier,
        )
        if not do_adapt:
            continue

        # After a p-change, suppress only case_i (proactive/compliance-stable).
        # Case_ii (max-interval) and case_iii (starvation escape) remain active
        # so the mesh can refine between rapid p-continuation advances.
        in_penal_cooldown = (
            last_p_change_step is not None
            and step - last_p_change_step < post_penal_cooldown_steps
        )
        if in_penal_cooldown and adapt_reason == "case_i_comp_stable":
            continue

        if adapt_reason in amr_trigger_counts:
            amr_trigger_counts[adapt_reason] += 1

        # --- Utility lock (last-resort safeguard) ---
        # Never prevents reaching target lmax at least once.
        penal_key = round(float(penal), 3)
        remesh_count_this_penal = remesh_count_by_penal.get(penal_key, 0)
        has_reached_target_lmax = max_refinement_level(mesh) >= max_lmax

        improve_since_last_adapt = float("nan")
        same_penal_as_last_adapt = (
            last_adapt_penal is not None
            and abs(float(last_adapt_penal) - float(penal)) < 1e-12
            and last_adapt_precomp is not None
        )
        if same_penal_as_last_adapt:
            improve_since_last_adapt = (
                (float(last_adapt_precomp) - compliance)
                / max(abs(float(last_adapt_precomp)), 1e-14)
            )

        if (
            has_reached_target_lmax
            and num_p_updates > 0
            and same_penal_as_last_adapt
            and np.isfinite(improve_since_last_adapt)
        ):
            low_gain_streak = utility_low_gain_streak_by_penal.get(penal_key, 0)
            if (
                remesh_count_this_penal >= amr_utility_min_remeshes
                and improve_since_last_adapt < amr_utility_min_improve
            ):
                low_gain_streak += 1
            else:
                low_gain_streak = 0
            utility_low_gain_streak_by_penal[penal_key] = low_gain_streak

            if low_gain_streak >= amr_utility_patience:
                if penal_key not in utility_lock_announced:
                    utility_lock_announced.add(penal_key)
                    amr_utility_locks += 1
                    print(
                        "  [AMR CONTROL] low remesh utility at "
                        f"p={penal_key:.2f}; suppressing AMR at this penal."
                    )
                continue

        rel_comp_pct_txt = (
            "n/a"
            if not np.isfinite(rel_comp_change)
            else f"{100.0 * rel_comp_change:.2f}%"
        )
        print(
            f"  [AMR TRIGGER] {adapt_reason} | since_last={step - last_adapt_step} | "
            f"dC={rel_comp_pct_txt} | "
            f"d_rho={density_change:.4f} | d_rho_vel={density_change_vel:.4f}"
        )
        last_adapt_precomp = compliance
        last_adapt_penal = float(penal)

        # ==============================================================
        # Single-pass adaptation (Section 4, Fix #5)
        # 1. Mark on current mesh  2. Compatibility  3. Apply both
        # ==============================================================
        marked_refine, marked_coarsen = select_paper_marks(
            mesh,
            rho,
            rmin=rmin_filter,
            rho_s=rho_s,
            amr_band_scale=amr_band_scale,
            coarsen_hysteresis=coarsen_hysteresis,
        )
        if max_lmax >= 0 and marked_refine:
            elem_levels = element_refinement_levels(mesh)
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
            areas_before = element_areas(mesh)
            mesh_c, src_c = coarsen_marked_groups(
                mesh, marked_coarsen, return_elem_sources=True,
            )
            if mesh_c.num_elems < mesh.num_elems:
                rho = map_field_by_sources(rho, src_c, source_weights=areas_before)
                rho = np.clip(rho, rho_min, 1.0)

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
            elem_levels = element_refinement_levels(mesh)
            marked_refine = [e for e in marked_refine if int(elem_levels[e]) < max_lmax]

        if marked_refine:
            areas_before = element_areas(mesh)
            mesh_r, src_r = refine_marked_elements(
                mesh, marked_refine, return_elem_sources=True,
            )
            if mesh_r.num_elems > mesh.num_elems:
                rho = map_field_by_sources(rho, src_r, source_weights=areas_before)
                rho = np.clip(rho, rho_min, 1.0)
                mesh = mesh_r
                changed = True
                check_1_irregular(mesh)
                print(f"  Refined  -> elems={mesh.num_elems}, dofs={mesh.num_nodes * 2}")

        if changed:
            pending_event_state = {
                "step": step,
                "lmax": max_refinement_level(mesh),
                "lmax_paper": _paper_lmax(max_refinement_level(mesh)),
                "mesh": mesh.copy(),
                "rho": rho.copy(),
                "elems": mesh.num_elems,
            }
            if save_debug_plots:
                plot_mesh_transition(
                    mesh_before,
                    mesh,
                    operation="h-adapt",
                    step=step,
                    file_name=f"{prefix}_step_{step:02d}_mesh.png",
                )
            last_adapt_step = step
            last_mesh_change_step = step
            remesh_count_by_penal[penal_key] = remesh_count_by_penal.get(penal_key, 0) + 1
            prev_u_raw = None
            prev_mesh_nodes = None
            prev_mesh_elems = None
            prev_compliance = None
        else:
            print("  Adaptivity trigger hit, but no mesh changes from current marks.")
            last_adapt_step = step

        if len(rho) != mesh.num_elems:
            raise RuntimeError(
                "Density/mesh size mismatch after adaptation: "
                f"len(rho)={len(rho)}, elems={mesh.num_elems}"
            )

    # --- Post-processing ---
    if pending_event_state is not None:
        # No subsequent solve was performed (e.g., stop condition right after
        # adaptation). Keep the event, compute DOFs exactly, and leave
        # compliance blank instead of mixing pre/post-adaptation values.
        _fixed = problem.get_fixed_dofs(mesh)
        _C = build_hanging_node_projection(mesh.nodes, mesh.elems, _fixed)
        pending_event_state["dofs"] = count_free_unknowns(mesh.num_nodes * 2, _fixed, _C)
        pending_event_state["compliance"] = None
        amr_event_states.append(pending_event_state)

    actual_lmax = max_refinement_level(mesh)

    final_step_idx = step_hist[-1] if step_hist else -1
    final_dofs = dof_hist[-1] if dof_hist else mesh.num_nodes * 2
    final_compliance = float(amr_rows[-1]["compliance"]) if amr_rows else float("nan")
    final_dC_pct = (
        100.0 * last_rel_comp_change if np.isfinite(last_rel_comp_change) else float("nan")
    )
    remesh_counts_txt = ";".join(
        f"{k:.2f}:{v}" for k, v in sorted(remesh_count_by_penal.items(), key=lambda kv: kv[0])
    )
    p_final_reached = float(penal) >= float(penal_final) - 1e-12

    _write_amr_events(f"{prefix}_amr_events.csv", amr_event_states, d_pct_by_step=None)
    compliance_hist = [r["compliance"] for r in amr_rows]
    _write_controller_kpi(
        f"{prefix}_controller_kpi.csv",
        {
            "problem": problem_name,
            "termination_reason": termination_reason,
            "final_step": final_step_idx,
            "final_penal": f"{float(penal):.4f}",
            "p_final_reached": int(bool(p_final_reached)),
            "p_updates": num_p_updates,
            "amr_mesh_changes": int(sum(remesh_count_by_penal.values())),
            "amr_trigger_case_i": amr_trigger_counts["case_i_comp_stable"],
            "amr_trigger_case_ii": amr_trigger_counts["case_ii_max_interval"],
            "amr_trigger_case_iii": amr_trigger_counts["case_iii_starvation_escape"],
            "mean_solve_time": (
                f"{float(np.mean(np.asarray(solve_time_hist, dtype=float))):.6f}"
                if solve_time_hist
                else ""
            ),
            "total_solve_time": (
                f"{float(np.sum(np.asarray(solve_time_hist, dtype=float))):.6f}"
                if solve_time_hist
                else ""
            ),
            "final_elems": mesh.num_elems,
            "final_dofs": final_dofs,
            "final_compliance": (
                f"{float(final_compliance):.6e}" if np.isfinite(final_compliance) else ""
            ),
            "final_d_rho": (
                f"{float(last_density_change):.6f}" if np.isfinite(last_density_change) else ""
            ),
            "final_dC_pct": f"{final_dC_pct:.6f}" if np.isfinite(final_dC_pct) else "",
            "remesh_counts_by_penal": remesh_counts_txt,
            "hard_max_multiplier": hard_max_multiplier,
            "coarsen_hysteresis": coarsen_hysteresis,
            "rmin_filter_effective": f"{float(rmin_filter):.6f}",
            "amr_utility_locks": amr_utility_locks,
            "amr_utility_min_improve": f"{float(amr_utility_min_improve):.6f}",
            "amr_utility_patience": amr_utility_patience,
            "amr_utility_min_remeshes": amr_utility_min_remeshes,
        },
    )
    plot_amr_convergence_efficiency(
        step_hist, rel_l1_hist, dof_hist, lmax_hist=lmax_hist,
        compliance_hist=compliance_hist,
        title=f"{problem_name}: Dynamic AMR",
        file_name=f"{prefix}_dynamic_amr_curve.png",
    )

    # -- Problem schematic (BC / load diagram) --
    plot_bc_load_schematic(
        problem.get_schematic(),
        file_name=f"{prefix}_problem_schematic.png",
    )

    # -- AMR early / mid / final: 3 evenly-spaced picks (adaptation events + final) --
    fig6_pool = list(amr_event_states)
    final_step = step_hist[-1] if step_hist else -1
    if fig6_pool:
        if final_step > fig6_pool[-1]["step"]:
            fig6_pool.append({
                "step": final_step,
                "lmax": actual_lmax,
                "lmax_paper": _paper_lmax(actual_lmax),
                "mesh": mesh.copy(),
                "rho": rho.copy(),
                "elems": mesh.num_elems,
            })
    elif step_hist:
        fig6_pool.append({
            "step": final_step,
            "lmax": actual_lmax,
            "lmax_paper": _paper_lmax(actual_lmax),
            "mesh": mesh.copy(),
            "rho": rho.copy(),
            "elems": mesh.num_elems,
        })

    amr_names = ["amr_early", "amr_mid", "amr_final"]
    if fig6_pool:
        fig6_picks = _select_evenly_spaced(fig6_pool, 3)
        if len(fig6_picks) < 3:
            print(
                f"  [WARNING] AMR has only {len(fig6_picks)} state(s) for early/mid/final; "
                f"only {len(fig6_picks)} of 3 PNGs (amr_early/mid/final) will be written."
            )
        for i, st in enumerate(fig6_picks):
            name = amr_names[i] if i < 3 else f"amr_{i+1}"
            plot_edge_density(
                st["mesh"],
                st["rho"],
                title=(
                    f"{problem_name} | step {st['step']} | "
                    f"lmax={int(st.get('lmax_paper', _paper_lmax(st['lmax'])))} | "
                    f"{st['elems']} elems"
                ),
                file_name=f"{prefix}_{name}.png",
                rho_min=rho_min,
            )

    print(
        f"Saved: {prefix}_initial_mesh.png, {prefix}_problem_schematic.png, "
        f"{prefix}_amr_early/mid/final.png, {prefix}_dynamic_amr_curve.png, "
        f"{prefix}_amr_events.csv, {prefix}_controller_kpi.csv"
    )
    print(
        "  AMR controller summary: "
        f"reason={termination_reason}, p_updates={num_p_updates}, "
        f"mesh_changes={int(sum(remesh_count_by_penal.values()))}, "
        f"utility_locks={amr_utility_locks}, "
        f"triggers(i/ii/iii)="
        f"{amr_trigger_counts['case_i_comp_stable']}/"
        f"{amr_trigger_counts['case_ii_max_interval']}/"
        f"{amr_trigger_counts['case_iii_starvation_escape']}"
    )
    if linear_solver == "minres" and lin_total_calls > 0:
        med_it = int(np.median(np.asarray(lin_iter_hist, dtype=float)))
        med_rr = (
            float(np.median(np.asarray(lin_res_hist, dtype=float)))
            if lin_res_hist
            else float("nan")
        )
        rr_txt = f"{med_rr:.2e}" if np.isfinite(med_rr) else "n/a"
        print(
            f"  Linear solver summary: minres calls={lin_total_calls}, "
            f"fallbacks={lin_fallback_calls}, median_it={med_it}, "
            f"median_relres={rr_txt}"
        )
    print(
        "  Actual reached refinement level: "
        f"lmax={_paper_lmax(actual_lmax)} (internal={actual_lmax})"
    )
    return mesh, rho, actual_lmax, amr_event_states


# ===================================================================
# Static / Sequential AMR  (Costa & Alves / Stainko baseline)
# ===================================================================

def run_topopt_static_amr(
    problem_name: str = _DEFAULT_PROBLEM_NAME,
    converge_steps: int = 1000,
    volfrac: float = 0.50,
    penal: float = 3.0,
    rmin: float = 0.04,
    rmin_min_elems: float = 1.5,
    density_tol: float = 0.01,
    max_dofs: int = 500000,
    rho_s: float = 0.50,
    amr_band_scale: float = 1.0,
    move_limit: float = 0.08,
    max_lmax: int = 2,
    num_key_figs: int = 0,
    init_nex: int = 64,
    init_ney: int = 32,
    comp_tol: float = 1e-2,
    linear_solver: str = "minres",
    linear_rtol: float = 1e-8,
    linear_maxiter: int = 4000,
    linear_warm_start: bool = True,
):
    """
    Sequential / static AMR baseline reproducing the approach of
    Costa & Alves (2003) and Stainko (2006), as critiqued in Section 2
    of Wang et al. (2010).

    Procedure
    ---------
    For each refinement level 0 .. max_lmax (internal indexing):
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
    rmin_filter = _effective_filter_rmin(
        rmin_user=rmin,
        rmin_min_elems=rmin_min_elems,
        mesh=mesh,
        context="static",
    )

    rho = np.full(mesh.num_elems, volfrac, dtype=float)
    rho_min = 1e-3

    prefix = f"results_{problem_name}_static"
    _cleanup_previous_outputs(prefix)
    amr_rows: list[dict] = []
    key_states: list[dict] = []
    global_step = 0
    prev_u_raw: np.ndarray | None = None
    prev_mesh_nodes = None
    prev_mesh_elems = None
    lin_total_calls = 0
    lin_fallback_calls = 0
    lin_iter_hist: list[int] = []
    lin_res_hist: list[float] = []

    _effective_fine_resolution(init_nex, init_ney, max_lmax)

    print(
        f"\n--- TO + Static h-Refinement ({problem_name}) --- "
        f"volfrac={volfrac}, penal={penal}, rmin={rmin_filter}"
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
        print(
            f"\n=== Level {level} (paper lmax={_paper_lmax(level)}): "
            f"elems={mesh.num_elems}, dofs={mesh.num_nodes * 2} ==="
        )
        prev_compliance: float | None = None

        for local_step in range(converge_steps):
            n_dof = mesh.num_nodes * 2
            if n_dof > max_dofs:
                print(f"  Step {global_step}: [STOP] DOFs > max_dofs")
                break

            fixed_dofs = problem.get_fixed_dofs(mesh)
            load_fn = lambda nd, nodes: problem.get_loads(nd, nodes)
            elem_scale = rho_min + (1.0 - rho_min) * np.maximum(rho, rho_min) ** penal

            K, F, C_proj, K0_elems = assemble_global_system(
                mesh.nodes, mesh.elems, D, problem.t, load_fn, fixed_dofs,
                elem_stiffness_scale=elem_scale,
            )
            same_mesh = (
                linear_warm_start
                and prev_u_raw is not None
                and prev_mesh_nodes is mesh.nodes
                and prev_mesh_elems is mesh.elems
            )
            warm_start_u = prev_u_raw if same_mesh else None
            u_raw, lin_info = solve_linear_system(
                K,
                F,
                solver=linear_solver,
                minres_rtol=linear_rtol,
                minres_maxiter=linear_maxiter,
                warm_start_u=warm_start_u,
                return_info=True,
            )
            prev_u_raw = u_raw
            prev_mesh_nodes = mesh.nodes
            prev_mesh_elems = mesh.elems
            u = C_proj @ u_raw if C_proj is not None else u_raw

            if linear_solver == "minres":
                lin_total_calls += 1
                lin_fallback_calls += int(bool(lin_info.get("fallback_to_direct", False)))
                lin_iter_hist.append(int(lin_info.get("iterations", 0)))
                rr = float(lin_info.get("rel_residual", np.nan))
                if np.isfinite(rr):
                    lin_res_hist.append(rr)

            n_free = count_free_unknowns(n_dof, fixed_dofs, C_proj)

            elem_areas = element_areas(mesh)
            ce = element_compliance_terms(
                mesh.nodes, mesh.elems, u, D, problem.t, K0_elems=K0_elems
            )
            compliance = float(np.sum(elem_scale * ce))

            dc = -penal * (1.0 - rho_min) * np.maximum(rho, rho_min) ** (penal - 1.0) * ce
            dc = filter_sensitivities(mesh, rho, dc, rmin=rmin_filter, elem_areas=elem_areas)

            rho_prev = rho.copy()
            rho = oc_update(
                rho, dc, areas=elem_areas, volfrac_target=volfrac,
                move=move_limit, rho_min=rho_min,
            )

            density_change = float(np.max(np.abs(rho - rho_prev)))
            rel_comp_change = (
                np.inf if prev_compliance is None
                else float(abs(compliance - prev_compliance) / max(abs(prev_compliance), 1e-14))
            )
            prev_compliance = compliance

            lmax_now = max_refinement_level(mesh)
            rel_l1_diff_pct = (
                100.0 * float(np.sum(np.abs(rho - rho_prev) * elem_areas))
                / max(float(np.sum(np.abs(rho_prev) * elem_areas)), 1e-14)
            )
            amr_rows.append({
                "step": global_step,
                "lmax": lmax_now,
                "lmax_paper": _paper_lmax(lmax_now),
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
            "lmax": max_refinement_level(mesh),
            "lmax_paper": _paper_lmax(max_refinement_level(mesh)),
            "mesh": mesh.copy(),
            "rho": rho.copy(),
            "rel_l1": rel_l1_diff_pct,
            "elems": mesh.num_elems,
            "dofs": n_free,
        })

        # Refine (no derefinement) for next level
        if level < max_lmax:
            centroids = element_centroids(mesh)
            solid = rho >= rho_s
            if np.any(solid):
                tree = cKDTree(centroids[solid])
                dist_to_solid = tree.query(centroids, k=1)[0]
            else:
                dist_to_solid = np.full(mesh.num_elems, np.inf)

            r_amr = compute_r_amr(rmin=rmin_filter, amr_band_scale=amr_band_scale)
            marked_refine = np.flatnonzero(
                (rho >= rho_s) | (dist_to_solid <= r_amr)
            ).tolist()

            if marked_refine:
                areas_before = element_areas(mesh)
                mesh_r, src_r = refine_marked_elements(
                    mesh, marked_refine, return_elem_sources=True,
                )
                if mesh_r.num_elems > mesh.num_elems:
                    rho = map_field_by_sources(rho, src_r, source_weights=areas_before)
                    rho = np.clip(rho, rho_min, 1.0)
                    mesh = mesh_r
                    prev_u_raw = None
                    prev_mesh_nodes = None
                    prev_mesh_elems = None
                    print(f"  Refined -> elems={mesh.num_elems}, dofs={mesh.num_nodes * 2}")

    # --- Post-processing ---
    _write_amr_table(f"{prefix}_amr_table.csv", amr_rows)
    if num_key_figs is not None and int(num_key_figs) > 0:
        selected_states = _select_evenly_spaced(key_states, int(num_key_figs))
    else:
        selected_states = key_states
    # Static mode intentionally keeps *_snapshot_*.png outputs; separate from
    # compare-mode minimal output design.
    for i, st in enumerate(selected_states, start=1):
        plot_edge_density(
            st["mesh"],
            st["rho"],
            title=(
                f"{problem_name} static | step {st['step']} | "
                f"lmax={int(st.get('lmax_paper', _paper_lmax(st['lmax'])))} | "
                f"elems={st['elems']}"
            ),
            file_name=f"{prefix}_snapshot_{i:02d}.png",
            rho_min=rho_min,
        )

    if linear_solver == "minres" and lin_total_calls > 0:
        med_it = int(np.median(np.asarray(lin_iter_hist, dtype=float)))
        med_rr = (
            float(np.median(np.asarray(lin_res_hist, dtype=float)))
            if lin_res_hist
            else float("nan")
        )
        rr_txt = f"{med_rr:.2e}" if np.isfinite(med_rr) else "n/a"
        print(
            f"  Linear solver summary: minres calls={lin_total_calls}, "
            f"fallbacks={lin_fallback_calls}, median_it={med_it}, "
            f"median_relres={rr_txt}"
        )
    print(f"Saved outputs: {prefix}_snapshot_*.png, {prefix}_amr_table.csv")
    return mesh, rho


# ===================================================================
# Uniform reference run  (for Eq. 10 comparison)
# ===================================================================

def run_topopt_uniform(
    problem_name: str = _DEFAULT_PROBLEM_NAME,
    max_steps: int = 1000,
    volfrac: float = 0.50,
    penal_init: float = 1.0,
    penal_final: float = 3.0,
    penal_step: float = 0.5,
    rmin: float = 0.04,
    rmin_min_elems: float = 1.5,
    density_tol: float = 0.01,
    comp_tol: float = 1e-2,
    move_limit: float = 0.08,
    fine_nex: int = 256,
    fine_ney: int = 128,
    max_dofs: int = 500_000,
    linear_solver: str = "minres",
    linear_rtol: float = 1e-8,
    linear_maxiter: int = 4000,
    linear_warm_start: bool = True,
):
    """
    Run SIMP topology optimisation on a fixed uniform mesh at the finest
    resolution.  Used as the reference design for the D metric (Eq. 10).

    Parameters
    ----------
    comp_tol : float
        Relative compliance-change tolerance used for convergence checks.
    max_dofs : int
        Safety guard — abort before solve if the uniform mesh exceeds
        this DOF count (linear solve can exhaust memory/time).

    Returns
    -------
    mesh, rho, compliance, snapshots :
        Final mesh, density field, compliance, and a list of three staged
        snapshots (early, mid, final) for uniform-track rendering.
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
    rmin_filter = _effective_filter_rmin(
        rmin_user=rmin,
        rmin_min_elems=rmin_min_elems,
        mesh=mesh,
        context="uniform",
    )

    rho = np.full(mesh.num_elems, volfrac, dtype=float)
    rho_min = 1e-3
    penal = penal_init

    prefix = f"results_{problem_name}_uniform"
    _cleanup_previous_outputs(prefix)
    prev_compliance: float | None = None
    prev_u_raw: np.ndarray | None = None
    prev_mesh_nodes = None
    prev_mesh_elems = None
    lin_total_calls = 0
    lin_fallback_calls = 0
    lin_iter_hist: list[int] = []
    lin_res_hist: list[float] = []

    print(
        f"\n--- TO on Uniform Fine Mesh ({problem_name}) --- "
        f"{fine_nex}x{fine_ney} = {mesh.num_elems} elems, "
        f"{n_dof} DOFs, "
        f"volfrac={volfrac}, penal={penal_init}->{penal_final}, rmin={rmin_filter}"
    )

    early_state: dict | None = None
    mid_state: dict | None = None
    n_fixed = len(np.unique(problem.get_fixed_dofs(mesh)))
    num_unknowns_uniform = mesh.num_nodes * 2 - n_fixed
    final_step = 0
    final_compliance = compliance = 0.0

    for step in range(max_steps):
        n_dof = mesh.num_nodes * 2
        if step % 20 == 0:
            print(f"Step {step}: elems={mesh.num_elems}, dofs={n_dof}, penal={penal:.1f}")

        # --- FE analysis ---
        fixed_dofs = problem.get_fixed_dofs(mesh)
        load_fn = lambda nd, nodes: problem.get_loads(nd, nodes)
        elem_scale = rho_min + (1.0 - rho_min) * np.maximum(rho, rho_min) ** penal

        K, F, C_proj, K0_elems = assemble_global_system(
            mesh.nodes, mesh.elems, D, problem.t, load_fn, fixed_dofs,
            elem_stiffness_scale=elem_scale,
        )
        same_mesh = (
            linear_warm_start
            and prev_u_raw is not None
            and prev_mesh_nodes is mesh.nodes
            and prev_mesh_elems is mesh.elems
        )
        warm_start_u = prev_u_raw if same_mesh else None
        u_raw, lin_info = solve_linear_system(
            K,
            F,
            solver=linear_solver,
            minres_rtol=linear_rtol,
            minres_maxiter=linear_maxiter,
            warm_start_u=warm_start_u,
            return_info=True,
        )
        prev_u_raw = u_raw
        prev_mesh_nodes = mesh.nodes
        prev_mesh_elems = mesh.elems
        u = C_proj @ u_raw if C_proj is not None else u_raw

        if linear_solver == "minres":
            lin_total_calls += 1
            lin_fallback_calls += int(bool(lin_info.get("fallback_to_direct", False)))
            lin_iter_hist.append(int(lin_info.get("iterations", 0)))
            rr = float(lin_info.get("rel_residual", np.nan))
            if np.isfinite(rr):
                lin_res_hist.append(rr)

        # --- Compliance & sensitivities ---
        elem_areas = element_areas(mesh)
        ce = element_compliance_terms(
            mesh.nodes, mesh.elems, u, D, problem.t, K0_elems=K0_elems
        )
        compliance = float(np.sum(elem_scale * ce))

        dc = -penal * (1.0 - rho_min) * np.maximum(rho, rho_min) ** (penal - 1.0) * ce
        dc = filter_sensitivities(mesh, rho, dc, rmin=rmin_filter, elem_areas=elem_areas)

        # --- OC update ---
        rho_prev = rho.copy()
        rho = oc_update(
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
        final_compliance = compliance

        # Capture mid (at half of max_steps)
        if step == max_steps // 2 and mid_state is None:
            mid_state = {
                "stage": "mid",
                "step": step,
                "mesh": mesh.copy(),
                "rho": rho.copy(),
                "elems": mesh.num_elems,
                "compliance": compliance,
                "num_unknowns": num_unknowns_uniform,
                "resolution_nex": fine_nex,
                "resolution_ney": fine_ney,
            }

        # --- Convergence / p-continuation ---
        converged = density_change < density_tol and rel_comp_change < comp_tol
        if converged and step >= 12:
            if penal < penal_final:
                penal = min(penal + penal_step, penal_final)
                print(f"  [P-CONTINUATION] penal -> {penal:.1f}")
                prev_compliance = None
                if early_state is None:
                    early_state = {
                        "stage": "early",
                        "step": step,
                        "mesh": mesh.copy(),
                        "rho": rho.copy(),
                        "elems": mesh.num_elems,
                        "compliance": compliance,
                        "num_unknowns": num_unknowns_uniform,
                        "resolution_nex": fine_nex,
                        "resolution_ney": fine_ney,
                    }
            else:
                print(
                    f"  [CONVERGED] step {step}: d_rho={density_change:.4f}, "
                    f"comp={compliance:.4e}"
                )
                break

    # Ensure early: first p-continuation or fallback (use step label that matches the data)
    if early_state is None and mid_state is not None:
        early_state = {
            "stage": "early",
            "step": mid_state["step"],
            "mesh": mesh.copy(),
            "rho": mid_state["rho"].copy(),
            "elems": mesh.num_elems,
            "compliance": mid_state["compliance"],
            "num_unknowns": num_unknowns_uniform,
            "resolution_nex": fine_nex,
            "resolution_ney": fine_ney,
        }
    if early_state is None:
        early_state = {
            "stage": "early",
            "step": final_step,
            "mesh": mesh.copy(),
            "rho": rho.copy(),
            "elems": mesh.num_elems,
            "compliance": final_compliance,
            "num_unknowns": num_unknowns_uniform,
            "resolution_nex": fine_nex,
            "resolution_ney": fine_ney,
        }

    if mid_state is None:
        mid_state = {
            "stage": "mid",
            "step": final_step // 2,
            "mesh": mesh.copy(),
            "rho": rho.copy(),
            "elems": mesh.num_elems,
            "compliance": final_compliance,
            "num_unknowns": num_unknowns_uniform,
            "resolution_nex": fine_nex,
            "resolution_ney": fine_ney,
        }

    final_state = {
        "stage": "final",
        "step": final_step,
        "mesh": mesh.copy(),
        "rho": rho.copy(),
        "elems": mesh.num_elems,
        "compliance": final_compliance,
        "num_unknowns": num_unknowns_uniform,
        "resolution_nex": fine_nex,
        "resolution_ney": fine_ney,
        "_is_final": True,
    }
    early_state["_is_final"] = False
    mid_state["_is_final"] = False

    # Sort by step so early <= mid <= final; true final always last (tie-break by _is_final)
    candidates = [early_state, mid_state, final_state]
    candidates.sort(key=lambda s: (s["step"], (1 if s.get("_is_final") else 0)))

    stages = ["early", "mid", "final"]
    for i, s in enumerate(candidates):
        s["stage"] = stages[i]
        s.pop("_is_final", None)

    print(
        f"Uniform reference done: {fine_nex}x{fine_ney}, "
        f"compliance={final_compliance:.4e}"
    )
    if linear_solver == "minres" and lin_total_calls > 0:
        med_it = int(np.median(np.asarray(lin_iter_hist, dtype=float)))
        med_rr = (
            float(np.median(np.asarray(lin_res_hist, dtype=float)))
            if lin_res_hist
            else float("nan")
        )
        rr_txt = f"{med_rr:.2e}" if np.isfinite(med_rr) else "n/a"
        print(
            f"  Linear solver summary: minres calls={lin_total_calls}, "
            f"fallbacks={lin_fallback_calls}, median_it={med_it}, "
            f"median_relres={rr_txt}"
        )

    if candidates[0]["step"] == candidates[1]["step"]:
        print(
            f"  [WARNING] Uniform early and mid coincide (step={candidates[0]['step']}); "
            f"uniform_early.png and uniform_mid.png will be identical."
        )

    uniform_snapshots = candidates
    return mesh, rho, final_compliance, uniform_snapshots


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
    prefix = f"results_{problem_name}"

    # 1. Run AMR
    amr_mesh, amr_rho, actual_lmax, amr_event_states = run_topopt_h_adaptive(
        problem_name=problem_name, **amr_kwargs,
    )

    # 2. Compute uniform reference resolution from *actual* reached level
    fine_nex = init_nex * (2 ** actual_lmax)
    fine_ney = init_ney * (2 ** actual_lmax)
    print(
        f"\n  AMR reached lmax={_paper_lmax(actual_lmax)} "
        f"(internal={actual_lmax}) -> "
        f"uniform reference: {fine_nex}x{fine_ney}"
    )

    uniform_kwargs_actual = {**uniform_kwargs, "fine_nex": fine_nex, "fine_ney": fine_ney,
                             "max_dofs": max_dofs_uniform}

    # 3. Run uniform reference at the *actual* finest resolution
    fine_mesh, fine_rho, fine_compliance, uniform_snapshots = run_topopt_uniform(
        problem_name=problem_name, **uniform_kwargs_actual,
    )

    # 4. Compute D for the final AMR design (Eq. 10)
    print(
        f"\n  Refining AMR mesh to uniform (lmax={_paper_lmax(actual_lmax)}, "
        f"internal={actual_lmax}) for Eq. 10..."
    )
    amr_uniform_mesh, amr_uniform_rho = _refine_mesh_to_uniform(
        amr_mesh, amr_rho, target_lmax=actual_lmax,
    )
    print(
        f"  Refined AMR mesh: {amr_uniform_mesh.num_elems} elems  "
        f"(uniform ref: {fine_mesh.num_elems} elems)"
    )

    D_metric, amr_rho_mapped = _match_and_compare_uniform(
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
        f"AMR actual lmax: {_paper_lmax(actual_lmax)} (internal={actual_lmax})"
    )
    print("-" * 60)

    # 4b. Apples-to-apples compliance: evaluate AMR density on the same
    # uniform reference mesh used by the baseline (same FE space).
    penal_final = float(uniform_kwargs_actual.get("penal_final", 3.0))
    amr_on_uniform_comp, _ = _evaluate_compliance_once(
        problem_name,
        fine_mesh,
        amr_rho_mapped,
        penal=penal_final,
        linear_solver=str(uniform_kwargs_actual.get("linear_solver", "minres")),
        linear_rtol=float(uniform_kwargs_actual.get("linear_rtol", 1e-8)),
        linear_maxiter=int(uniform_kwargs_actual.get("linear_maxiter", 4000)),
    )
    ratio_txt = (
        f"{(amr_on_uniform_comp / fine_compliance):.3f}"
        if np.isfinite(fine_compliance) and fine_compliance != 0.0
        else "n/a"
    )
    print(f"\n  Compliance on uniform mesh (p={penal_final:.1f}):")
    print(f"    uniform-opt: {fine_compliance:.4e}")
    print(f"    AMR-mapped:  {amr_on_uniform_comp:.4e}")
    print(f"    ratio (AMR/uniform): {ratio_txt}")

    # 5. Compute per-event D and write single AMR events CSV (with D_pct_eq10)
    d_pct_by_step: dict[int, float] = {}
    if amr_event_states:
        print(f"\n  Computing Eq. 10 for {len(amr_event_states)} adaptation events...")
        for ev in amr_event_states:
            ev_uni_mesh, ev_uni_rho = _refine_mesh_to_uniform(
                ev["mesh"], ev["rho"], target_lmax=actual_lmax,
            )
            D_ev, _ = _match_and_compare_uniform(
                fine_mesh, fine_rho, ev_uni_mesh, ev_uni_rho,
            )
            d_pct_by_step[int(ev["step"])] = 100.0 * D_ev
            print(
                f"    step {ev['step']:4d} | "
                f"lmax={int(ev.get('lmax_paper', _paper_lmax(ev['lmax'])))} | "
                f"elems={ev['elems']:6d} | D={100 * D_ev:.2f}%"
            )
        _write_amr_events(f"{prefix}_amr_events.csv", amr_event_states, d_pct_by_step=d_pct_by_step)
    else:
        _write_amr_events(f"{prefix}_amr_events.csv", amr_event_states, d_pct_by_step=None)

    # 6. Save difference map (|rho_uniform - rho_AMR|, absolute difference)
    plot_edge_density(
        fine_mesh, np.abs(fine_rho - amr_rho_mapped),
        title=(
            f"{problem_name} | |rho_uniform - rho_AMR| | "
            f"D = {D_metric:.4f}"
        ),
        file_name=f"{prefix}_design_diff.png",
        rho_min=1e-6,
    )

    # 7. Uniform summary CSV (3 rows: early, mid, final)
    _write_uniform_summary(f"{prefix}_uniform_summary.csv", uniform_snapshots)

    # 8. Uniform early / mid / final PNGs (match 3 rows in CSV)
    _rho_min = 1e-3
    for i, ust in enumerate(uniform_snapshots):
        stage = ust.get("stage", ["early", "mid", "final"][i])
        plot_edge_density(
            ust["mesh"], ust["rho"],
            title=f"{problem_name} uniform {stage} | step {ust['step']}",
            file_name=f"{prefix}_uniform_{stage}.png",
            rho_min=_rho_min,
        )

    print(
        f"\n  All comparison outputs saved: {prefix}_initial_mesh.png, "
        f"{prefix}_problem_schematic.png, {prefix}_amr_early/mid/final.png, "
        f"{prefix}_uniform_early/mid/final.png, {prefix}_dynamic_amr_curve.png, "
        f"{prefix}_amr_events.csv, {prefix}_uniform_summary.csv, "
        f"{prefix}_design_diff.png"
    )
    return D_metric


# ===================================================================
# CLI
# ===================================================================

def _parse_args():
    parser = argparse.ArgumentParser(
        description="TO + h-adaptivity benchmark (Wang et al. 2010)"
    )
    problem_choices = available_problem_names()
    default_problem = problem_choices[0]
    parser.add_argument(
        "--problem", type=str, default=default_problem,
        choices=[*problem_choices, "all"],
        help="Which benchmark to run",
    )
    parser.add_argument(
        "--mode", type=str, default="compare",
        choices=["static", "uniform", "compare"],
        help=(
            "Benchmark mode: 'compare' (dynamic AMR + uniform + D metric), "
            "'uniform' (fine reference only), "
            "'static' (sequential static-refinement baseline)."
        ),
    )
    parser.add_argument("--max-steps", type=int, default=1000)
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
    parser.add_argument("--max-dofs", type=int, default=500000)
    parser.add_argument(
        "--rho-s", type=float, default=0.50,
        help="Single density threshold separating solid from void",
    )
    parser.add_argument(
        "--amr-band-scale", type=float, default=1.0,
        help=(
            "Scale for AMR refinement band around solid regions; applied to "
            "the effective filter radius rmin_eff (r_AMR = amr_band_scale * rmin_eff)."
        ),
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
    parser.add_argument(
        "--amr-hard-max-multiplier", type=float, default=3.0,
        help="Starvation escape multiplier for max-interval (CASE iii).",
    )
    parser.add_argument(
        "--post-adapt-cooldown-steps", type=int, default=5,
        help="Cooldown after each remesh before AMR can trigger again.",
    )
    parser.add_argument(
        "--continuation-mesh-gap-steps", type=int, default=5,
        help="Require this many steps since last remesh before p-continuation update.",
    )
    parser.add_argument(
        "--rmin-min-elems", type=float, default=1.5,
        help=(
            "Minimum filter radius in coarse-element widths; effective "
            "rmin=max(rmin, rmin_min_elems*h_min)."
        ),
    )
    parser.add_argument(
        "--coarsen-hysteresis", type=float, default=1.25,
        help=(
            "Hysteresis factor for coarsening: coarsen only when "
            "dist_to_solid > factor * r_AMR.  Prevents refine/coarsen oscillation."
        ),
    )
    parser.add_argument(
        "--velocity-tol", type=float, default=0.003,
        help=(
            "Area-weighted mean density-change tolerance for final convergence. "
            "Used together with d-rho-final-tol at the last penalty level."
        ),
    )
    parser.add_argument(
        "--d-rho-final-tol", type=float, default=0.02,
        help=(
            "Max element-wise density change for final convergence at penal_final. "
            "Ensures design is crisp 0/1 before stopping."
        ),
    )
    parser.add_argument("--move-limit", type=float, default=0.08)
    parser.add_argument(
        "--linear-solver", type=str, default="minres",
        choices=["direct", "minres"],
        help="Linear solver backend for FE solves.",
    )
    parser.add_argument(
        "--linear-rtol", type=float, default=1e-8,
        help="Relative residual tolerance for iterative linear solves.",
    )
    parser.add_argument(
        "--linear-maxiter", type=int, default=4000,
        help="Maximum iterations for iterative linear solves.",
    )
    parser.add_argument(
        "--no-linear-warm-start", action="store_true",
        help="Disable warm-start for iterative linear solves.",
    )
    parser.add_argument(
        "--max-lmax",
        type=int,
        default=2,
        help=(
            "Maximum internal refinement level (0-based). "
            "Paper-style lmax is internal+1; default 2 corresponds to paper lmax=3."
        ),
    )
    parser.add_argument(
        "--num-key-figs", type=int, default=0,
        help="Cap for snapshot count. 0 = save all lmax-milestone snapshots.",
    )
    parser.add_argument("--save-debug-plots", action="store_true")
    parser.add_argument("--init-nex", type=int, default=64)
    parser.add_argument("--init-ney", type=int, default=32)
    return parser.parse_args()


def main():
    args = _parse_args()
    problems = available_problem_names() if args.problem == "all" else [args.problem]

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
        rmin_min_elems=args.rmin_min_elems,
        density_tol=args.density_tol,
        velocity_tol=args.velocity_tol,
        d_rho_final_tol=args.d_rho_final_tol,
        max_dofs=args.max_dofs,
        rho_s=args.rho_s,
        amr_band_scale=args.amr_band_scale,
        coarsen_hysteresis=args.coarsen_hysteresis,
        adapt_start_step=args.adapt_start_step,
        adapt_min_interval=args.adapt_min_interval,
        adapt_max_interval=args.adapt_max_interval,
        adapt_comp_tol=args.adapt_comp_tol,
        hard_max_multiplier=args.amr_hard_max_multiplier,
        post_adapt_cooldown_steps=args.post_adapt_cooldown_steps,
        continuation_mesh_gap_steps=args.continuation_mesh_gap_steps,
        move_limit=args.move_limit,
        linear_solver=args.linear_solver,
        linear_rtol=args.linear_rtol,
        linear_maxiter=args.linear_maxiter,
        linear_warm_start=not args.no_linear_warm_start,
        max_lmax=args.max_lmax,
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
        rmin_min_elems=args.rmin_min_elems,
        density_tol=args.density_tol,
        comp_tol=args.adapt_comp_tol,
        move_limit=args.move_limit,
        linear_solver=args.linear_solver,
        linear_rtol=args.linear_rtol,
        linear_maxiter=args.linear_maxiter,
        linear_warm_start=not args.no_linear_warm_start,
        fine_nex=fine_nex,
        fine_ney=fine_ney,
    )

    for pname in problems:
        if args.mode == "static":
            run_topopt_static_amr(
                problem_name=pname,
                converge_steps=args.max_steps,
                volfrac=args.volfrac,
                penal=args.penal_final,
                rmin=args.rmin,
                rmin_min_elems=args.rmin_min_elems,
                density_tol=args.density_tol,
                max_dofs=args.max_dofs,
                rho_s=args.rho_s,
                amr_band_scale=args.amr_band_scale,
                move_limit=args.move_limit,
                max_lmax=args.max_lmax,
                num_key_figs=args.num_key_figs,
                init_nex=args.init_nex,
                init_ney=args.init_ney,
                comp_tol=args.adapt_comp_tol,
                linear_solver=args.linear_solver,
                linear_rtol=args.linear_rtol,
                linear_maxiter=args.linear_maxiter,
                linear_warm_start=not args.no_linear_warm_start,
            )
        elif args.mode == "uniform":
            run_topopt_uniform(
                problem_name=pname,
                max_dofs=args.max_dofs,
                **uniform_kwargs,
            )
        elif args.mode == "compare":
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
