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

import numpy as np
from scipy.spatial import cKDTree

from hbench.common import get_constitutive_matrix
from hbench.core import (
    assemble_global_system,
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


def _write_amr_events(
    file_name: str,
    event_states: list[dict],
    d_pct_by_step: dict[int, float] | None = None,
):
    """Write single AMR events CSV: opt_step, lmax, num_elem, num_unknowns,
    compliance_amr, D_pct_eq10.  d_pct_by_step maps step -> D (%%); if None,
    D_pct_eq10 is written as empty."""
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
            row = {
                "opt_step": step,
                "lmax": int(ev["lmax"]),
                "num_elem": int(ev["elems"]),
                "num_unknowns": int(dofs),
                "compliance_amr": f"{float(ev.get('compliance', 0)):.6e}",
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
        f"{prefix}_amr_table.csv",
        f"{prefix}_amr_events.csv",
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
        levels = element_refinement_levels(cur_mesh)
        to_refine = np.flatnonzero(levels < target_lmax).tolist()
        if not to_refine:
            break
        new_mesh, src = refine_marked_elements(
            cur_mesh, to_refine, return_elem_sources=True,
        )
        # Inherit: source_weights=None → mean of sources → parent value
        cur_rho = map_field_by_sources(cur_rho, src)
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
    amr_event_states: list[dict] = []  # adaptation events only (for Table 2 / fig6_pool)

    prefix = f"results_{problem_name}"
    _cleanup_previous_outputs(prefix)
    last_adapt_step = 0
    prev_compliance: float | None = None

    _effective_fine_resolution(init_nex, init_ney, max_lmax)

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

        n_free = count_free_unknowns(n_dof, fixed_dofs, C_proj)

        # --- Compliance & sensitivities ---
        elem_areas = element_areas(mesh)
        ce = element_compliance_terms(mesh.nodes, mesh.elems, u, D, problem.t)
        compliance = float(np.sum(elem_scale * ce))

        dc = -penal * (1.0 - rho_min) * np.maximum(rho, rho_min) ** (penal - 1.0) * ce
        dc = filter_sensitivities(mesh, rho, dc, rmin=rmin, elem_areas=elem_areas)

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
        density_change = float(np.max(rho_delta))
        rel_l1_diff_pct = (
            100.0
            * float(np.sum(rho_delta * elem_areas))
            / max(float(np.sum(np.abs(rho_prev) * elem_areas)), 1e-14)
        )
        rho = rho_new

        vol_now = float(np.sum(rho * elem_areas) / max(np.sum(elem_areas), 1e-14))
        lmax_now = max_refinement_level(mesh)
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
        do_adapt = should_adapt(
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
        marked_refine, marked_coarsen = select_paper_marks(
            mesh,
            rho,
            rmin=rmin,
            rho_s=rho_s,
            amr_band_scale=amr_band_scale,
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
                mesh = mesh_r
                changed = True
                check_1_irregular(mesh)
                print(f"  Refined  -> elems={mesh.num_elems}, dofs={mesh.num_nodes * 2}")

        if changed:
            # Event row = single consistent post-adaptation state: compute
            # compliance and DOFs on the adapted mesh/rho for this row.
            # (Adds one extra FE solve per changed event; correct but costs runtime.)
            _fixed = problem.get_fixed_dofs(mesh)
            _load_fn = lambda nd, nodes: problem.get_loads(nd, nodes)
            _scale = rho_min + (1.0 - rho_min) * rho ** penal
            _K, _F, _C = assemble_global_system(
                mesh.nodes, mesh.elems, D, problem.t,
                _load_fn, _fixed,
                elem_stiffness_scale=_scale,
            )
            _u_raw = solve_linear_system(_K, _F)
            _u = _C @ _u_raw if _C is not None else _u_raw
            _n_free = count_free_unknowns(mesh.num_nodes * 2, _fixed, _C)
            _ce = element_compliance_terms(mesh.nodes, mesh.elems, _u, D, problem.t)
            _compliance_post = float(np.sum(_scale * _ce))
            _pending_event = {
                "step": step,
                "lmax": max_refinement_level(mesh),
                "mesh": mesh.copy(),
                "rho": rho.copy(),
                "elems": mesh.num_elems,
                "dofs": _n_free,
                "compliance": _compliance_post,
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
    actual_lmax = max_refinement_level(mesh)

    _write_amr_events(f"{prefix}_amr_events.csv", amr_event_states, d_pct_by_step=None)
    compliance_hist = [r["compliance"] for r in amr_rows]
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
                    f"lmax={st['lmax']} | {st['elems']} elems"
                ),
                file_name=f"{prefix}_{name}.png",
                rho_min=rho_min,
            )

    print(
        f"Saved: {prefix}_initial_mesh.png, {prefix}_problem_schematic.png, "
        f"{prefix}_amr_early/mid/final.png, {prefix}_dynamic_amr_curve.png, "
        f"{prefix}_amr_events.csv"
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

            n_free = count_free_unknowns(n_dof, fixed_dofs, C_proj)

            elem_areas = element_areas(mesh)
            ce = element_compliance_terms(mesh.nodes, mesh.elems, u, D, problem.t)
            compliance = float(np.sum(elem_scale * ce))

            dc = -penal * (1.0 - rho_min) * np.maximum(rho, rho_min) ** (penal - 1.0) * ce
            dc = filter_sensitivities(mesh, rho, dc, rmin=rmin, elem_areas=elem_areas)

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

            r_amr = amr_band_scale * rmin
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
                    mesh = mesh_r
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
        elem_scale = rho_min + (1.0 - rho_min) * rho ** penal

        K, F, C_proj = assemble_global_system(
            mesh.nodes, mesh.elems, D, problem.t, load_fn, fixed_dofs,
            elem_stiffness_scale=elem_scale,
        )
        u_raw = solve_linear_system(K, F)
        u = C_proj @ u_raw if C_proj is not None else u_raw

        # --- Compliance & sensitivities ---
        elem_areas = element_areas(mesh)
        ce = element_compliance_terms(mesh.nodes, mesh.elems, u, D, problem.t)
        compliance = float(np.sum(elem_scale * ce))

        dc = -penal * (1.0 - rho_min) * np.maximum(rho, rho_min) ** (penal - 1.0) * ce
        dc = filter_sensitivities(mesh, rho, dc, rmin=rmin, elem_areas=elem_areas)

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
        converged = density_change < density_tol and rel_comp_change < 1e-2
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
    fine_mesh, fine_rho, _, uniform_snapshots = run_topopt_uniform(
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

    # 5. Compute per-event D and write single AMR events CSV (with D_pct_eq10)
    prefix = f"results_{problem_name}"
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
                f"    step {ev['step']:4d} | lmax={ev['lmax']} | "
                f"elems={ev['elems']:6d} | D={100 * D_ev:.2f}%"
            )
        _write_amr_events(f"{prefix}_amr_events.csv", amr_event_states, d_pct_by_step=d_pct_by_step)
    else:
        _write_amr_events(f"{prefix}_amr_events.csv", amr_event_states, d_pct_by_step=None)

    # 6. Save difference map (|rho_uniform - rho_AMR|, absolute difference)
    plot_edge_density(
        fine_mesh, np.abs(fine_rho - rho_diff_field),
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
