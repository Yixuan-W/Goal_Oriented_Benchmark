"""ATOPT benchmark runner."""

from __future__ import annotations

import csv
import datetime as dt
import os
import shutil
import time
from dataclasses import dataclass

import numpy as np

from .estimators import estimate_errors
from .fem import StateSolution, solve_state
from .filtering import filter_sensitivities
from .marking import mark_coarsening, mark_refinement
from .mesh import (
    TriMesh,
    _identity_sources,
    coarsen_marked_triangles,
    generate_problem_mesh,
    map_field_by_sources,
    refine_marked_triangles,
    triangle_areas,
)
from .optimizer import MMAState, mma_update
from .plotting import (
    plot_adaptive_sequence,
    plot_comparison,
    plot_compliance_history,
    plot_final_mesh,
    plot_problem_setup,
)
from .problems import AtoptProblem, PaperTableRow, available_problem_names, make_problem

DEFAULT_OUTPUT_ROOT = "outputs"
SUMMARY_CSV_NAME = "summary.csv"
COMBINED_TABLE_CSV_NAME = "table1_combined.csv"
TIMING_CSV_NAME = "timing.csv"
COMBINED_TIMING_CSV_NAME = "timing_combined.csv"
DEBUG_STATE_DIR_NAME = "debug_states"
# Per-problem outputs produced by the current benchmark runner.
PROBLEM_FIGURE_FILE_NAMES = (
    "problem_setup.png",
    "adaptive_sequence.png",
    "adaptive_final_mesh.png",
    "gq_only_final_mesh.png",
    "compliance_history.png",
    "adaptive_vs_fixed.png",
    "adaptive_vs_gq_only_vs_fixed.png",
)
PROBLEM_CSV_FILE_NAMES = (
    SUMMARY_CSV_NAME,
    TIMING_CSV_NAME,
    "adaptive_loop_history.csv",
    "adaptive_adaptivity_history.csv",
    "gq_only_loop_history.csv",
    "gq_only_adaptivity_history.csv",
    "adaptive_iteration_history.csv",
    "gq_only_iteration_history.csv",
    "fixed_iteration_history.csv",
)
OPTIMIZER_PROGRESS_INTERVAL = 25


@dataclass
class AtoptSettings:
    penal: float = 3.0
    penal_start: float | None = None
    penal_step: float = 0.5
    penal_incr_tol: float | None = None
    penal_incr_min_iters: int = 5
    penal_max_stage_iters: int | None = None
    rho_min: float = 1e-3
    initial_density: float = 1.0
    mma_asyinit: float = 0.5
    mma_asyincr: float = 1.2
    mma_asydecr: float = 0.7
    mma_regularization: float = 1e-5
    mma_albefa: float = 0.1
    mma_move: float = 0.25
    mma_dual_maxiter: int = 80
    optimizer_tol: float = 1e-2
    max_opt_iters: int = 300
    adaptive_tol: float = 5e-2
    max_adaptive_loops: int = 8
    hr0: float = 0.7
    hr1: float = 0.7
    hr2: float = 0.15
    hc: float = 1.0
    coarsen_density_tol: float = 0.0
    triangulation_pattern: str = "se"
    linear_solver: str = "direct"
    linear_rtol: float = 1e-8
    linear_maxiter: int = 4000


@dataclass
class OptimizationResult:
    mesh: TriMesh
    rho: np.ndarray
    state: StateSolution
    iterations: int
    converged: bool
    final_max_density_change: float
    termination_reason: str
    history: list[dict[str, float | int]]


def _resolve_penal_continuation(
    settings: "AtoptSettings",
) -> tuple[float, float, float, int, int, bool]:
    """Resolve the optional p-continuation schedule for one optimize phase."""

    penal_target = float(settings.penal)
    penal_start = penal_target if settings.penal_start is None else float(settings.penal_start)
    penal_step = float(settings.penal_step)
    penal_incr_tol = (
        3.0 * float(settings.optimizer_tol)
        if settings.penal_incr_tol is None
        else float(settings.penal_incr_tol)
    )
    penal_incr_min_iters = max(int(settings.penal_incr_min_iters), 1)

    enabled = (
        penal_step > 0.0
        and penal_start < penal_target - 1e-12
    )
    if not enabled:
        return penal_target, penal_target, penal_incr_tol, penal_incr_min_iters, 0, False

    num_increments = max(int(np.ceil((penal_target - penal_start) / penal_step)), 1)
    if settings.penal_max_stage_iters is None:
        penal_max_stage_iters = max(
            penal_incr_min_iters,
            int(settings.max_opt_iters) // (num_increments + 1),
        )
    else:
        penal_max_stage_iters = max(int(settings.penal_max_stage_iters), penal_incr_min_iters)

    return (
        penal_target,
        penal_start,
        penal_incr_tol,
        penal_incr_min_iters,
        penal_max_stage_iters,
        True,
    )


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _log_progress(message: str) -> None:
    timestamp = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    print(f"[{timestamp}] {message}", flush=True)


def _format_progress_value(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    value_f = float(value)
    if not np.isfinite(value_f):
        return "n/a"
    return f"{value_f:.4e}"


def _prepare_density_seed(
    num_elems: int,
    settings: "AtoptSettings",
    rho_init: np.ndarray | None,
) -> np.ndarray:
    if rho_init is None or len(rho_init) != int(num_elems):
        return np.full(
            int(num_elems),
            float(np.clip(settings.initial_density, settings.rho_min, 1.0)),
            dtype=float,
        )
    return np.clip(np.asarray(rho_init, dtype=float), settings.rho_min, 1.0)


def _volume_fraction(rho: np.ndarray, areas: np.ndarray) -> float:
    return float(
        np.sum(np.asarray(rho, dtype=float) * np.asarray(areas, dtype=float))
        / max(float(np.sum(areas)), 1e-14)
    )


def _default_problem_output_dir(problem_name: str) -> str:
    return os.path.join(DEFAULT_OUTPUT_ROOT, str(problem_name))


def _remove_file(path: str) -> None:
    if os.path.isfile(path):
        os.remove(path)


def _purge_problem_outputs(output_dir: str) -> None:
    """Remove per-problem outputs produced by the current benchmark runner."""
    for name in PROBLEM_CSV_FILE_NAMES:
        _remove_file(os.path.join(output_dir, name))
    for name in PROBLEM_FIGURE_FILE_NAMES:
        _remove_file(os.path.join(output_dir, name))
    debug_state_dir = os.path.join(output_dir, DEBUG_STATE_DIR_NAME)
    if os.path.isdir(debug_state_dir):
        shutil.rmtree(debug_state_dir)


def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_loop_state_snapshot(
    output_dir: str,
    variant_label: str,
    loop_id: int,
    result: OptimizationResult,
) -> None:
    debug_state_dir = _ensure_dir(os.path.join(output_dir, DEBUG_STATE_DIR_NAME))
    mesh = result.mesh
    ref_edges = (
        np.asarray(mesh.ref_edges, dtype=int)
        if mesh.ref_edges is not None
        else np.empty((0, 2), dtype=int)
    )
    np.savez_compressed(
        os.path.join(debug_state_dir, f"{variant_label}_loop_{int(loop_id):02d}.npz"),
        variant=np.asarray(str(variant_label)),
        loop=np.asarray(int(loop_id)),
        nodes=np.asarray(mesh.nodes, dtype=float),
        elems=np.asarray(mesh.elems, dtype=int),
        ref_edges=ref_edges,
        has_ref_edges=np.asarray(int(mesh.ref_edges is not None)),
        rho=np.asarray(result.rho, dtype=float),
        iterations=np.asarray(int(result.iterations)),
        optimizer_converged=np.asarray(int(bool(result.converged))),
        final_max_density_change=np.asarray(float(result.final_max_density_change)),
    )


def _iso_timestamp() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _start_timing_phase(
    timing_rows: list[dict],
    timing_path: str,
    *,
    example: str,
    phase: str,
    phase_kind: str,
    phase_target: str = "",
) -> tuple[int, float]:
    timing_rows.append(
        {
            "example": str(example),
            "phase": str(phase),
            "phase_kind": str(phase_kind),
            "phase_target": str(phase_target),
            "status": "started",
            "started_at": _iso_timestamp(),
            "ended_at": "",
            "wall_seconds": np.nan,
            "iterations": np.nan,
            "cost_index": np.nan,
            # final_elements / loop_count = what actually executed (always the full run)
            "final_elements": np.nan,
            "loop_count": np.nan,
            # reported_elements / reported_loop = the loop used for summary.csv comparison
            # (may differ from final when paper_horizon < actual for adaptive phases)
            "reported_elements": np.nan,
            "reported_loop": np.nan,
            "comparison_basis": "",
            "all_optimizer_converged": "",
            "optimizer_status": "",
        }
    )
    _write_csv(timing_path, timing_rows)
    return len(timing_rows) - 1, time.perf_counter()


def _finish_timing_phase(
    timing_rows: list[dict],
    timing_path: str,
    row_idx: int,
    start_perf: float,
    *,
    status: str = "completed",
    iterations: int | float | None = None,
    cost_index: float | None = None,
    final_elements: int | float | None = None,
    loop_count: int | float | None = None,
    reported_elements: int | float | None = None,
    reported_loop: int | float | None = None,
    comparison_basis: str = "",
    all_optimizer_converged: bool | None = None,
    optimizer_status: str = "",
) -> None:
    row = timing_rows[int(row_idx)]
    row["status"] = str(status)
    row["ended_at"] = _iso_timestamp()
    row["wall_seconds"] = float(time.perf_counter() - float(start_perf))
    row["iterations"] = np.nan if iterations is None else int(iterations)
    row["cost_index"] = np.nan if cost_index is None else float(cost_index)
    row["final_elements"] = np.nan if final_elements is None else int(final_elements)
    row["loop_count"] = np.nan if loop_count is None else int(loop_count)
    row["reported_elements"] = np.nan if reported_elements is None else int(reported_elements)
    row["reported_loop"] = np.nan if reported_loop is None else int(reported_loop)
    row["comparison_basis"] = str(comparison_basis)
    row["all_optimizer_converged"] = "" if all_optimizer_converged is None else bool(all_optimizer_converged)
    row["optimizer_status"] = str(optimizer_status)
    _write_csv(timing_path, timing_rows)


def _format_elements_display(initial_elements: int, final_elements: int) -> str:
    if int(initial_elements) == int(final_elements):
        return str(int(final_elements))
    return f"{int(initial_elements)} -> {int(final_elements)}"


def _ratio_to_paper(actual: float, paper: float | None) -> float:
    if paper is None or not np.isfinite(float(paper)) or abs(float(paper)) <= 1e-14:
        return np.nan
    return float(actual) / float(paper)


def _delta_to_paper(actual: float, paper: float | None) -> float:
    if paper is None or not np.isfinite(float(paper)):
        return np.nan
    return float(actual) - float(paper)


def _marked_mass(mask: np.ndarray, indicators: np.ndarray) -> float:
    vals = np.maximum(np.asarray(indicators, dtype=float), 0.0)
    marked = np.asarray(mask, dtype=bool)
    if vals.shape != marked.shape:
        raise ValueError("mask and indicators must have the same shape.")
    return float(np.sum(vals[marked]))


def _marked_fraction(mask: np.ndarray, indicators: np.ndarray) -> float:
    vals = np.maximum(np.asarray(indicators, dtype=float), 0.0)
    total = float(np.sum(vals))
    if total <= 1e-14:
        return np.nan
    return _marked_mass(mask, vals) / total


def _paper_fixed_row(problem: AtoptProblem, final_elements: int) -> PaperTableRow | None:
    for row in problem.paper_table_rows:
        if row.grid.lower() == "fixed" and int(row.final_elements) == int(final_elements):
            return row
    return None


def _adaptive_report_index(problem: AtoptProblem, adaptive_summary: list[dict]) -> tuple[int, str]:
    if not adaptive_summary:
        raise ValueError("Adaptive summary is empty.")
    final_idx = len(adaptive_summary) - 1
    paper_idx = len(problem.paper_adaptive_mesh_sequence) - 1
    if final_idx > paper_idx >= 0:
        return paper_idx, "paper_horizon"
    return final_idx, "final"


def _build_summary_rows(
    problem: AtoptProblem,
    adaptive_loops: list[OptimizationResult],
    adaptive_summary: list[dict],
    fixed_summary: list[dict],
) -> list[dict]:
    paper_adaptive_row = next((row for row in problem.paper_table_rows if row.grid.lower() == "adaptive"), None)
    report_idx, comparison_basis = _adaptive_report_index(problem, adaptive_summary)
    report_loop = adaptive_loops[report_idx]
    report_row = adaptive_summary[report_idx]
    rows = [
        {
            "example": problem.name,
            "grid": "Adaptive",
            "comparison_basis": comparison_basis,
            "reported_loop": int(report_idx + 1),
            "actual_loops_completed": int(len(adaptive_summary)),
            "paper_elements_display": (
                paper_adaptive_row.elements_display if paper_adaptive_row is not None else ""
            ),
            "elements_display": _format_elements_display(adaptive_loops[0].mesh.num_elems, report_loop.mesh.num_elems),
            "initial_elements": int(adaptive_loops[0].mesh.num_elems),
            "final_elements": int(report_loop.mesh.num_elems),
            "paper_initial_elements": (
                int(paper_adaptive_row.initial_elements) if paper_adaptive_row is not None else np.nan
            ),
            "paper_final_elements": (
                int(paper_adaptive_row.final_elements) if paper_adaptive_row is not None else np.nan
            ),
            "iterations": int(sum(int(row["iterations"]) for row in adaptive_summary[: report_idx + 1])),
            "optimizer_converged": bool(report_row["optimizer_converged"]),
            "optimizer_status": str(report_row["optimizer_status"]),
            "final_max_density_change": float(report_row["final_max_density_change"]),
            "gC": float(report_row["gC"]),
            "paper_gC": float(paper_adaptive_row.gC) if paper_adaptive_row is not None else np.nan,
            "gC_ratio_to_paper": _ratio_to_paper(
                float(report_row["gC"]),
                None if paper_adaptive_row is None else paper_adaptive_row.gC,
            ),
            "gq": float(report_row["gq"]),
            "paper_gq": float(paper_adaptive_row.gq) if paper_adaptive_row is not None else np.nan,
            "gq_ratio_to_paper": _ratio_to_paper(
                float(report_row["gq"]),
                None if paper_adaptive_row is None else paper_adaptive_row.gq,
            ),
            "cost_index": float(report_row["cost_index_total"]),
            "paper_cost_index": float(paper_adaptive_row.cost_index) if paper_adaptive_row is not None else np.nan,
            "cost_index_ratio_to_paper": _ratio_to_paper(
                float(report_row["cost_index_total"]),
                None if paper_adaptive_row is None else paper_adaptive_row.cost_index,
            ),
            "final_elements_delta_to_paper": _delta_to_paper(
                int(report_loop.mesh.num_elems),
                None if paper_adaptive_row is None else paper_adaptive_row.final_elements,
            ),
            "compliance": float(report_row["compliance"]),
        }
    ]
    for row in fixed_summary:
        rows.append(_build_fixed_summary_row(problem, row))
    return rows


def _build_fixed_summary_row(problem: AtoptProblem, row: dict) -> dict:
    paper_row = _paper_fixed_row(problem, int(row["paper_target_elements"]))
    return {
        "example": problem.name,
        "grid": "Fixed",
        "comparison_basis": "final",
        "reported_loop": 1,
        "actual_loops_completed": 1,
        "paper_elements_display": (
            paper_row.elements_display if paper_row is not None else str(row["paper_target_elements"])
        ),
        "elements_display": str(row["elements"]),
        "initial_elements": int(row["elements"]),
        "final_elements": int(row["elements"]),
        "paper_initial_elements": int(row["paper_target_elements"]),
        "paper_final_elements": int(row["paper_target_elements"]),
        "iterations": int(row["iterations"]),
        "optimizer_converged": bool(row["optimizer_converged"]),
        "optimizer_status": str(row["optimizer_status"]),
        "final_max_density_change": float(row["final_max_density_change"]),
        "gC": float(row["gC"]),
        "paper_gC": float(paper_row.gC) if paper_row is not None else np.nan,
        "gC_ratio_to_paper": _ratio_to_paper(float(row["gC"]), None if paper_row is None else paper_row.gC),
        "gq": float(row["gq"]),
        "paper_gq": float(paper_row.gq) if paper_row is not None else np.nan,
        "gq_ratio_to_paper": _ratio_to_paper(float(row["gq"]), None if paper_row is None else paper_row.gq),
        "cost_index": float(row["cost_index_total"]),
        "paper_cost_index": float(paper_row.cost_index) if paper_row is not None else np.nan,
        "cost_index_ratio_to_paper": _ratio_to_paper(
            float(row["cost_index_total"]),
            None if paper_row is None else paper_row.cost_index,
        ),
        "final_elements_delta_to_paper": _delta_to_paper(
            int(row["elements"]),
            int(row["paper_target_elements"]),
        ),
        "compliance": float(row["compliance"]),
    }
def _optimize_density(
    mesh: TriMesh,
    problem: AtoptProblem,
    settings: AtoptSettings,
    rho_init: np.ndarray | None,
    loop_idx: int,
    progress_label: str | None = None,
) -> OptimizationResult:
    areas = triangle_areas(mesh)
    rho = _prepare_density_seed(mesh.num_elems, settings, rho_init)

    history: list[dict[str, float | int]] = []
    final_iters = 0
    final_max_change = np.nan
    converged = False
    mma_state: MMAState | None = None
    (
        penal_target,
        penal,
        penal_incr_tol,
        penal_incr_min_iters,
        penal_max_stage_iters,
        penal_continuation_enabled,
    ) = _resolve_penal_continuation(settings)
    penal_stage_iters = 0

    for it in range(1, int(settings.max_opt_iters) + 1):
        state = solve_state(
            mesh,
            rho,
            problem,
            penal=penal,
            rho_min=settings.rho_min,
            linear_solver=settings.linear_solver,
            linear_rtol=settings.linear_rtol,
            linear_maxiter=settings.linear_maxiter,
        )
        dc_filtered = filter_sensitivities(
            mesh,
            rho,
            state.sensitivities,
            float(problem.filter_radius),
            areas,
            rho_min=settings.rho_min,
        )
        rho_new, mma_state, mma_diag = mma_update(
            rho,
            dc_filtered,
            areas,
            float(problem.volume_fraction),
            state=mma_state,
            rho_min=settings.rho_min,
            asyinit=settings.mma_asyinit,
            asyincr=settings.mma_asyincr,
            asydecr=settings.mma_asydecr,
            regularization=settings.mma_regularization,
            albefa=settings.mma_albefa,
            move=settings.mma_move,
            max_dual_iters=settings.mma_dual_maxiter,
        )
        max_change = float(np.max(np.abs(rho_new - rho))) if rho_new.size else 0.0
        history.append(
            {
                "loop": int(loop_idx),
                "iteration": int(it),
                "elements": int(mesh.num_elems),
                "compliance": float(state.compliance),
                "volume_fraction": _volume_fraction(rho, areas),
                "max_density_change": max_change,
                "mma_move": float(settings.mma_move),
                "penal": float(penal),
                "frac_at_alpha": float(mma_diag.frac_at_alpha),
                "frac_at_beta": float(mma_diag.frac_at_beta),
                "frac_near_move_limit": float(mma_diag.frac_near_move_limit),
                "median_asymptote_width": float(mma_diag.median_asymptote_width),
                "p90_asymptote_width": float(mma_diag.p90_asymptote_width),
            }
        )
        rho = rho_new
        final_iters = it
        final_max_change = max_change

        if (
            progress_label is not None
            and (
                it == 1
                or it % int(OPTIMIZER_PROGRESS_INTERVAL) == 0
                or max_change < float(settings.optimizer_tol)
                or it == int(settings.max_opt_iters)
            )
        ):
            _log_progress(
                f"{progress_label}: optimizer iter {it}/{int(settings.max_opt_iters)} "
                f"compliance={state.compliance:.6e}, max_change={max_change:.3e}, p={penal:.2f}"
            )

        penal_stage_iters += 1
        if penal_continuation_enabled and penal < penal_target - 1e-12:
            reached_stage_tol = (
                penal_stage_iters >= penal_incr_min_iters
                and max_change < penal_incr_tol
            )
            reached_stage_cap = penal_stage_iters >= penal_max_stage_iters
            if reached_stage_tol or reached_stage_cap:
                prev_penal = penal
                penal = min(penal_target, penal + float(settings.penal_step))
                penal_stage_iters = 0
                mma_state = None
                if progress_label is not None:
                    reason = "stage_tol" if reached_stage_tol else "stage_cap"
                    _log_progress(
                        f"{progress_label}: increasing p from {prev_penal:.2f} to {penal:.2f} "
                        f"after iter {it} ({reason}, max_change={max_change:.3e})"
                    )
                continue

        if max_change < float(settings.optimizer_tol):
            converged = True
            break

    final_state = solve_state(
        mesh,
        rho,
        problem,
        penal=penal,
        rho_min=settings.rho_min,
        linear_solver=settings.linear_solver,
        linear_rtol=settings.linear_rtol,
        linear_maxiter=settings.linear_maxiter,
    )
    if history:
        history[-1]["compliance"] = float(final_state.compliance)
        history[-1]["volume_fraction"] = _volume_fraction(rho, areas)
    termination_reason = "converged" if converged else "max_opt_iters"
    return OptimizationResult(
        mesh=mesh,
        rho=rho,
        state=final_state,
        iterations=final_iters,
        converged=converged,
        final_max_density_change=float(final_max_change) if np.isfinite(final_max_change) else np.nan,
        termination_reason=termination_reason,
        history=history,
    )


def _design_difference_components(
    mesh: TriMesh,
    rho: np.ndarray,
    projected_prev: np.ndarray,
) -> tuple[float, float, float]:
    areas = triangle_areas(mesh)
    num = float(np.sum(areas * np.abs(np.asarray(rho, dtype=float) - np.asarray(projected_prev, dtype=float))))
    den = max(float(np.sum(areas)), 1e-14)
    return num, den, num / den


def _design_difference(mesh: TriMesh, rho: np.ndarray, projected_prev: np.ndarray) -> float:
    return _design_difference_components(mesh, rho, projected_prev)[2]


def _compose_refine_sources(
    stage1: list[list[int]],
    stage2: list[list[int]] | None,
) -> list[list[int]]:
    """Return refine_sources from the final refined mesh back to the input mesh.

    ``stage1`` maps each stage-1 refined triangle to its input-mesh parent(s).
    ``stage2`` (optional) maps each stage-2 refined triangle to its stage-1
    parent(s). Composition follows each final triangle through stage 2 into
    stage 1 and concatenates the resulting input-mesh parents. With
    newest-vertex bisection, every source list holds a single parent, so the
    composition is deterministic.
    """

    if stage2 is None:
        return [list(int(v) for v in src) for src in stage1]
    composed: list[list[int]] = []
    for src in stage2:
        merged: list[int] = []
        for s1_idx in src:
            merged.extend(int(v) for v in stage1[int(s1_idx)])
        composed.append(merged)
    return composed


def _coarse_to_refined_lift(
    rho_on_coarse: np.ndarray,
    coarsen_sources: list[list[int]],
    refined_num_elems: int,
) -> np.ndarray:
    """Duplicate a coarsened-mesh density back onto the refined intermediate mesh.

    ``coarsen_sources[i]`` lists the refined-mesh triangle indices that merged
    into coarse triangle ``i``. Lifting is piecewise-constant duplication.
    """

    rho_c = np.asarray(rho_on_coarse, dtype=float)
    out = np.empty(int(refined_num_elems), dtype=float)
    written = np.zeros(int(refined_num_elems), dtype=bool)
    for coarse_idx, src in enumerate(coarsen_sources):
        val = float(rho_c[int(coarse_idx)])
        for refined_idx in src:
            r = int(refined_idx)
            out[r] = val
            written[r] = True
    if not bool(np.all(written)):
        raise ValueError(
            "coarsen_sources did not cover every refined-mesh triangle; "
            "cannot lift rho back onto the refined mesh."
        )
    return out


def _refined_to_prev_pull(
    rho_on_refined: np.ndarray,
    refined_areas: np.ndarray,
    refine_sources: list[list[int]],
    prev_num_elems: int,
) -> np.ndarray:
    """Area-weighted average of a refined-mesh density back onto mesh^(k-1).

    ``refine_sources[r]`` lists the mesh^(k-1) triangles that produced refined
    triangle ``r``. Under newest-vertex bisection this list has exactly one
    entry; a length != 1 fallback distributes the contribution evenly.
    """

    rho_r = np.asarray(rho_on_refined, dtype=float)
    areas = np.asarray(refined_areas, dtype=float)
    num = np.zeros(int(prev_num_elems), dtype=float)
    den = np.zeros(int(prev_num_elems), dtype=float)
    for refined_idx, src in enumerate(refine_sources):
        if len(src) == 1:
            parent = int(src[0])
            num[parent] += areas[int(refined_idx)] * rho_r[int(refined_idx)]
            den[parent] += areas[int(refined_idx)]
        else:
            share = 1.0 / float(len(src))
            for parent in src:
                p = int(parent)
                num[p] += areas[int(refined_idx)] * share * rho_r[int(refined_idx)]
                den[p] += areas[int(refined_idx)] * share
    return num / np.maximum(den, 1e-14)


def _dk_on_refined(
    prev_adapt_intermediate: dict | None,
    rho_k_on_current_mesh: np.ndarray,
) -> float:
    """Compute Dk on the refined-only intermediate mesh saved from loop k-1."""

    if prev_adapt_intermediate is None:
        return float("nan")
    refined_mesh: TriMesh = prev_adapt_intermediate["refined_mesh"]
    refined_rho = np.asarray(prev_adapt_intermediate["refined_rho"], dtype=float)
    coarsen_sources: list[list[int]] = prev_adapt_intermediate["coarsen_sources"]
    rho_on_refined = _coarse_to_refined_lift(
        rho_k_on_current_mesh,
        coarsen_sources,
        refined_rho.size,
    )
    areas = triangle_areas(refined_mesh)
    num = float(np.sum(areas * np.abs(rho_on_refined - refined_rho)))
    den = max(float(np.sum(areas)), 1e-14)
    return num / den


def _dk_on_prev_mesh(
    prev_mesh: TriMesh | None,
    prev_rho: np.ndarray | None,
    prev_adapt_intermediate: dict | None,
    rho_k_on_current_mesh: np.ndarray,
) -> float:
    """Compute Dk on mesh^(k-1) with rho^k pulled back through refine+coarsen."""

    if prev_mesh is None or prev_rho is None or prev_adapt_intermediate is None:
        return float("nan")
    refined_mesh: TriMesh = prev_adapt_intermediate["refined_mesh"]
    refine_sources: list[list[int]] = prev_adapt_intermediate["refine_sources"]
    coarsen_sources: list[list[int]] = prev_adapt_intermediate["coarsen_sources"]
    rho_on_refined = _coarse_to_refined_lift(
        rho_k_on_current_mesh,
        coarsen_sources,
        refined_mesh.num_elems,
    )
    refined_areas = triangle_areas(refined_mesh)
    rho_on_prev = _refined_to_prev_pull(
        rho_on_refined,
        refined_areas,
        refine_sources,
        prev_mesh.num_elems,
    )
    prev_areas = triangle_areas(prev_mesh)
    num = float(
        np.sum(prev_areas * np.abs(rho_on_prev - np.asarray(prev_rho, dtype=float)))
    )
    den = max(float(np.sum(prev_areas)), 1e-14)
    return num / den


def _same_mesh(lhs: TriMesh, rhs: TriMesh) -> bool:
    return (
        lhs.num_nodes == rhs.num_nodes
        and lhs.num_elems == rhs.num_elems
        and np.array_equal(lhs.elems, rhs.elems)
        and np.allclose(lhs.nodes, rhs.nodes)
        and (
            (lhs.ref_edges is None and rhs.ref_edges is None)
            or (
                lhs.ref_edges is not None
                and rhs.ref_edges is not None
                and np.array_equal(lhs.ref_edges, rhs.ref_edges)
            )
        )
    )


def _build_refine_mark(
    mark_geom: np.ndarray,
    mark_comp_major: np.ndarray,
    mark_comp_peak: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    refine_mark = np.asarray(mark_geom | mark_comp_major | mark_comp_peak, dtype=bool)
    return np.asarray(mark_geom, dtype=bool), np.asarray(mark_comp_peak, dtype=bool), refine_mark


def _adapt_mesh(
    mesh: TriMesh,
    rho: np.ndarray,
    refine_mark: np.ndarray,
    settings: AtoptSettings,
) -> tuple[TriMesh, np.ndarray, bool, dict[str, float | int | bool], dict[str, object]]:
    refine_mark = np.asarray(refine_mark, dtype=bool).reshape(-1)

    refined_mesh, refine_sources = refine_marked_triangles(
        mesh,
        np.flatnonzero(refine_mark),
        return_elem_sources=True,
    )
    refined_rho = map_field_by_sources(np.asarray(rho, dtype=float), refine_sources)
    # Restore a second refinement depth step so marked regions receive the same
    # extra local resolution as the stronger baseline backend.
    refine_stage2 = np.asarray(
        [
            any(bool(refine_mark[int(src_idx)]) for src_idx in src)
            for src in refine_sources
        ],
        dtype=bool,
    )
    refine_sources_stage2: list[list[int]] | None = None
    if np.any(refine_stage2):
        refined_mesh, refine_sources_stage2 = refine_marked_triangles(
            refined_mesh,
            np.flatnonzero(refine_stage2),
            return_elem_sources=True,
        )
        refined_rho = map_field_by_sources(refined_rho, refine_sources_stage2)

    if settings.hc > 0.0:
        coarsen_indicators = np.maximum(np.asarray(refined_rho, dtype=float) - float(settings.rho_min), 0.0)
        coarsen_mark = mark_coarsening(
            coarsen_indicators,
            tol=settings.coarsen_density_tol,
            theta=settings.hc,
        )
        adapted_mesh, coarsen_sources = coarsen_marked_triangles(
            refined_mesh,
            np.flatnonzero(coarsen_mark),
            return_elem_sources=True,
        )
        rho_seed = map_field_by_sources(
            refined_rho,
            coarsen_sources,
            source_weights=triangle_areas(refined_mesh),
        )
    else:
        adapted_mesh = refined_mesh
        rho_seed = refined_rho
        coarsen_mark = np.zeros(adapted_mesh.num_elems, dtype=bool)
        coarsen_sources = _identity_sources(refined_mesh.num_elems)

    stats = {
        "refine_union_count": int(np.sum(refine_mark)),
        "refine_stage2_count": int(np.sum(refine_stage2)),
        "elements_after_refine": int(refined_mesh.num_elems),
        "coarsen_mark_count": int(np.sum(coarsen_mark)),
        "elements_after_coarsen": int(adapted_mesh.num_elems),
        "elements_added_by_refine": int(refined_mesh.num_elems - mesh.num_elems),
        "elements_removed_by_coarsen": int(refined_mesh.num_elems - adapted_mesh.num_elems),
        "net_elements_added": int(adapted_mesh.num_elems - mesh.num_elems),
    }

    adapt_intermediate: dict[str, object] = {
        "refined_mesh": refined_mesh,
        "refined_rho": np.asarray(refined_rho, dtype=float),
        "refine_sources": _compose_refine_sources(refine_sources, refine_sources_stage2),
        "coarsen_sources": [list(int(v) for v in src) for src in coarsen_sources],
    }

    return (
        adapted_mesh,
        np.asarray(rho_seed, dtype=float),
        not _same_mesh(mesh, adapted_mesh),
        stats,
        adapt_intermediate,
    )


def _adaptive_loop(
    problem: AtoptProblem,
    settings: AtoptSettings,
    variant: str = "full",
    checkpoint_callback=None,
    state_snapshot_callback=None,
) -> tuple[
    OptimizationResult,
    list[OptimizationResult],
    list[dict],
    list[dict],
    list[int],
    list[dict],
]:
    variant_key = str(variant).strip().lower()
    if variant_key not in {"full", "gq_only"}:
        raise ValueError(f"Unknown adaptive variant '{variant}'.")
    variant_label = "adaptive" if variant_key == "full" else "gq-only"
    mesh = generate_problem_mesh(
        problem,
        problem.initial_mesh,
        triangulation_pattern=settings.triangulation_pattern,
    )
    rho_seed: np.ndarray | None = None
    prev_projected: np.ndarray | None = None
    prev_mesh: TriMesh | None = None
    prev_rho: np.ndarray | None = None
    prev_adapt_intermediate: dict[str, object] | None = None
    loop_rows: list[dict] = []
    iter_rows: list[dict] = []
    adapt_rows: list[dict] = []
    loop_results: list[OptimizationResult] = []
    mesh_change_steps: list[int] = []
    total_iterations = 0
    cost_index = 0.0
    final_result: OptimizationResult | None = None

    def _checkpoint() -> None:
        if checkpoint_callback is not None:
            checkpoint_callback(loop_rows, adapt_rows)

    for loop_idx in range(int(settings.max_adaptive_loops)):
        loop_id = loop_idx + 1
        areas = triangle_areas(mesh)
        rho_seed_before_opt = _prepare_density_seed(mesh.num_elems, settings, rho_seed)
        rho_seed_vf = _volume_fraction(rho_seed_before_opt, areas)
        rho_projected_prev_vf = (
            np.nan if prev_projected is None else _volume_fraction(prev_projected, areas)
        )
        _log_progress(
            f"{problem.name} [{variant_label}] loop {loop_id}/{int(settings.max_adaptive_loops)} "
            f"start on {mesh.num_elems} elements"
        )
        result = _optimize_density(
            mesh,
            problem,
            settings,
            rho_seed,
            loop_id,
            progress_label=f"{problem.name} [{variant_label}] loop {loop_id}/{int(settings.max_adaptive_loops)}",
        )
        loop_results.append(result)
        if state_snapshot_callback is not None:
            state_snapshot_callback(loop_id, result)
        gC_T, gq_T = estimate_errors(mesh, result.rho, result.state.stresses, problem)
        if prev_projected is None:
            Dk_num = np.nan
            Dk_den = np.nan
            Dk_current = np.nan
            Dk_pre_coarsen = np.nan
            Dk_pre_projection = np.nan
        else:
            Dk_num, Dk_den, Dk_current = _design_difference_components(
                mesh, result.rho, prev_projected
            )
            Dk_pre_coarsen = _dk_on_refined(prev_adapt_intermediate, result.rho)
            Dk_pre_projection = _dk_on_prev_mesh(
                prev_mesh, prev_rho, prev_adapt_intermediate, result.rho
            )
        # Preserve the single-scalar Dk alias used by stopping/logging below.
        Dk = Dk_current

        total_iterations += int(result.iterations)
        cost_index += float(mesh.num_elems * result.iterations)
        _log_progress(
            f"{problem.name} [{variant_label}] loop {loop_id} complete: "
            f"iterations={int(result.iterations)}, status={result.termination_reason}, "
            f"max_change={result.final_max_density_change:.3e}, Dk={_format_progress_value(Dk)}, "
            f"gC={float(np.sum(gC_T)):.4e}, gq={float(np.sum(gq_T)):.4e}, "
            f"cost_index_total={cost_index:.4e}"
        )
        for row in result.history:
            row = dict(row)
            row["global_iteration"] = len(iter_rows) + 1
            iter_rows.append(row)

        loop_rows.append(
            {
                "loop": int(loop_idx + 1),
                "elements": int(mesh.num_elems),
                "paper_target_elements": (
                    int(problem.paper_adaptive_mesh_sequence[loop_idx])
                    if loop_idx < len(problem.paper_adaptive_mesh_sequence)
                    else np.nan
                ),
                "elements_delta_to_paper": (
                    int(mesh.num_elems) - int(problem.paper_adaptive_mesh_sequence[loop_idx])
                    if loop_idx < len(problem.paper_adaptive_mesh_sequence)
                    else np.nan
                ),
                "iterations": int(result.iterations),
                "optimizer_converged": bool(result.converged),
                "optimizer_status": str(result.termination_reason),
                "final_max_density_change": float(result.final_max_density_change),
                "compliance": float(result.state.compliance),
                "gC": float(np.sum(gC_T)),
                "gq": float(np.sum(gq_T)),
                "Dk": float(Dk_current) if np.isfinite(Dk_current) else np.nan,
                "Dk_pre_coarsen": (
                    float(Dk_pre_coarsen) if np.isfinite(Dk_pre_coarsen) else np.nan
                ),
                "Dk_pre_projection": (
                    float(Dk_pre_projection)
                    if np.isfinite(Dk_pre_projection)
                    else np.nan
                ),
                "cost_index_increment": float(mesh.num_elems * result.iterations),
                "cost_index_total": float(cost_index),
            }
        )
        adapt_row = {
            "loop": int(loop_idx + 1),
            "elements": int(mesh.num_elems),
            "gq_total": float(np.sum(gq_T)),
            "gC_total": float(np.sum(gC_T)),
            "rho_seed_volume_fraction_before_opt": float(rho_seed_vf),
            "rho_projected_previous_volume_fraction": float(rho_projected_prev_vf),
            "rho_final_volume_fraction_after_opt": float(_volume_fraction(result.rho, areas)),
            "rho_seed_next_volume_fraction_after_adapt": np.nan,
            "rho_transfer_volume_fraction_delta": np.nan,
            "Dk_numerator": float(Dk_num) if np.isfinite(Dk_num) else np.nan,
            "Dk_denominator": float(Dk_den) if np.isfinite(Dk_den) else np.nan,
            "Dk_value": float(Dk) if np.isfinite(Dk) else np.nan,
            "optimizer_first_compliance": (
                float(result.history[0]["compliance"]) if result.history else float(result.state.compliance)
            ),
            "optimizer_last_compliance": (
                float(result.history[-1]["compliance"]) if result.history else float(result.state.compliance)
            ),
            "mark_gq_count": np.nan,
            "mark_gq_mass": np.nan,
            "mark_gq_fraction": np.nan,
            "mark_gq_refine_count": np.nan,
            "mark_gq_refine_mass": np.nan,
            "mark_gq_refine_fraction": np.nan,
            "mark_gC_hr1_count": np.nan,
            "mark_gC_hr1_mass": np.nan,
            "mark_gC_hr1_fraction": np.nan,
            "mark_gC_hr2_count": np.nan,
            "mark_gC_hr2_mass": np.nan,
            "mark_gC_hr2_fraction": np.nan,
            "mark_gC_hr2_refine_count": np.nan,
            "mark_gC_hr2_refine_mass": np.nan,
            "mark_gC_hr2_refine_fraction": np.nan,
            "refine_union_count": np.nan,
            "refine_stage2_count": np.nan,
            "refine_union_gq_mass": np.nan,
            "refine_union_gq_fraction": np.nan,
            "refine_union_gC_mass": np.nan,
            "refine_union_gC_fraction": np.nan,
            "elements_after_refine": np.nan,
            "coarsen_mark_count": np.nan,
            "elements_after_coarsen": np.nan,
            "elements_added_by_refine": np.nan,
            "elements_removed_by_coarsen": np.nan,
            "net_elements_added": np.nan,
            "growth_after_refine": np.nan,
            "net_growth_factor": np.nan,
            "mesh_changed": False,
        }

        final_result = result
        if not bool(result.converged):
            adapt_rows.append(adapt_row)
            _checkpoint()
            _log_progress(
                f"{problem.name} [{variant_label}] stopping after loop {loop_id}: "
                f"optimizer_status={result.termination_reason}, "
                f"max_change={result.final_max_density_change:.3e}; "
                "skipping further adaptivity on a nonconverged design"
            )
            break
        # Dk is the paper's outer stopping metric between successive optimized
        # designs, so only accept it after the inner optimizer has converged.
        if bool(result.converged) and np.isfinite(Dk) and Dk < float(settings.adaptive_tol):
            adapt_rows.append(adapt_row)
            _checkpoint()
            _log_progress(
                f"{problem.name} [{variant_label}] stopping after loop {loop_id}: "
                f"Dk={float(Dk):.4e} < adaptive_tol={float(settings.adaptive_tol):.4e}"
            )
            break
        if loop_idx + 1 >= int(settings.max_adaptive_loops):
            adapt_rows.append(adapt_row)
            _checkpoint()
            _log_progress(
                f"{problem.name} [{variant_label}] stopping after loop {loop_id}: "
                f"reached max_adaptive_loops={int(settings.max_adaptive_loops)}"
            )
            break

        mark_geom = mark_refinement(gq_T, settings.hr0)
        if variant_key == "full":
            mark_comp_major = mark_refinement(gC_T, settings.hr1)
            # Paper-faithful structural ablation: a literal second MARKref call
            # on the same compliance indicator field.
            mark_comp_peak = mark_refinement(gC_T, settings.hr2)
        else:
            mark_comp_major = np.zeros(mesh.num_elems, dtype=bool)
            mark_comp_peak = np.zeros(mesh.num_elems, dtype=bool)
        mark_geom_refine, mark_comp_peak_refine, refine_union = _build_refine_mark(
            mark_geom,
            mark_comp_major,
            mark_comp_peak,
        )
        new_mesh, rho_seed_next, changed, adapt_stats, adapt_intermediate = _adapt_mesh(
            mesh,
            result.rho,
            refine_union,
            settings,
        )
        adapt_row.update(
            {
                "mark_gq_count": int(np.sum(mark_geom)),
                "mark_gq_mass": _marked_mass(mark_geom, gq_T),
                "mark_gq_fraction": _marked_fraction(mark_geom, gq_T),
                "mark_gq_refine_count": int(np.sum(mark_geom_refine)),
                "mark_gq_refine_mass": _marked_mass(mark_geom_refine, gq_T),
                "mark_gq_refine_fraction": _marked_fraction(mark_geom_refine, gq_T),
                "mark_gC_hr1_count": int(np.sum(mark_comp_major)),
                "mark_gC_hr1_mass": _marked_mass(mark_comp_major, gC_T),
                "mark_gC_hr1_fraction": _marked_fraction(mark_comp_major, gC_T),
                "mark_gC_hr2_count": int(np.sum(mark_comp_peak)),
                "mark_gC_hr2_mass": _marked_mass(mark_comp_peak, gC_T),
                "mark_gC_hr2_fraction": _marked_fraction(mark_comp_peak, gC_T),
                "mark_gC_hr2_refine_count": int(np.sum(mark_comp_peak_refine)),
                "mark_gC_hr2_refine_mass": _marked_mass(mark_comp_peak_refine, gC_T),
                "mark_gC_hr2_refine_fraction": _marked_fraction(mark_comp_peak_refine, gC_T),
                "refine_union_count": int(adapt_stats["refine_union_count"]),
                "refine_stage2_count": int(adapt_stats["refine_stage2_count"]),
                "refine_union_gq_mass": _marked_mass(refine_union, gq_T),
                "refine_union_gq_fraction": _marked_fraction(refine_union, gq_T),
                "refine_union_gC_mass": _marked_mass(refine_union, gC_T),
                "refine_union_gC_fraction": _marked_fraction(refine_union, gC_T),
                "elements_after_refine": int(adapt_stats["elements_after_refine"]),
                "coarsen_mark_count": int(adapt_stats["coarsen_mark_count"]),
                "elements_after_coarsen": int(adapt_stats["elements_after_coarsen"]),
                "elements_added_by_refine": int(adapt_stats["elements_added_by_refine"]),
                "elements_removed_by_coarsen": int(adapt_stats["elements_removed_by_coarsen"]),
                "net_elements_added": int(adapt_stats["net_elements_added"]),
                "growth_after_refine": float(adapt_stats["elements_after_refine"]) / float(mesh.num_elems),
                "net_growth_factor": float(adapt_stats["elements_after_coarsen"]) / float(mesh.num_elems),
                "mesh_changed": bool(changed),
            }
        )
        rho_seed_next_vf = _volume_fraction(rho_seed_next, triangle_areas(new_mesh))
        adapt_row["rho_seed_next_volume_fraction_after_adapt"] = float(rho_seed_next_vf)
        adapt_row["rho_transfer_volume_fraction_delta"] = float(
            rho_seed_next_vf - float(adapt_row["rho_final_volume_fraction_after_opt"])
        )
        adapt_rows.append(adapt_row)
        _checkpoint()
        _log_progress(
            f"{problem.name} [{variant_label}] mesh update after loop {loop_id}: "
            f"refine_union={int(adapt_stats['refine_union_count'])}, "
            f"after_refine={int(adapt_stats['elements_after_refine'])}, "
            f"coarsen_mark={int(adapt_stats['coarsen_mark_count'])}, "
            f"after_coarsen={int(adapt_stats['elements_after_coarsen'])}, "
            f"changed={bool(changed)}"
        )
        if not changed:
            _log_progress(
                f"{problem.name} [{variant_label}] stopping after loop {loop_id}: mesh unchanged"
            )
            break

        prev_projected = rho_seed_next.copy()
        prev_mesh = mesh
        prev_rho = np.asarray(result.rho, dtype=float).copy()
        prev_adapt_intermediate = adapt_intermediate
        rho_seed = rho_seed_next
        mesh_change_steps.append(total_iterations)
        mesh = new_mesh

    if final_result is None:
        raise RuntimeError("Adaptive run produced no optimization result.")

    return final_result, loop_results, loop_rows, iter_rows, mesh_change_steps, adapt_rows


def _run_fixed_case(
    problem: AtoptProblem,
    settings: AtoptSettings,
    spec,
    *,
    fixed_idx: int,
) -> tuple[OptimizationResult, dict, list[dict]]:
    mesh = generate_problem_mesh(
        problem, spec, triangulation_pattern=settings.triangulation_pattern
    )
    result = _optimize_density(
        mesh,
        problem,
        settings,
        rho_init=None,
        loop_idx=fixed_idx,
        progress_label=f"{problem.name} [fixed {spec.display_name}]",
    )
    gC_T, gq_T = estimate_errors(mesh, result.rho, result.state.stresses, problem)
    paper_row = _paper_fixed_row(problem, int(spec.display_name))
    summary_row = {
        "paper_target_elements": spec.display_name,
        "elements": int(mesh.num_elems),
        "iterations": int(result.iterations),
        "optimizer_converged": bool(result.converged),
        "optimizer_status": str(result.termination_reason),
        "final_max_density_change": float(result.final_max_density_change),
        "compliance": float(result.state.compliance),
        "gC": float(np.sum(gC_T)),
        "paper_gC": float(paper_row.gC) if paper_row is not None else np.nan,
        "gC_ratio_to_paper": _ratio_to_paper(float(np.sum(gC_T)), None if paper_row is None else paper_row.gC),
        "gq": float(np.sum(gq_T)),
        "paper_gq": float(paper_row.gq) if paper_row is not None else np.nan,
        "gq_ratio_to_paper": _ratio_to_paper(float(np.sum(gq_T)), None if paper_row is None else paper_row.gq),
        "cost_index_total": float(mesh.num_elems * result.iterations),
        "paper_cost_index": float(paper_row.cost_index) if paper_row is not None else np.nan,
        "cost_index_ratio_to_paper": _ratio_to_paper(
            float(mesh.num_elems * result.iterations),
            None if paper_row is None else paper_row.cost_index,
        ),
    }
    iter_rows: list[dict] = []
    for row in result.history:
        row = dict(row)
        row["paper_target_elements"] = spec.display_name
        iter_rows.append(row)
    return result, summary_row, iter_rows


def _run_fixed_phases(
    problem: AtoptProblem,
    settings: AtoptSettings,
    output_dir: str,
    debug: bool,
    timing_rows: list[dict],
    timing_path: str,
) -> tuple[list[OptimizationResult], list[dict], list[dict]]:
    fixed_results: list[OptimizationResult] = []
    fixed_summary: list[dict] = []
    fixed_history: list[dict] = []
    for fixed_idx, spec in enumerate(problem.fixed_meshes, start=1):
        _log_progress(f"{problem.name}: starting fixed baseline {spec.display_name}")
        fixed_phase_idx, fixed_phase_start = _start_timing_phase(
            timing_rows,
            timing_path,
            example=problem.name,
            phase=f"fixed_{spec.display_name}",
            phase_kind="fixed",
            phase_target=str(spec.display_name),
        )
        fixed_result, fixed_row, fixed_iter_rows = _run_fixed_case(
            problem,
            settings,
            spec,
            fixed_idx=fixed_idx,
        )
        fixed_results.append(fixed_result)
        fixed_summary.append(fixed_row)
        fixed_history.extend(fixed_iter_rows)
        if debug:
            _write_csv(os.path.join(output_dir, "fixed_iteration_history.csv"), fixed_history)
        _finish_timing_phase(
            timing_rows,
            timing_path,
            fixed_phase_idx,
            fixed_phase_start,
            iterations=int(fixed_row["iterations"]),
            cost_index=float(fixed_row["cost_index_total"]),
            final_elements=int(fixed_row["elements"]),
            loop_count=1,
            all_optimizer_converged=bool(fixed_row["optimizer_converged"]),
            optimizer_status=str(fixed_row["optimizer_status"]),
        )
        _log_progress(
            f"{problem.name}: fixed baseline {spec.display_name} finished with "
            f"iterations={int(fixed_row['iterations'])}, "
            f"status={str(fixed_row['optimizer_status'])}, "
            f"gC={float(fixed_row['gC']):.4e}, gq={float(fixed_row['gq']):.4e}"
        )
    return fixed_results, fixed_summary, fixed_history


def run_benchmark(
    problem_name: str,
    settings: AtoptSettings | None = None,
    output_dir: str | None = None,
    debug: bool = False,
    skip_fixed: bool = False,
) -> dict[str, object]:
    """Run one ATOPT example and export the compact benchmark outputs."""

    settings = settings or AtoptSettings()
    problem = make_problem(problem_name)
    _log_progress(
        f"Starting benchmark for {problem.name} "
        f"(debug={bool(debug)}, skip_fixed={bool(skip_fixed)})"
    )
    if output_dir is None:
        output_dir = _default_problem_output_dir(problem.name)
    output_dir = _ensure_dir(output_dir)
    _purge_problem_outputs(output_dir)
    timing_path = os.path.join(output_dir, TIMING_CSV_NAME)
    timing_rows: list[dict] = []
    total_idx, total_start = _start_timing_phase(
        timing_rows,
        timing_path,
        example=problem.name,
        phase="total",
        phase_kind="aggregate",
    )

    plot_problem_setup(problem, os.path.join(output_dir, "problem_setup.png"))

    adaptive_idx, adaptive_start = _start_timing_phase(
        timing_rows,
        timing_path,
        example=problem.name,
        phase="adaptive",
        phase_kind="adaptive",
    )
    adaptive_loop_history_path = os.path.join(output_dir, "adaptive_loop_history.csv")
    adaptive_adaptivity_path = os.path.join(output_dir, "adaptive_adaptivity_history.csv")

    def _adaptive_checkpoint(loop_rows: list[dict], adapt_rows: list[dict]) -> None:
        _write_csv(adaptive_loop_history_path, loop_rows)
        if debug:
            _write_csv(adaptive_adaptivity_path, adapt_rows)

    def _adaptive_state_snapshot(loop_id: int, result: OptimizationResult) -> None:
        if debug:
            _write_loop_state_snapshot(output_dir, "adaptive", loop_id, result)

    _log_progress(f"{problem.name}: starting adaptive ATOPT phase")
    adaptive_final, adaptive_loops, adaptive_summary, adaptive_history, mesh_change_steps, adaptive_adaptivity = _adaptive_loop(
        problem,
        settings,
        variant="full",
        checkpoint_callback=_adaptive_checkpoint,
        state_snapshot_callback=_adaptive_state_snapshot if debug else None,
    )

    _write_csv(adaptive_loop_history_path, adaptive_summary)
    adaptive_report_idx, adaptive_comparison_basis = _adaptive_report_index(problem, adaptive_summary)
    adaptive_report = adaptive_loops[adaptive_report_idx]
    if adaptive_comparison_basis == "paper_horizon":
        _log_progress(
            f"{problem.name}: reporting adaptive outputs on paper-horizon loop "
            f"{adaptive_report_idx + 1}/{len(adaptive_loops)} "
            f"({adaptive_report.mesh.num_elems} elements); "
            f"actual final loop has {adaptive_final.mesh.num_elems} elements"
        )
    if debug:
        _write_csv(os.path.join(output_dir, "adaptive_iteration_history.csv"), adaptive_history)
        _write_csv(adaptive_adaptivity_path, adaptive_adaptivity)
    plot_adaptive_sequence(
        [item.mesh for item in adaptive_loops],
        [item.rho for item in adaptive_loops],
        settings.rho_min,
        os.path.join(output_dir, "adaptive_sequence.png"),
    )
    plot_final_mesh(adaptive_report.mesh, os.path.join(output_dir, "adaptive_final_mesh.png"))
    plot_compliance_history(
        [float(row["compliance"]) for row in adaptive_history],
        mesh_change_steps,
        os.path.join(output_dir, "compliance_history.png"),
    )
    adaptive_all_converged = all(bool(row["optimizer_converged"]) for row in adaptive_summary)
    _finish_timing_phase(
        timing_rows,
        timing_path,
        adaptive_idx,
        adaptive_start,
        # final_elements / loop_count = what actually ran (the full executed run)
        iterations=sum(int(row["iterations"]) for row in adaptive_summary),
        cost_index=float(adaptive_summary[-1]["cost_index_total"]),
        final_elements=int(adaptive_final.mesh.num_elems),
        loop_count=len(adaptive_summary),
        # reported_elements / reported_loop = what summary.csv compares against paper
        # (may be paper-horizon loop, not the last executed loop)
        reported_elements=int(adaptive_report.mesh.num_elems),
        reported_loop=int(adaptive_report_idx + 1),
        comparison_basis=str(adaptive_comparison_basis),
        all_optimizer_converged=adaptive_all_converged,
        optimizer_status="all_converged" if adaptive_all_converged else "nonconverged_loop",
    )
    _log_progress(
        f"{problem.name}: adaptive ATOPT phase finished with {len(adaptive_summary)} loops, "
        f"final_elements={int(adaptive_final.mesh.num_elems)}, "
        f"all_optimizer_converged={adaptive_all_converged}"
    )

    gq_idx, gq_start = _start_timing_phase(
        timing_rows,
        timing_path,
        example=problem.name,
        phase="gq_only",
        phase_kind="gq_only",
    )
    gq_loop_history_path = os.path.join(output_dir, "gq_only_loop_history.csv")
    gq_adaptivity_path = os.path.join(output_dir, "gq_only_adaptivity_history.csv")

    def _gq_checkpoint(loop_rows: list[dict], adapt_rows: list[dict]) -> None:
        if debug:
            _write_csv(gq_loop_history_path, loop_rows)
            _write_csv(gq_adaptivity_path, adapt_rows)

    def _gq_state_snapshot(loop_id: int, result: OptimizationResult) -> None:
        if debug:
            _write_loop_state_snapshot(output_dir, "gq_only", loop_id, result)

    _log_progress(f"{problem.name}: starting gq-only adaptive phase")
    gq_only_final, gq_only_loops, gq_only_summary, gq_only_history, _, gq_only_adaptivity = _adaptive_loop(
        problem,
        settings,
        variant="gq_only",
        checkpoint_callback=_gq_checkpoint if debug else None,
        state_snapshot_callback=_gq_state_snapshot if debug else None,
    )
    if debug:
        _write_csv(gq_loop_history_path, gq_only_summary)
        _write_csv(os.path.join(output_dir, "gq_only_iteration_history.csv"), gq_only_history)
        _write_csv(gq_adaptivity_path, gq_only_adaptivity)
    plot_final_mesh(gq_only_final.mesh, os.path.join(output_dir, "gq_only_final_mesh.png"))
    gq_all_converged = all(bool(row["optimizer_converged"]) for row in gq_only_summary)
    _finish_timing_phase(
        timing_rows,
        timing_path,
        gq_idx,
        gq_start,
        iterations=sum(int(row["iterations"]) for row in gq_only_summary),
        cost_index=float(gq_only_summary[-1]["cost_index_total"]),
        final_elements=int(gq_only_final.mesh.num_elems),
        loop_count=len(gq_only_summary),
        all_optimizer_converged=gq_all_converged,
        optimizer_status="all_converged" if gq_all_converged else "nonconverged_loop",
    )
    _log_progress(
        f"{problem.name}: gq-only phase finished with {len(gq_only_summary)} loops, "
        f"final_elements={int(gq_only_final.mesh.num_elems)}, "
        f"all_optimizer_converged={gq_all_converged}"
    )

    fixed_results: list[OptimizationResult] = []
    fixed_summary: list[dict] = []
    fixed_history: list[dict] = []
    if not skip_fixed:
        fixed_results, fixed_summary, fixed_history = _run_fixed_phases(
            problem,
            settings,
            output_dir,
            debug,
            timing_rows,
            timing_path,
        )
    else:
        _log_progress(f"{problem.name}: skipping fixed-grid baselines")

    if fixed_results:
        plot_comparison(
            adaptive_report.mesh,
            adaptive_report.rho,
            [
                (f"Fixed {row['paper_target_elements']}", result.mesh, result.rho)
                for row, result in zip(fixed_summary, fixed_results)
            ],
            settings.rho_min,
            os.path.join(output_dir, "adaptive_vs_fixed.png"),
        )
    finest_fixed_idx = (
        max(range(len(fixed_results)), key=lambda idx: fixed_results[idx].mesh.num_elems)
        if fixed_results
        else None
    )
    plot_comparison(
        adaptive_report.mesh,
        adaptive_report.rho,
        (
            [("GQ only", gq_only_final.mesh, gq_only_final.rho)]
            if finest_fixed_idx is None
            else [
                ("GQ only", gq_only_final.mesh, gq_only_final.rho),
                (
                    f"Fixed {fixed_summary[finest_fixed_idx]['paper_target_elements']}",
                    fixed_results[finest_fixed_idx].mesh,
                    fixed_results[finest_fixed_idx].rho,
                ),
            ]
        ),
        settings.rho_min,
        os.path.join(output_dir, "adaptive_vs_gq_only_vs_fixed.png"),
        reference_title="ATOPT",
    )

    summary_rows = _build_summary_rows(problem, adaptive_loops, adaptive_summary, fixed_summary)
    _write_csv(os.path.join(output_dir, SUMMARY_CSV_NAME), summary_rows)

    total_iterations = int(
        sum(int(row["iterations"]) for row in adaptive_summary)
        + sum(int(row["iterations"]) for row in gq_only_summary)
        + sum(int(row["iterations"]) for row in fixed_summary)
    )
    total_cost_index = float(
        float(adaptive_summary[-1]["cost_index_total"])
        + float(gq_only_summary[-1]["cost_index_total"])
        + sum(float(row["cost_index_total"]) for row in fixed_summary)
    )
    total_converged = bool(
        adaptive_all_converged
        and gq_all_converged
        and all(bool(row["optimizer_converged"]) for row in fixed_summary)
    )
    _finish_timing_phase(
        timing_rows,
        timing_path,
        total_idx,
        total_start,
        iterations=total_iterations,
        cost_index=total_cost_index,
        loop_count=(len(adaptive_summary) + len(gq_only_summary) + len(fixed_summary)),
        all_optimizer_converged=total_converged,
        optimizer_status="all_completed_converged" if total_converged else "contains_nonconverged_phase",
    )
    _log_progress(
        f"Finished benchmark for {problem.name}: total_iterations={total_iterations}, "
        f"total_cost_index={total_cost_index:.4e}, "
        f"all_optimizer_converged={total_converged}"
    )

    return {
        "problem": problem,
        "settings": settings,
        "adaptive": adaptive_final,
        "adaptive_report": adaptive_report,
        "adaptive_report_idx": adaptive_report_idx,
        "adaptive_comparison_basis": adaptive_comparison_basis,
        "adaptive_loops": adaptive_loops,
        "adaptive_summary": adaptive_summary,
        "adaptive_adaptivity": adaptive_adaptivity,
        "gq_only": gq_only_final,
        "gq_only_loops": gq_only_loops,
        "gq_only_summary": gq_only_summary,
        "gq_only_adaptivity": gq_only_adaptivity,
        "fixed_results": fixed_results,
        "fixed_summary": fixed_summary,
        "summary": summary_rows,
        "timing": timing_rows,
        "output_dir": output_dir,
        "debug": debug,
        "skip_fixed": bool(skip_fixed),
    }


def run_article_examples(
    settings: AtoptSettings | None = None,
    output_root: str = DEFAULT_OUTPUT_ROOT,
    debug: bool = False,
    skip_fixed_for: tuple[str, ...] = (),
) -> dict[str, object]:
    """Run all four article examples and export a combined Table 1 summary."""

    settings = settings or AtoptSettings()
    output_root = _ensure_dir(output_root)
    combined_path = os.path.join(output_root, COMBINED_TABLE_CSV_NAME)
    combined_timing_path = os.path.join(output_root, COMBINED_TIMING_CSV_NAME)
    _remove_file(combined_path)
    _remove_file(combined_timing_path)

    results: dict[str, dict[str, object]] = {}
    combined_rows: list[dict] = []
    combined_timing_rows: list[dict] = []
    skip_fixed_set = {str(name) for name in skip_fixed_for}
    _log_progress(
        f"Starting article_examples batch "
        f"(debug={bool(debug)}, skip_fixed_for={sorted(skip_fixed_set)})"
    )
    for problem_name in available_problem_names():
        result = run_benchmark(
            problem_name,
            settings=settings,
            output_dir=os.path.join(output_root, problem_name),
            debug=debug,
            skip_fixed=problem_name in skip_fixed_set,
        )
        results[problem_name] = result
        combined_rows.extend(result["summary"])
        combined_timing_rows.extend(result["timing"])
        _write_csv(combined_path, combined_rows)
        _write_csv(combined_timing_path, combined_timing_rows)
    _log_progress("Finished article_examples batch")
    return {
        "settings": settings,
        "results": results,
        "table1_combined": combined_rows,
        "timing_combined": combined_timing_rows,
        "output_root": output_root,
        "debug": debug,
        "skip_fixed_for": tuple(skip_fixed_for),
    }
