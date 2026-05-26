"""ATOPT benchmark runner."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass

import numpy as np

from .estimators import estimate_errors
from .fem import StateSolution, solve_state
from .filtering import filter_sensitivities
from .marking import mark_coarsening, mark_refinement
from .mesh import (
    TriMesh,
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
FIGURE_FILE_NAMES = (
    "problem_setup.png",
    "adaptive_sequence.png",
    "adaptive_final_mesh.png",
    "gq_only_final_mesh.png",
    "compliance_history.png",
    "adaptive_vs_fixed.png",
    "adaptive_vs_gq_only_vs_fixed.png",
)
LEGACY_FIGURES_DIR_NAME = "figures"
LEGACY_CSV_NAMES = (
    "settings.csv",
    "paper_table1_reference.csv",
    "paper_horizon_table1.csv",
    "table1.csv",
    "fixed_summary.csv",
    SUMMARY_CSV_NAME,
    "adaptive_loop_history.csv",
    "gq_only_loop_history.csv",
    "adaptive_iteration_history.csv",
    "gq_only_iteration_history.csv",
    "fixed_iteration_history.csv",
)
LEGACY_FIGURE_SUFFIXES = (
    "problem_setup.png",
    "adaptive_sequence.png",
    "adaptive_sequence_paper_horizon.png",
    "adaptive_final_mesh.png",
    "gq_only_final_mesh.png",
    "compliance_history.png",
    "adaptive_vs_fixed.png",
    "adaptive_vs_gq_only_vs_fixed.png",
)


@dataclass
class AtoptSettings:
    penal: float = 3.0
    rho_min: float = 1e-3
    initial_density: float = 1.0
    move_limit: float = 0.40
    mma_asyinit: float = 0.5
    mma_asyincr: float = 1.2
    mma_asydecr: float = 0.7
    mma_regularization: float = 1e-5
    mma_albefa: float = 0.1
    mma_dual_maxiter: int = 80
    optimizer_tol: float = 1e-2
    max_opt_iters: int = 300
    adaptive_tol: float = 5e-2
    max_adaptive_loops: int = 8
    hr0: float = 0.7
    hr1: float = 0.7
    hr2: float = 0.15
    hc: float = 1.0
    refine_passes: int = 2
    coarsen_density_tol: float = 2e-3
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


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _default_problem_output_dir(problem_name: str) -> str:
    return os.path.join(DEFAULT_OUTPUT_ROOT, str(problem_name))


def _remove_file(path: str) -> None:
    if os.path.isfile(path):
        os.remove(path)


def _remove_dir_if_empty(path: str) -> None:
    if not os.path.isdir(path):
        return
    try:
        os.rmdir(path)
    except OSError:
        pass


def _purge_problem_outputs(output_dir: str, legacy_prefix: str) -> None:
    legacy_figures_dir = os.path.join(output_dir, LEGACY_FIGURES_DIR_NAME)
    for name in LEGACY_CSV_NAMES:
        _remove_file(os.path.join(output_dir, name))
    for name in FIGURE_FILE_NAMES:
        _remove_file(os.path.join(output_dir, name))
        _remove_file(os.path.join(legacy_figures_dir, name))
    for suffix in LEGACY_FIGURE_SUFFIXES:
        _remove_file(os.path.join(output_dir, f"{legacy_prefix}_{suffix}"))
        _remove_file(os.path.join(legacy_figures_dir, f"{legacy_prefix}_{suffix}"))
    _remove_dir_if_empty(legacy_figures_dir)


def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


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
    adaptive_final: OptimizationResult,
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
        paper_row = _paper_fixed_row(problem, int(row["paper_target_elements"]))
        rows.append(
            {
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
        )
    return rows


def _optimize_density(
    mesh: TriMesh,
    problem: AtoptProblem,
    settings: AtoptSettings,
    rho_init: np.ndarray | None,
    loop_idx: int,
) -> OptimizationResult:
    areas = triangle_areas(mesh)
    if rho_init is None or len(rho_init) != mesh.num_elems:
        rho = np.full(
            mesh.num_elems,
            float(np.clip(settings.initial_density, settings.rho_min, 1.0)),
            dtype=float,
        )
    else:
        rho = np.clip(np.asarray(rho_init, dtype=float), settings.rho_min, 1.0)

    history: list[dict[str, float | int]] = []
    final_iters = 0
    final_max_change = np.nan
    converged = False
    mma_state: MMAState | None = None

    for it in range(1, int(settings.max_opt_iters) + 1):
        state = solve_state(
            mesh,
            rho,
            problem,
            penal=settings.penal,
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
        )
        rho_new, mma_state = mma_update(
            rho,
            dc_filtered,
            areas,
            float(problem.volume_fraction),
            state=mma_state,
            move=settings.move_limit,
            rho_min=settings.rho_min,
            asyinit=settings.mma_asyinit,
            asyincr=settings.mma_asyincr,
            asydecr=settings.mma_asydecr,
            regularization=settings.mma_regularization,
            albefa=settings.mma_albefa,
            max_dual_iters=settings.mma_dual_maxiter,
        )
        max_change = float(np.max(np.abs(rho_new - rho))) if rho_new.size else 0.0
        history.append(
            {
                "loop": int(loop_idx),
                "iteration": int(it),
                "elements": int(mesh.num_elems),
                "compliance": float(state.compliance),
                "volume_fraction": float(np.sum(rho * areas) / max(np.sum(areas), 1e-14)),
                "max_density_change": max_change,
            }
        )
        rho = rho_new
        final_iters = it
        final_max_change = max_change
        if max_change < float(settings.optimizer_tol):
            converged = True
            break

    final_state = solve_state(
        mesh,
        rho,
        problem,
        penal=settings.penal,
        rho_min=settings.rho_min,
        linear_solver=settings.linear_solver,
        linear_rtol=settings.linear_rtol,
        linear_maxiter=settings.linear_maxiter,
    )
    if history:
        history[-1]["compliance"] = float(final_state.compliance)
        history[-1]["volume_fraction"] = float(np.sum(rho * areas) / max(np.sum(areas), 1e-14))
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


def _design_difference(mesh: TriMesh, rho: np.ndarray, projected_prev: np.ndarray) -> float:
    areas = triangle_areas(mesh)
    num = float(np.sum(areas * np.abs(np.asarray(rho, dtype=float) - np.asarray(projected_prev, dtype=float))))
    den = max(float(np.sum(areas)), 1e-14)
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


def _adapt_mesh(
    mesh: TriMesh,
    rho: np.ndarray,
    mark_geom: np.ndarray,
    mark_comp_major: np.ndarray,
    mark_comp_peak: np.ndarray,
    settings: AtoptSettings,
) -> tuple[TriMesh, np.ndarray, bool]:
    refine_mark = np.asarray(mark_geom | mark_comp_major | mark_comp_peak, dtype=bool)
    refined_mesh = mesh
    refined_rho = np.asarray(rho, dtype=float)
    active_mark = refine_mark.copy()

    for pass_idx in range(max(int(settings.refine_passes), 1)):
        refined_mesh, refine_sources = refine_marked_triangles(
            refined_mesh,
            np.flatnonzero(active_mark),
            return_elem_sources=True,
        )
        refined_rho = map_field_by_sources(refined_rho, refine_sources)
        if pass_idx + 1 >= max(int(settings.refine_passes), 1):
            break
        active_mark = np.asarray(
            [
                any(bool(active_mark[int(src_idx)]) for src_idx in src)
                for src in refine_sources
            ],
            dtype=bool,
        )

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

    return adapted_mesh, np.asarray(rho_seed, dtype=float), not _same_mesh(mesh, adapted_mesh)


def _adaptive_loop(
    problem: AtoptProblem,
    settings: AtoptSettings,
    variant: str = "full",
) -> tuple[
    OptimizationResult,
    list[OptimizationResult],
    list[dict],
    list[dict],
    list[int],
]:
    variant_key = str(variant).strip().lower()
    if variant_key not in {"full", "gq_only"}:
        raise ValueError(f"Unknown adaptive variant '{variant}'.")
    mesh = generate_problem_mesh(problem, problem.initial_mesh)
    rho_seed: np.ndarray | None = None
    prev_projected: np.ndarray | None = None
    loop_rows: list[dict] = []
    iter_rows: list[dict] = []
    loop_results: list[OptimizationResult] = []
    mesh_change_steps: list[int] = []
    total_iterations = 0
    cost_index = 0.0
    final_result: OptimizationResult | None = None

    for loop_idx in range(int(settings.max_adaptive_loops)):
        loop_id = loop_idx + 1
        result = _optimize_density(mesh, problem, settings, rho_seed, loop_id)
        loop_results.append(result)
        gC_T, gq_T = estimate_errors(mesh, result.rho, result.state.stresses, problem)
        Dk = np.nan if prev_projected is None else _design_difference(mesh, result.rho, prev_projected)

        total_iterations += int(result.iterations)
        cost_index += float(mesh.num_elems * result.iterations)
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
                "Dk": float(Dk) if np.isfinite(Dk) else np.nan,
                "cost_index_increment": float(mesh.num_elems * result.iterations),
                "cost_index_total": float(cost_index),
            }
        )

        final_result = result
        if np.isfinite(Dk) and Dk < float(settings.adaptive_tol):
            break
        if loop_idx + 1 >= int(settings.max_adaptive_loops):
            break

        mark_geom = mark_refinement(gq_T, settings.hr0)
        if variant_key == "full":
            mark_comp_major = mark_refinement(gC_T, settings.hr1)
            mark_comp_peak = mark_refinement(
                gC_T,
                settings.hr2,
                eligible=~mark_comp_major,
                target_total=float(np.sum(gC_T)),
            )
        else:
            mark_comp_major = np.zeros(mesh.num_elems, dtype=bool)
            mark_comp_peak = np.zeros(mesh.num_elems, dtype=bool)
        new_mesh, rho_seed_next, changed = _adapt_mesh(
            mesh,
            result.rho,
            mark_geom,
            mark_comp_major,
            mark_comp_peak,
            settings,
        )
        if not changed:
            break

        prev_projected = rho_seed_next.copy()
        rho_seed = rho_seed_next
        mesh_change_steps.append(total_iterations)
        mesh = new_mesh

    if final_result is None:
        raise RuntimeError("Adaptive run produced no optimization result.")

    return final_result, loop_results, loop_rows, iter_rows, mesh_change_steps


def _fixed_runs(
    problem: AtoptProblem,
    settings: AtoptSettings,
) -> tuple[list[OptimizationResult], list[dict], list[dict]]:
    results: list[OptimizationResult] = []
    summary_rows: list[dict] = []
    iter_rows: list[dict] = []

    for fixed_idx, spec in enumerate(problem.fixed_meshes, start=1):
        mesh = generate_problem_mesh(problem, spec)
        result = _optimize_density(mesh, problem, settings, rho_init=None, loop_idx=fixed_idx)
        gC_T, gq_T = estimate_errors(mesh, result.rho, result.state.stresses, problem)
        paper_row = _paper_fixed_row(problem, int(spec.display_name))
        results.append(result)
        summary_rows.append(
            {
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
        )
        for row in result.history:
            row = dict(row)
            row["paper_target_elements"] = spec.display_name
            iter_rows.append(row)

    return results, summary_rows, iter_rows


def run_benchmark(
    problem_name: str,
    settings: AtoptSettings | None = None,
    output_dir: str | None = None,
    debug: bool = False,
) -> dict[str, object]:
    """Run one ATOPT example and export the compact benchmark outputs."""

    settings = settings or AtoptSettings()
    problem = make_problem(problem_name)
    if output_dir is None:
        output_dir = _default_problem_output_dir(problem.name)
    output_dir = _ensure_dir(output_dir)
    _purge_problem_outputs(output_dir, problem.paper_figure_prefix)

    adaptive_final, adaptive_loops, adaptive_summary, adaptive_history, mesh_change_steps = _adaptive_loop(problem, settings, variant="full")
    gq_only_final, gq_only_loops, gq_only_summary, gq_only_history, _ = _adaptive_loop(problem, settings, variant="gq_only")
    fixed_results, fixed_summary, fixed_history = _fixed_runs(problem, settings)

    _write_csv(os.path.join(output_dir, "adaptive_loop_history.csv"), adaptive_summary)
    if debug:
        _write_csv(os.path.join(output_dir, "adaptive_iteration_history.csv"), adaptive_history)
        _write_csv(os.path.join(output_dir, "gq_only_loop_history.csv"), gq_only_summary)
        _write_csv(os.path.join(output_dir, "gq_only_iteration_history.csv"), gq_only_history)
        _write_csv(os.path.join(output_dir, "fixed_iteration_history.csv"), fixed_history)

    plot_problem_setup(problem, os.path.join(output_dir, "problem_setup.png"))
    plot_adaptive_sequence(
        [item.mesh for item in adaptive_loops],
        [item.rho for item in adaptive_loops],
        settings.rho_min,
        os.path.join(output_dir, "adaptive_sequence.png"),
    )
    plot_final_mesh(adaptive_final.mesh, os.path.join(output_dir, "adaptive_final_mesh.png"))
    plot_final_mesh(gq_only_final.mesh, os.path.join(output_dir, "gq_only_final_mesh.png"))
    plot_compliance_history(
        [float(row["compliance"]) for row in adaptive_history],
        mesh_change_steps,
        os.path.join(output_dir, "compliance_history.png"),
    )
    plot_comparison(
        adaptive_final.mesh,
        adaptive_final.rho,
        [
            (f"Fixed {row['paper_target_elements']}", result.mesh, result.rho)
            for row, result in zip(fixed_summary, fixed_results)
        ],
        settings.rho_min,
        os.path.join(output_dir, "adaptive_vs_fixed.png"),
    )
    finest_fixed_idx = max(range(len(fixed_results)), key=lambda idx: fixed_results[idx].mesh.num_elems)
    plot_comparison(
        adaptive_final.mesh,
        adaptive_final.rho,
        [
            ("GQ only", gq_only_final.mesh, gq_only_final.rho),
            (
                f"Fixed {fixed_summary[finest_fixed_idx]['paper_target_elements']}",
                fixed_results[finest_fixed_idx].mesh,
                fixed_results[finest_fixed_idx].rho,
            ),
        ],
        settings.rho_min,
        os.path.join(output_dir, "adaptive_vs_gq_only_vs_fixed.png"),
        reference_title="ATOPT",
    )

    summary_rows = _build_summary_rows(problem, adaptive_loops, adaptive_summary, adaptive_final, fixed_summary)
    _write_csv(os.path.join(output_dir, SUMMARY_CSV_NAME), summary_rows)

    return {
        "problem": problem,
        "settings": settings,
        "adaptive": adaptive_final,
        "adaptive_loops": adaptive_loops,
        "adaptive_summary": adaptive_summary,
        "gq_only": gq_only_final,
        "gq_only_loops": gq_only_loops,
        "gq_only_summary": gq_only_summary,
        "fixed_results": fixed_results,
        "fixed_summary": fixed_summary,
        "summary": summary_rows,
        "output_dir": output_dir,
        "debug": debug,
    }


def run_article_examples(
    settings: AtoptSettings | None = None,
    output_root: str = DEFAULT_OUTPUT_ROOT,
    debug: bool = False,
) -> dict[str, object]:
    """Run all four article examples and export a combined Table 1 summary."""

    settings = settings or AtoptSettings()
    output_root = _ensure_dir(output_root)
    combined_path = os.path.join(output_root, COMBINED_TABLE_CSV_NAME)
    _remove_file(combined_path)

    results: dict[str, dict[str, object]] = {}
    combined_rows: list[dict] = []
    for problem_name in available_problem_names():
        result = run_benchmark(
            problem_name,
            settings=settings,
            output_dir=os.path.join(output_root, problem_name),
            debug=debug,
        )
        results[problem_name] = result
        combined_rows.extend(result["summary"])

    _write_csv(combined_path, combined_rows)
    return {
        "settings": settings,
        "results": results,
        "table1_combined": combined_rows,
        "output_root": output_root,
        "debug": debug,
    }
