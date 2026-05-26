"""ATOPT benchmark runner."""

from __future__ import annotations

import csv
import datetime as dt
import os
import shutil
import time
from dataclasses import dataclass

import numpy as np

from .estimators import decompose_gq_by_density, estimate_errors
from .fem import StateSolution, solve_state
from .filtering import filter_sensitivities
from .marking import mark_coarsening, mark_refinement
from .mesh import (
    TriMesh,
    build_edge_table,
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

# Per-problem outputs produced by the current benchmark runner.
PROBLEM_CSV_FILE_NAMES = (
    SUMMARY_CSV_NAME,
    TIMING_CSV_NAME,
    "mesh_seed_diagnostics.csv",
    "adaptive_iteration_history.csv",
    "gq_only_iteration_history.csv",
    "fixed_iteration_history.csv",
)
PROBLEM_FIGURE_FILE_NAMES = (
    "problem_setup.png",
    "adaptive_sequence.png",
    "adaptive_final_mesh.png",
    "compliance_history.png",
    "adaptive_vs_gq_only_vs_fixed.png",
)
# Legacy output filenames/dirs from older revisions of the benchmark. These
# are purged at the start of a run so stale artefacts do not shadow the
# current outputs.
LEGACY_PROBLEM_CSV_FILE_NAMES = (
    "adaptive_loop_history.csv",
    "adaptive_adaptivity_history.csv",
    "gq_only_loop_history.csv",
    "gq_only_adaptivity_history.csv",
)
LEGACY_PROBLEM_FIGURE_FILE_NAMES = (
    "gq_only_final_mesh.png",
    "adaptive_vs_fixed.png",
)
LEGACY_PROBLEM_OUTPUT_DIRS = ("debug_states",)
OPTIMIZER_PROGRESS_INTERVAL = 25


@dataclass
class AtoptSettings:
    penal: float = 3.0
    rho_min: float = 1e-3
    initial_density: float = 1.0
    filter_radius: float | None = None
    mesh_pattern: str = "standard"
    load_discretization: str = "exact"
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
    linear_solver: str = "direct"
    linear_rtol: float = 1e-8
    linear_maxiter: int = 4000

    def __post_init__(self) -> None:
        self.mesh_pattern = str(self.mesh_pattern).strip().lower()
        self.load_discretization = str(self.load_discretization).strip().lower()
        if self.mesh_pattern not in {"standard", "cross_4tri"}:
            raise ValueError(
                f"Unknown mesh_pattern '{self.mesh_pattern}'. Expected one of: standard, cross_4tri."
            )
        if self.load_discretization not in {"exact", "facet_midpoint"}:
            raise ValueError(
                "Unknown load_discretization "
                f"'{self.load_discretization}'. Expected one of: exact, facet_midpoint."
            )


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


def _effective_filter_radius(problem: AtoptProblem, settings: "AtoptSettings") -> float:
    radius = problem.filter_radius if settings.filter_radius is None else settings.filter_radius
    radius = float(radius)
    if radius < 0.0:
        raise ValueError(f"filter_radius must be nonnegative, got {radius!r}.")
    return radius


def _format_float_range(lo: object, hi: object) -> str:
    lo_val = float(lo)
    hi_val = float(hi)
    if not (np.isfinite(lo_val) and np.isfinite(hi_val)):
        return "n/a"
    if abs(lo_val - hi_val) <= 1e-12 * max(abs(lo_val), abs(hi_val), 1.0):
        return f"{lo_val:.6g}"
    return f"{lo_val:.6g}-{hi_val:.6g}"


def _format_float_list(values: list[float]) -> str:
    return ";".join(f"{float(v):.12g}" for v in values)


def _format_span_list(spans: list[tuple[float, float]]) -> str:
    return ";".join(f"{float(a):.12g}:{float(b):.12g}" for a, b in spans)


def _load_support_stats(mesh: TriMesh, problem: AtoptProblem, mode: str) -> dict[str, object]:
    load_vec = np.asarray(problem.load_segment.end, dtype=float) - np.asarray(
        problem.load_segment.start,
        dtype=float,
    )
    axis = int(np.argmax(np.abs(load_vec)))
    edge_lengths: list[float] = []
    loaded_lengths: list[float] = []
    spans: list[tuple[float, float]] = []
    total_force = np.zeros(2, dtype=float)

    for adj in build_edge_table(mesh).values():
        if len(adj) != 1:
            continue
        rec = adj[0]
        load_data = problem.traction_on_edge(
            rec["p0"],
            rec["p1"],
            load_discretization=mode,
        )
        if load_data is None:
            continue
        traction, a_par, b_par = load_data
        fraction = max(float(b_par) - float(a_par), 0.0)
        if fraction <= 1e-14:
            continue
        p0 = np.asarray(rec["p0"], dtype=float)
        p1 = np.asarray(rec["p1"], dtype=float)
        start = p0 + float(a_par) * (p1 - p0)
        end = p0 + float(b_par) * (p1 - p0)
        loaded_length = float(rec["length"]) * fraction
        edge_lengths.append(float(rec["length"]))
        loaded_lengths.append(float(loaded_length))
        spans.append(tuple(sorted((float(start[axis]), float(end[axis])))))
        total_force += np.asarray(traction, dtype=float) * loaded_length

    prefix = str(mode)
    return {
        f"{prefix}_loaded_edges": int(len(edge_lengths)),
        f"{prefix}_loaded_length": float(np.sum(loaded_lengths)) if loaded_lengths else 0.0,
        f"{prefix}_total_Fx": float(total_force[0]),
        f"{prefix}_total_Fy": float(total_force[1]),
        f"{prefix}_selected_edge_lengths": _format_float_list(edge_lengths),
        f"{prefix}_loaded_sub_lengths": _format_float_list(loaded_lengths),
        f"{prefix}_loaded_spans": _format_span_list(spans),
    }


def _seed_mesh_diagnostics(problem: AtoptProblem, settings: "AtoptSettings") -> dict[str, object]:
    mesh = generate_problem_mesh(problem, problem.initial_mesh, mesh_pattern=settings.mesh_pattern)
    row: dict[str, object] = {
        "problem": problem.name,
        "mesh_pattern": settings.mesh_pattern,
        "load_discretization": settings.load_discretization,
        "nominal_spec_nx": int(problem.initial_mesh.nx),
        "nominal_spec_ny": int(problem.initial_mesh.ny),
        "nominal_spec_triangles": int(problem.initial_mesh.num_triangles),
        "elements": int(mesh.num_elems),
        "nodes": int(mesh.num_nodes),
    }
    row.update(mesh.seed_metadata)
    seed_grid_differs = (
        int(row.get("seed_grid_nx", problem.initial_mesh.nx)) != int(problem.initial_mesh.nx)
        or int(row.get("seed_grid_ny", problem.initial_mesh.ny)) != int(problem.initial_mesh.ny)
    )
    row["seed_grid_differs_from_nominal_spec"] = bool(seed_grid_differs)
    row["seed_note"] = ""
    if problem.name == "example_3" and bool(seed_grid_differs):
        row["seed_note"] = (
            "Example 3 uses the notch-aligned L-shape block decomposition; "
            "this differs from the nominal 16x16 MeshSpec label used in older audit runs."
        )
    row.update(_load_support_stats(mesh, problem, "exact"))
    row.update(_load_support_stats(mesh, problem, "facet_midpoint"))
    mode_prefix = settings.load_discretization
    row["run_loaded_length"] = row[f"{mode_prefix}_loaded_length"]
    row["run_total_Fx"] = row[f"{mode_prefix}_total_Fx"]
    row["run_total_Fy"] = row[f"{mode_prefix}_total_Fy"]
    return row


def _log_seed_mesh_diagnostics(row: dict[str, object]) -> None:
    lshape_detail = ""
    if "seed_bottom_rows" in row:
        lshape_detail = (
            f", lshape_cols={int(row['seed_left_cols'])}+{int(row['seed_right_cols'])}, "
            f"lshape_rows={int(row['seed_bottom_rows'])}+{int(row['seed_top_rows'])}"
        )
    _log_progress(
        f"{row['problem']}: seed mesh "
        f"pattern={row['mesh_pattern']}, elements={int(row['elements'])}, nodes={int(row['nodes'])}, "
        f"grid={int(row.get('seed_grid_nx', 0))}x{int(row.get('seed_grid_ny', 0))}, "
        f"hx={_format_float_range(row.get('seed_hx_min', np.nan), row.get('seed_hx_max', np.nan))}, "
        f"hy={_format_float_range(row.get('seed_hy_min', np.nan), row.get('seed_hy_max', np.nan))}, "
        f"exact_Fy={float(row['exact_total_Fy']):.6g}, "
        f"facet_midpoint_Fy={float(row['facet_midpoint_total_Fy']):.6g}, "
        f"run_Fy={float(row['run_total_Fy']):.6g}"
        f"{lshape_detail}"
    )
    note = str(row.get("seed_note", "")).strip()
    if note:
        _log_progress(f"{row['problem']}: seed note: {note}")


def _gq_breakdown_fields(mesh: TriMesh, rho: np.ndarray) -> dict[str, float]:
    breakdown = decompose_gq_by_density(mesh, rho)
    total = float(breakdown.get("total", 0.0))
    fields: dict[str, float] = {"gq_breakdown_total": total}
    for key in ("interface", "intermediate", "bulk_solid", "bulk_void", "mixed"):
        value = float(breakdown.get(key, 0.0))
        fields[f"gq_{key}"] = value
        fields[f"gq_{key}_fraction"] = value / total if total > 1e-30 else np.nan
    return fields


def _default_problem_output_dir(problem_name: str) -> str:
    return os.path.join(DEFAULT_OUTPUT_ROOT, str(problem_name))


def _remove_file(path: str) -> None:
    if os.path.isfile(path):
        os.remove(path)


def _purge_problem_outputs(output_dir: str) -> None:
    """Remove per-problem outputs produced by this or any older revision."""

    for name in PROBLEM_CSV_FILE_NAMES + LEGACY_PROBLEM_CSV_FILE_NAMES:
        _remove_file(os.path.join(output_dir, name))
    for name in PROBLEM_FIGURE_FILE_NAMES + LEGACY_PROBLEM_FIGURE_FILE_NAMES:
        _remove_file(os.path.join(output_dir, name))
    for name in LEGACY_PROBLEM_OUTPUT_DIRS:
        legacy_dir = os.path.join(output_dir, name)
        if os.path.isdir(legacy_dir):
            shutil.rmtree(legacy_dir)


def _write_csv(path: str, rows: list[dict]) -> None:
    """Write rows to CSV; the column set is the union of keys across rows.

    Missing keys in any individual row are written as empty cells. This lets
    the merged iteration-history CSVs decorate only the last iteration of
    each outer loop with loop-level aggregates (``gC``/``gq``/``Dk``/...)
    without populating those columns on interior rows.
    """

    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _iso_timestamp() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _start_timing_phase(
    timing_rows: list[dict],
    timing_path: str,
    *,
    example: str,
    phase: str,
) -> tuple[int, float]:
    timing_rows.append(
        {
            "example": str(example),
            "phase": str(phase),
            "status": "started",
            "started_at": _iso_timestamp(),
            "ended_at": "",
            "wall_seconds": np.nan,
            "iterations": np.nan,
            "cost_index": np.nan,
            "final_elements": np.nan,
            "loop_count": np.nan,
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
) -> None:
    row = timing_rows[int(row_idx)]
    row["status"] = str(status)
    row["ended_at"] = _iso_timestamp()
    row["wall_seconds"] = float(time.perf_counter() - float(start_perf))
    row["iterations"] = np.nan if iterations is None else int(iterations)
    row["cost_index"] = np.nan if cost_index is None else float(cost_index)
    row["final_elements"] = np.nan if final_elements is None else int(final_elements)
    row["loop_count"] = np.nan if loop_count is None else int(loop_count)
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


def _paper_fixed_row(problem: AtoptProblem, final_elements: int) -> PaperTableRow | None:
    for row in problem.paper_table_rows:
        if row.grid.lower() == "fixed" and int(row.final_elements) == int(final_elements):
            return row
    return None


def _adaptive_report_index(problem: AtoptProblem, adaptive_summary: list[dict]) -> int:
    """Return the loop index used to populate the adaptive row of summary.csv.

    If the run produced more loops than the paper reports, we report against
    the paper-horizon loop to keep the comparison apples-to-apples; otherwise
    we report against the final executed loop.
    """

    if not adaptive_summary:
        raise ValueError("Adaptive summary is empty.")
    final_idx = len(adaptive_summary) - 1
    paper_idx = len(problem.paper_adaptive_mesh_sequence) - 1
    if final_idx > paper_idx >= 0:
        return paper_idx
    return final_idx


def _build_summary_rows(
    problem: AtoptProblem,
    adaptive_loops: list[OptimizationResult],
    adaptive_summary: list[dict],
    fixed_summary: list[dict],
) -> list[dict]:
    paper_adaptive_row = next(
        (row for row in problem.paper_table_rows if row.grid.lower() == "adaptive"),
        None,
    )
    report_idx = _adaptive_report_index(problem, adaptive_summary)
    report_loop = adaptive_loops[report_idx]
    report_row = adaptive_summary[report_idx]
    rows: list[dict] = [
        {
            "example": problem.name,
            "grid": "Adaptive",
            "loops_completed": int(len(adaptive_summary)),
            "paper_elements_display": (
                paper_adaptive_row.elements_display if paper_adaptive_row is not None else ""
            ),
            "elements_display": _format_elements_display(
                adaptive_loops[0].mesh.num_elems, report_loop.mesh.num_elems
            ),
            "initial_elements": int(adaptive_loops[0].mesh.num_elems),
            "final_elements": int(report_loop.mesh.num_elems),
            "paper_initial_elements": (
                int(paper_adaptive_row.initial_elements)
                if paper_adaptive_row is not None
                else np.nan
            ),
            "paper_final_elements": (
                int(paper_adaptive_row.final_elements)
                if paper_adaptive_row is not None
                else np.nan
            ),
            "iterations": int(
                sum(int(row["iterations"]) for row in adaptive_summary[: report_idx + 1])
            ),
            "optimizer_converged": bool(report_row["optimizer_converged"]),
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
            "paper_cost_index": (
                float(paper_adaptive_row.cost_index) if paper_adaptive_row is not None else np.nan
            ),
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
        "loops_completed": 1,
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
    penal = float(settings.penal)
    filter_radius = _effective_filter_radius(problem, settings)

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
            load_discretization=settings.load_discretization,
        )
        dc_filtered = filter_sensitivities(
            mesh,
            rho,
            state.sensitivities,
            filter_radius,
            areas,
            rho_min=settings.rho_min,
        )
        rho_new, mma_state = mma_update(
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
        load_discretization=settings.load_discretization,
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
    num = float(
        np.sum(areas * np.abs(np.asarray(rho, dtype=float) - np.asarray(projected_prev, dtype=float)))
    )
    den = max(float(np.sum(areas)), 1e-14)
    return num, den, num / den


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
) -> np.ndarray:
    return np.asarray(mark_geom | mark_comp_major | mark_comp_peak, dtype=bool)


def _refinement_level_histogram(mesh: TriMesh) -> str:
    levels = [int(v) for v in mesh.tri_level.values()]
    if not levels:
        return ""
    vals, counts = np.unique(np.asarray(levels, dtype=np.int64), return_counts=True)
    return ";".join(f"{int(level)}:{int(count)}" for level, count in zip(vals, counts))


def _adapt_mesh(
    mesh: TriMesh,
    rho: np.ndarray,
    refine_mark: np.ndarray,
    settings: AtoptSettings,
) -> tuple[TriMesh, np.ndarray, bool, dict[str, float | int | bool | str]]:
    refine_mark = np.asarray(refine_mark, dtype=bool).reshape(-1)

    refined_mesh, refine_sources = refine_marked_triangles(
        mesh,
        np.flatnonzero(refine_mark),
        return_elem_sources=True,
    )
    refined_rho = map_field_by_sources(np.asarray(rho, dtype=float), refine_sources)
    elements_after_refine_stage1 = int(refined_mesh.num_elems)
    elements_added_stage1 = int(refined_mesh.num_elems - mesh.num_elems)
    closure_added_stage1 = max(elements_added_stage1 - int(np.sum(refine_mark)), 0)
    # Restore a second refinement depth step so marked regions receive the same
    # extra local resolution as the stronger baseline backend.
    refine_stage2 = np.asarray(
        [
            any(bool(refine_mark[int(src_idx)]) for src_idx in src)
            for src in refine_sources
        ],
        dtype=bool,
    )
    if np.any(refine_stage2):
        refined_mesh, refine_sources_stage2 = refine_marked_triangles(
            refined_mesh,
            np.flatnonzero(refine_stage2),
            return_elem_sources=True,
        )
        refined_rho = map_field_by_sources(refined_rho, refine_sources_stage2)
    elements_after_refine_stage2 = int(refined_mesh.num_elems)
    elements_added_stage2 = int(elements_after_refine_stage2 - elements_after_refine_stage1)
    closure_added_stage2 = max(elements_added_stage2 - int(np.sum(refine_stage2)), 0)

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

    stats = {
        "refine_union_count": int(np.sum(refine_mark)),
        "refine_stage2_count": int(np.sum(refine_stage2)),
        "elements_after_refine_stage1": elements_after_refine_stage1,
        "elements_after_refine_stage2": elements_after_refine_stage2,
        "elements_after_refine": int(refined_mesh.num_elems),
        "coarsen_mark_count": int(np.sum(coarsen_mark)),
        "elements_after_coarsen": int(adapted_mesh.num_elems),
        "elements_added_by_refine_stage1": elements_added_stage1,
        "elements_added_by_refine_stage2": elements_added_stage2,
        "elements_added_by_refine": int(refined_mesh.num_elems - mesh.num_elems),
        "closure_added_stage1": int(closure_added_stage1),
        "closure_added_stage2": int(closure_added_stage2),
        "closure_added_total": int(closure_added_stage1 + closure_added_stage2),
        "elements_removed_by_coarsen": int(refined_mesh.num_elems - adapted_mesh.num_elems),
        "coarsen_undo_count": int(refined_mesh.num_elems - adapted_mesh.num_elems),
        "net_elements_added": int(adapted_mesh.num_elems - mesh.num_elems),
        "max_refinement_level": int(max(adapted_mesh.tri_level.values(), default=0)),
        "refinement_level_histogram": _refinement_level_histogram(adapted_mesh),
    }

    return (
        adapted_mesh,
        np.asarray(rho_seed, dtype=float),
        not _same_mesh(mesh, adapted_mesh),
        stats,
    )


def _adaptive_loop(
    problem: AtoptProblem,
    settings: AtoptSettings,
    variant: str = "full",
) -> tuple[
    OptimizationResult,
    list[OptimizationResult],
    list[dict],
    list[dict],
]:
    """Run the outer OPT -> ESTIMATE -> MARK -> REFINE -> COARSEN loop.

    Returns ``(final_result, loop_results, loop_summaries, iter_rows)``. The
    ``loop_summaries`` list is kept only in memory for summary.csv; the merged
    iteration-history ``iter_rows`` is what the CSV writer consumes. The last
    iteration row of each outer loop is decorated with loop-level aggregates
    (``gC``, ``gq``, ``Dk``, cost indices, paper reference, terminal optimizer
    status) via sparse population.
    """

    variant_key = str(variant).strip().lower()
    if variant_key not in {"full", "gq_only"}:
        raise ValueError(f"Unknown adaptive variant '{variant}'.")
    variant_label = "adaptive" if variant_key == "full" else "gq-only"
    mesh = generate_problem_mesh(problem, problem.initial_mesh, mesh_pattern=settings.mesh_pattern)
    rho_seed: np.ndarray | None = None
    prev_projected: np.ndarray | None = None
    loop_summaries: list[dict] = []
    iter_rows: list[dict] = []
    loop_results: list[OptimizationResult] = []
    cost_index = 0.0
    final_result: OptimizationResult | None = None

    for loop_idx in range(int(settings.max_adaptive_loops)):
        loop_id = loop_idx + 1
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

        gC_T, gq_T = estimate_errors(
            mesh,
            result.rho,
            result.state.stresses,
            problem,
            load_discretization=settings.load_discretization,
        )
        gq_breakdown = _gq_breakdown_fields(mesh, result.rho)
        if prev_projected is None:
            Dk = np.nan
        else:
            _, _, Dk = _design_difference_components(mesh, result.rho, prev_projected)

        cost_increment = float(mesh.num_elems * result.iterations)
        cost_index += cost_increment
        paper_target = (
            int(problem.paper_adaptive_mesh_sequence[loop_idx])
            if loop_idx < len(problem.paper_adaptive_mesh_sequence)
            else None
        )
        elements_delta_to_paper = (
            int(mesh.num_elems) - int(paper_target) if paper_target is not None else np.nan
        )

        _log_progress(
            f"{problem.name} [{variant_label}] loop {loop_id} complete: "
            f"iterations={int(result.iterations)}, status={result.termination_reason}, "
            f"max_change={result.final_max_density_change:.3e}, Dk={_format_progress_value(Dk)}, "
            f"gC={float(np.sum(gC_T)):.4e}, gq={float(np.sum(gq_T)):.4e}, "
            f"cost_index_total={cost_index:.4e}"
        )

        # Merge this loop's iteration history into the shared iter_rows stream,
        # decorating only the terminal row of the loop with loop-level fields.
        loop_iter_rows: list[dict] = []
        for row in result.history:
            out_row = dict(row)
            out_row["global_iteration"] = len(iter_rows) + len(loop_iter_rows) + 1
            loop_iter_rows.append(out_row)
        if loop_iter_rows:
            loop_iter_rows[-1].update(
                {
                    "gC": float(np.sum(gC_T)),
                    "gq": float(np.sum(gq_T)),
                    "Dk": float(Dk) if np.isfinite(Dk) else np.nan,
                    "cost_index_increment": cost_increment,
                    "cost_index_total": float(cost_index),
                    "paper_target_elements": (
                        int(paper_target) if paper_target is not None else np.nan
                    ),
                    "elements_delta_to_paper": elements_delta_to_paper,
                    "optimizer_converged": bool(result.converged),
                    "optimizer_status": str(result.termination_reason),
                    **gq_breakdown,
                }
            )
        iter_rows.extend(loop_iter_rows)

        loop_summaries.append(
            {
                "loop": int(loop_id),
                "elements": int(mesh.num_elems),
                "paper_target_elements": (
                    int(paper_target) if paper_target is not None else np.nan
                ),
                "elements_delta_to_paper": elements_delta_to_paper,
                "iterations": int(result.iterations),
                "optimizer_converged": bool(result.converged),
                "optimizer_status": str(result.termination_reason),
                "final_max_density_change": float(result.final_max_density_change),
                "compliance": float(result.state.compliance),
                "gC": float(np.sum(gC_T)),
                "gq": float(np.sum(gq_T)),
                "Dk": float(Dk) if np.isfinite(Dk) else np.nan,
                "cost_index_increment": cost_increment,
                "cost_index_total": float(cost_index),
                **gq_breakdown,
            }
        )
        mark_geom = mark_refinement(gq_T, settings.hr0)
        if variant_key == "full":
            mark_comp_major = mark_refinement(gC_T, settings.hr1)
            # Paper-faithful structural ablation: a literal second MARKref call
            # on the same compliance indicator field.
            mark_comp_peak = mark_refinement(gC_T, settings.hr2)
        else:
            mark_comp_major = np.zeros(mesh.num_elems, dtype=bool)
            mark_comp_peak = np.zeros(mesh.num_elems, dtype=bool)
        refine_union = _build_refine_mark(mark_geom, mark_comp_major, mark_comp_peak)
        mark_stats = {
            "Hr0_mark_count": int(np.sum(mark_geom)),
            "Hr1_mark_count": int(np.sum(mark_comp_major)),
            "Hr2_mark_count": int(np.sum(mark_comp_peak)),
            "union_mark_count": int(np.sum(refine_union)),
        }
        loop_summaries[-1].update(mark_stats)
        if loop_iter_rows:
            for key, value in mark_stats.items():
                iter_rows[-1][key] = value

        final_result = result

        if not bool(result.converged):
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
            _log_progress(
                f"{problem.name} [{variant_label}] stopping after loop {loop_id}: "
                f"Dk={float(Dk):.4e} < adaptive_tol={float(settings.adaptive_tol):.4e}"
            )
            break
        if loop_idx + 1 >= int(settings.max_adaptive_loops):
            _log_progress(
                f"{problem.name} [{variant_label}] stopping after loop {loop_id}: "
                f"reached max_adaptive_loops={int(settings.max_adaptive_loops)}"
            )
            break

        new_mesh, rho_seed_next, changed, adapt_stats = _adapt_mesh(
            mesh,
            result.rho,
            refine_union,
            settings,
        )
        _log_progress(
            f"{problem.name} [{variant_label}] mesh update after loop {loop_id}: "
            f"refine_union={int(adapt_stats['refine_union_count'])}, "
            f"after_refine={int(adapt_stats['elements_after_refine'])}, "
            f"coarsen_mark={int(adapt_stats['coarsen_mark_count'])}, "
            f"after_coarsen={int(adapt_stats['elements_after_coarsen'])}, "
            f"changed={bool(changed)}"
        )
        loop_summaries[-1].update(adapt_stats)
        if loop_iter_rows:
            for key, value in adapt_stats.items():
                iter_rows[-1][key] = value
        if not changed:
            _log_progress(
                f"{problem.name} [{variant_label}] stopping after loop {loop_id}: mesh unchanged"
            )
            break

        prev_projected = rho_seed_next.copy()
        rho_seed = rho_seed_next
        mesh = new_mesh

    if final_result is None:
        raise RuntimeError("Adaptive run produced no optimization result.")

    return final_result, loop_results, loop_summaries, iter_rows


def _run_fixed_case(
    problem: AtoptProblem,
    settings: AtoptSettings,
    spec,
    *,
    fixed_idx: int,
) -> tuple[OptimizationResult, dict, list[dict]]:
    mesh = generate_problem_mesh(problem, spec, mesh_pattern=settings.mesh_pattern)
    result = _optimize_density(
        mesh,
        problem,
        settings,
        rho_init=None,
        loop_idx=fixed_idx,
        progress_label=f"{problem.name} [fixed {spec.display_name}]",
    )
    gC_T, gq_T = estimate_errors(
        mesh,
        result.rho,
        result.state.stresses,
        problem,
        load_discretization=settings.load_discretization,
    )
    gq_breakdown = _gq_breakdown_fields(mesh, result.rho)
    paper_row = _paper_fixed_row(problem, int(spec.display_name))
    cost_index_total = float(mesh.num_elems * result.iterations)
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
        "cost_index_total": cost_index_total,
        "paper_cost_index": float(paper_row.cost_index) if paper_row is not None else np.nan,
        "cost_index_ratio_to_paper": _ratio_to_paper(
            cost_index_total,
            None if paper_row is None else paper_row.cost_index,
        ),
        **gq_breakdown,
    }
    iter_rows: list[dict] = []
    for row in result.history:
        out_row = dict(row)
        out_row["paper_target_elements"] = spec.display_name
        iter_rows.append(out_row)
    # Mirror the adaptive/gq-only CSV layout: decorate only the terminal
    # iteration of each fixed baseline with the baseline-level aggregates.
    if iter_rows:
        iter_rows[-1].update(
            {
                "gC": float(np.sum(gC_T)),
                "gq": float(np.sum(gq_T)),
                "cost_index_total": cost_index_total,
                "optimizer_converged": bool(result.converged),
                "optimizer_status": str(result.termination_reason),
                **gq_breakdown,
            }
        )
    return result, summary_row, iter_rows


def _run_fixed_phases(
    problem: AtoptProblem,
    settings: AtoptSettings,
    output_dir: str,
    timing_rows: list[dict],
    timing_path: str,
) -> tuple[list[OptimizationResult], list[dict], list[dict]]:
    fixed_results: list[OptimizationResult] = []
    fixed_summary: list[dict] = []
    fixed_history: list[dict] = []
    fixed_history_path = os.path.join(output_dir, "fixed_iteration_history.csv")
    for fixed_idx, spec in enumerate(problem.fixed_meshes, start=1):
        _log_progress(f"{problem.name}: starting fixed baseline {spec.display_name}")
        fixed_phase_idx, fixed_phase_start = _start_timing_phase(
            timing_rows,
            timing_path,
            example=problem.name,
            phase=f"fixed_{spec.display_name}",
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
        _write_csv(fixed_history_path, fixed_history)
        _finish_timing_phase(
            timing_rows,
            timing_path,
            fixed_phase_idx,
            fixed_phase_start,
            iterations=int(fixed_row["iterations"]),
            cost_index=float(fixed_row["cost_index_total"]),
            final_elements=int(fixed_row["elements"]),
            loop_count=1,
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
    skip_fixed: bool = False,
) -> dict[str, object]:
    """Run one ATOPT example and export the compact benchmark outputs."""

    settings = settings or AtoptSettings()
    problem = make_problem(problem_name)
    _log_progress(
        f"Starting benchmark for {problem.name} "
        f"(skip_fixed={bool(skip_fixed)}, mesh_pattern={settings.mesh_pattern}, "
        f"load_discretization={settings.load_discretization})"
    )
    if output_dir is None:
        output_dir = _default_problem_output_dir(problem.name)
    output_dir = _ensure_dir(output_dir)
    _purge_problem_outputs(output_dir)
    seed_diagnostics = _seed_mesh_diagnostics(problem, settings)
    _write_csv(os.path.join(output_dir, "mesh_seed_diagnostics.csv"), [seed_diagnostics])
    _log_seed_mesh_diagnostics(seed_diagnostics)
    plot_problem_setup(problem, os.path.join(output_dir, "problem_setup.png"))
    timing_path = os.path.join(output_dir, TIMING_CSV_NAME)
    timing_rows: list[dict] = []
    total_idx, total_start = _start_timing_phase(
        timing_rows,
        timing_path,
        example=problem.name,
        phase="total",
    )

    adaptive_idx, adaptive_start = _start_timing_phase(
        timing_rows,
        timing_path,
        example=problem.name,
        phase="adaptive",
    )
    _log_progress(f"{problem.name}: starting adaptive ATOPT phase")
    (
        adaptive_final,
        adaptive_loops,
        adaptive_summary,
        adaptive_history,
    ) = _adaptive_loop(problem, settings, variant="full")
    _write_csv(os.path.join(output_dir, "adaptive_iteration_history.csv"), adaptive_history)
    adaptive_report_idx = _adaptive_report_index(problem, adaptive_summary)
    adaptive_report = adaptive_loops[adaptive_report_idx]
    if adaptive_report_idx != len(adaptive_loops) - 1:
        _log_progress(
            f"{problem.name}: reporting adaptive outputs on paper-horizon loop "
            f"{adaptive_report_idx + 1}/{len(adaptive_loops)} "
            f"({adaptive_report.mesh.num_elems} elements); "
            f"actual final loop has {adaptive_final.mesh.num_elems} elements"
        )
    plot_adaptive_sequence(
        [item.mesh for item in adaptive_loops],
        [item.rho for item in adaptive_loops],
        settings.rho_min,
        os.path.join(output_dir, "adaptive_sequence.png"),
    )
    plot_final_mesh(adaptive_report.mesh, os.path.join(output_dir, "adaptive_final_mesh.png"))
    _finish_timing_phase(
        timing_rows,
        timing_path,
        adaptive_idx,
        adaptive_start,
        iterations=sum(int(row["iterations"]) for row in adaptive_summary),
        cost_index=float(adaptive_summary[-1]["cost_index_total"]),
        final_elements=int(adaptive_final.mesh.num_elems),
        loop_count=len(adaptive_summary),
    )
    _log_progress(
        f"{problem.name}: adaptive ATOPT phase finished with {len(adaptive_summary)} loops, "
        f"final_elements={int(adaptive_final.mesh.num_elems)}"
    )

    gq_idx, gq_start = _start_timing_phase(
        timing_rows,
        timing_path,
        example=problem.name,
        phase="gq_only",
    )
    _log_progress(f"{problem.name}: starting gq-only adaptive phase")
    (
        gq_only_final,
        gq_only_loops,
        gq_only_summary,
        gq_only_history,
    ) = _adaptive_loop(problem, settings, variant="gq_only")
    _write_csv(os.path.join(output_dir, "gq_only_iteration_history.csv"), gq_only_history)
    _finish_timing_phase(
        timing_rows,
        timing_path,
        gq_idx,
        gq_start,
        iterations=sum(int(row["iterations"]) for row in gq_only_summary),
        cost_index=float(gq_only_summary[-1]["cost_index_total"]),
        final_elements=int(gq_only_final.mesh.num_elems),
        loop_count=len(gq_only_summary),
    )
    _log_progress(
        f"{problem.name}: gq-only phase finished with {len(gq_only_summary)} loops, "
        f"final_elements={int(gq_only_final.mesh.num_elems)}"
    )

    fixed_results: list[OptimizationResult] = []
    fixed_summary: list[dict] = []
    fixed_history: list[dict] = []
    if not skip_fixed:
        fixed_results, fixed_summary, fixed_history = _run_fixed_phases(
            problem,
            settings,
            output_dir,
            timing_rows,
            timing_path,
        )
    else:
        _log_progress(f"{problem.name}: skipping fixed-grid baselines")

    plot_compliance_history(
        adaptive_history,
        gq_only_history,
        fixed_history,
        os.path.join(output_dir, "compliance_history.png"),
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
    _finish_timing_phase(
        timing_rows,
        timing_path,
        total_idx,
        total_start,
        iterations=total_iterations,
        cost_index=total_cost_index,
        loop_count=(len(adaptive_summary) + len(gq_only_summary) + len(fixed_summary)),
    )
    _log_progress(
        f"Finished benchmark for {problem.name}: total_iterations={total_iterations}, "
        f"total_cost_index={total_cost_index:.4e}"
    )

    return {
        "problem": problem,
        "settings": settings,
        "adaptive": adaptive_final,
        "adaptive_report": adaptive_report,
        "adaptive_report_idx": adaptive_report_idx,
        "adaptive_loops": adaptive_loops,
        "adaptive_summary": adaptive_summary,
        "gq_only": gq_only_final,
        "gq_only_loops": gq_only_loops,
        "gq_only_summary": gq_only_summary,
        "fixed_results": fixed_results,
        "fixed_summary": fixed_summary,
        "summary": summary_rows,
        "timing": timing_rows,
        "output_dir": output_dir,
        "skip_fixed": bool(skip_fixed),
    }


def run_article_examples(
    settings: AtoptSettings | None = None,
    output_root: str = DEFAULT_OUTPUT_ROOT,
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
        f"Starting article_examples batch (skip_fixed_for={sorted(skip_fixed_set)})"
    )
    for problem_name in available_problem_names():
        result = run_benchmark(
            problem_name,
            settings=settings,
            output_dir=os.path.join(output_root, problem_name),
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
        "skip_fixed_for": tuple(skip_fixed_for),
    }
