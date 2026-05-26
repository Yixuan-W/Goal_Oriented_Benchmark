"""Paper-style figures for the ATOPT benchmark."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from .mesh import TriMesh
from .problems.base import AtoptProblem


def _density_collection(mesh: TriMesh, rho: np.ndarray, rho_min: float) -> PolyCollection:
    polys = [mesh.nodes[el] for el in mesh.elems]
    return PolyCollection(
        polys,
        array=np.clip(np.asarray(rho, dtype=float), rho_min, 1.0),
        cmap="gray_r",
        edgecolors="0.35",
        linewidths=0.25,
    )


def _draw_density(ax, mesh: TriMesh, rho: np.ndarray, rho_min: float) -> None:
    coll = _density_collection(mesh, rho, rho_min)
    ax.add_collection(coll)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()


def plot_problem_setup(problem: AtoptProblem, file_name: str, dpi: int = 220) -> None:
    """Render the problem domain with supports, load, and labelled dimensions."""

    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    poly = np.asarray(problem.polygon, dtype=float)

    ax.plot(
        np.r_[poly[:, 0], poly[0, 0]],
        np.r_[poly[:, 1], poly[0, 1]],
        color="0.35",
        lw=2.0,
    )

    for seg in problem.clamp_segments:
        p0 = np.asarray(seg.start, dtype=float)
        p1 = np.asarray(seg.end, dtype=float)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="0.25", lw=3.0)
        vec = p1 - p0
        length = max(float(np.linalg.norm(vec)), 1e-12)
        tangent = vec / length
        normal = np.array([-tangent[1], tangent[0]], dtype=float)
        for t in np.linspace(0.0, 1.0, 12):
            pt = (1.0 - t) * p0 + t * p1
            tick_a = pt - 0.06 * normal
            tick_b = pt + 0.06 * normal - 0.06 * tangent
            ax.plot([tick_a[0], tick_b[0]], [tick_a[1], tick_b[1]], color="0.45", lw=1.0)

    ls = np.asarray(problem.load_segment.start, dtype=float)
    le = np.asarray(problem.load_segment.end, dtype=float)
    load_mid = 0.5 * (ls + le)
    ax.plot([ls[0], le[0]], [ls[1], le[1]], color="0.2", lw=4.0)
    for dy in np.linspace(ls[1], le[1], 3):
        ax.annotate(
            "",
            xy=(load_mid[0] + 0.13, dy),
            xytext=(load_mid[0] + 0.13, dy + 0.16),
            arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.4),
        )
    ax.text(load_mid[0] + 0.24, load_mid[1] + 0.02, "F=1·l", fontsize=10, color="0.2")
    ax.text(load_mid[0] - 0.10, load_mid[1] - 0.14, "l=1/8", fontsize=10, color="0.2")

    for dim in problem.setup_dimensions:
        s = np.asarray(dim.start, dtype=float)
        e = np.asarray(dim.end, dtype=float)
        off = np.asarray(dim.offset, dtype=float)
        ts = s + off
        te = e + off
        ax.annotate(
            "",
            xy=tuple(ts),
            xytext=tuple(te),
            arrowprops=dict(arrowstyle="<->", color="0.4", lw=1.0),
        )
        mid = 0.5 * (ts + te) + np.asarray(dim.text_offset, dtype=float)
        ax.text(mid[0], mid[1], dim.label, fontsize=10, color="0.3", ha="center", va="center")

    xmin = min(poly[:, 0]) - 0.35
    xmax = max(poly[:, 0]) + 0.45
    ymin = min(poly[:, 1]) - 0.35
    ymax = max(poly[:, 1]) + 0.35
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    fig.savefig(file_name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_adaptive_sequence(
    loop_meshes: list[TriMesh],
    loop_densities: list[np.ndarray],
    rho_min: float,
    file_name: str,
    dpi: int = 220,
) -> None:
    n = len(loop_meshes)
    if n == 0:
        raise ValueError("Adaptive sequence plot requires at least one loop.")
    ncols = 2
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.4, 3.8 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_arr):
        if idx >= n:
            ax.remove()
            continue
        _draw_density(ax, loop_meshes[idx], loop_densities[idx], rho_min)
        ax.set_title(f"Loop {idx + 1}", fontsize=11)

    fig.tight_layout(pad=0.5)
    fig.savefig(file_name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_final_mesh(mesh: TriMesh, file_name: str, dpi: int = 220) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    coll = PolyCollection(
        [mesh.nodes[el] for el in mesh.elems],
        facecolors="white",
        edgecolors="0.25",
        linewidths=0.25,
    )
    ax.add_collection(coll)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    fig.savefig(file_name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_compliance_series(ax, rows: list[dict], label: str, *, cumulative: bool, **kwargs) -> None:
    x_vals: list[float] = []
    y_vals: list[float] = []
    for idx, row in enumerate(rows, start=1):
        compliance = row.get("compliance")
        if compliance in (None, ""):
            continue
        y = float(compliance)
        if not np.isfinite(y):
            continue
        if cumulative:
            x_raw = row.get("global_iteration", idx)
        else:
            x_raw = row.get("iteration", idx)
        x = float(x_raw)
        if not np.isfinite(x):
            continue
        x_vals.append(x)
        y_vals.append(y)

    if x_vals:
        ax.plot(x_vals, y_vals, label=label, **kwargs)


def plot_compliance_history(
    adaptive_history: list[dict],
    gq_only_history: list[dict],
    fixed_history: list[dict],
    file_name: str,
    dpi: int = 220,
) -> None:
    """Plot compliance histories from the exported iteration-history rows."""

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _plot_compliance_series(
        ax,
        adaptive_history,
        "ATOPT",
        cumulative=True,
        color="0.1",
        linewidth=1.7,
    )
    _plot_compliance_series(
        ax,
        gq_only_history,
        "gq only",
        cumulative=True,
        color="0.4",
        linewidth=1.4,
    )

    fixed_targets: list[str] = []
    seen_targets: set[str] = set()
    for row in fixed_history:
        target = row.get("paper_target_elements")
        if target in (None, ""):
            continue
        target_key = str(target)
        if target_key in seen_targets:
            continue
        seen_targets.add(target_key)
        fixed_targets.append(target_key)

    for target in fixed_targets:
        target_rows = [
            row for row in fixed_history if str(row.get("paper_target_elements")) == target
        ]
        _plot_compliance_series(
            ax,
            target_rows,
            f"fixed {target}",
            cumulative=False,
            linewidth=1.0,
            linestyle="--",
            alpha=0.75,
        )

    ax.set_xlabel("Optimizer iteration")
    ax.set_ylabel("Compliance")
    ax.grid(True, color="0.88", linewidth=0.7)
    ax.legend(loc="best", frameon=False, fontsize=9)
    fig.tight_layout(pad=0.4)
    fig.savefig(file_name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(
    adaptive_mesh: TriMesh,
    adaptive_rho: np.ndarray,
    fixed_runs: list[tuple[str, TriMesh, np.ndarray]],
    rho_min: float,
    file_name: str,
    dpi: int = 220,
    reference_title: str = "Adaptive",
) -> None:
    panels = [(reference_title, adaptive_mesh, adaptive_rho)] + fixed_runs
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, (title, mesh, rho) in zip(axes_arr, panels):
        _draw_density(ax, mesh, rho, rho_min)
        ax.set_title(title, fontsize=11)

    fig.tight_layout(pad=0.4)
    fig.savefig(file_name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
