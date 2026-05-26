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
    max_panels: int = 4,
) -> None:
    n = len(loop_meshes)
    if n == 0:
        raise ValueError("Adaptive sequence plot requires at least one loop.")
    panel_count = min(int(max_panels), n)
    raw_indices = np.rint(np.linspace(0, n - 1, num=panel_count)).astype(int)
    panel_indices: list[int] = []
    for idx in raw_indices.tolist():
        if idx not in panel_indices:
            panel_indices.append(int(idx))
    if len(panel_indices) < panel_count:
        for idx in range(n):
            if idx not in panel_indices:
                panel_indices.append(idx)
            if len(panel_indices) >= panel_count:
                break
    panel_indices = sorted(panel_indices[:panel_count])
    n_display = len(panel_indices)
    ncols = 2
    nrows = math.ceil(n_display / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.4, 3.8 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_arr):
        if idx >= n_display:
            ax.remove()
            continue
        loop_idx = panel_indices[idx]
        _draw_density(ax, loop_meshes[loop_idx], loop_densities[loop_idx], rho_min)
        ax.set_title(f"Loop {loop_idx + 1}", fontsize=11)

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


def plot_compliance_history(
    compliance: list[float],
    mesh_change_steps: list[int],
    file_name: str,
    dpi: int = 220,
) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = np.arange(1, len(compliance) + 1, dtype=int)
    y = np.asarray(compliance, dtype=float)
    ax.plot(x, y, color="0.35", lw=1.5)
    for step in mesh_change_steps:
        ax.axvline(int(step), color="black", lw=0.9, ls="--", alpha=0.55)
        if 1 <= int(step) <= len(y):
            ax.plot([int(step)], [y[int(step) - 1]], "ko", ms=4)
    ax.set_xlabel("number of iterations")
    ax.set_ylabel("Compliance")
    ax.grid(True, alpha=0.25)
    fig.tight_layout(pad=0.3)
    fig.savefig(file_name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(
    adaptive_mesh: TriMesh,
    adaptive_rho: np.ndarray,
    fixed_runs: list[tuple[str, TriMesh, np.ndarray]],
    rho_min: float,
    file_name: str,
    dpi: int = 220,
) -> None:
    panels = [("Adaptive", adaptive_mesh, adaptive_rho)] + fixed_runs
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, (title, mesh, rho) in zip(axes_arr, panels):
        _draw_density(ax, mesh, rho, rho_min)
        ax.set_title(title, fontsize=11)

    fig.tight_layout(pad=0.4)
    fig.savefig(file_name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
