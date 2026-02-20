"""Plotting utilities."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
import math
from PIL import Image


def _mesh_polygons(mesh) -> list[np.ndarray]:
    nodes = mesh.nodes
    return [nodes[el] for el in mesh.elems]


def _convert_stress_units(stress: np.ndarray, stress_unit: str) -> np.ndarray:
    stress = np.asarray(stress, dtype=float)
    if stress_unit == "MPa":
        return stress / 1e6
    if stress_unit == "kPa":
        return stress / 1e3
    return stress


def compute_stress_limits(
    stress_list,
    stress_unit: str = "MPa",
    lower_percentile=None,
    upper_percentile=None,
):
    """
    Compute global stress color limits for consistent step-to-step comparison.
    """
    if not stress_list:
        return (0.0, 1.0)

    flat = np.concatenate([np.asarray(s).ravel() for s in stress_list])
    flat = _convert_stress_units(flat, stress_unit)
    if flat.size == 0:
        return (0.0, 1.0)

    if lower_percentile is None:
        vmin = float(np.min(flat))
    else:
        vmin = float(np.percentile(flat, lower_percentile))

    if upper_percentile is None:
        vmax = float(np.max(flat))
    else:
        vmax = float(np.percentile(flat, upper_percentile))

    if not np.isfinite(vmin):
        vmin = 0.0
    if not np.isfinite(vmax):
        vmax = 1.0
    if vmax <= vmin:
        vmax = vmin + 1e-12
    return (vmin, vmax)


def compute_element_areas(mesh) -> np.ndarray:
    """Compute area of each quadrilateral element via shoelace formula."""
    polys = _mesh_polygons(mesh)
    areas = []
    for p in polys:
        x = p[:, 0]
        y = p[:, 1]
        area = 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        areas.append(area)
    return np.asarray(areas, dtype=float)


def _plot_wire_mesh(ax, mesh, title: str):
    polys = _mesh_polygons(mesh)
    coll = PolyCollection(
        polys,
        facecolors="none",
        edgecolors="black",
        linewidths=0.35,
    )
    ax.add_collection(coll)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")


def plot_adaptivity_marks(
    mesh,
    refine_indices=None,
    coarsen_groups=None,
    title: str = "Adaptivity Marks",
    file_name=None,
):
    """
    Plot mesh and highlight marked regions:
    - refine elements in orange
    - coarsen-group elements in cyan
    """
    refine_set = set(int(e) for e in (refine_indices or []))
    coarsen_set = set()
    if coarsen_groups:
        for grp in coarsen_groups:
            for e in grp:
                coarsen_set.add(int(e))

    polys = _mesh_polygons(mesh)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    base = PolyCollection(
        polys,
        facecolors="white",
        edgecolors="0.65",
        linewidths=0.25,
    )
    ax.add_collection(base)

    if coarsen_set:
        coarsen_polys = [polys[e] for e in sorted(coarsen_set) if 0 <= e < len(polys)]
        if coarsen_polys:
            coll_c = PolyCollection(
                coarsen_polys,
                facecolors="#42c6f5",
                edgecolors="#0088b5",
                linewidths=0.35,
                alpha=0.7,
            )
            ax.add_collection(coll_c)

    if refine_set:
        refine_polys = [polys[e] for e in sorted(refine_set) if 0 <= e < len(polys)]
        if refine_polys:
            coll_r = PolyCollection(
                refine_polys,
                facecolors="#ff9f43",
                edgecolors="#d35400",
                linewidths=0.35,
                alpha=0.75,
            )
            ax.add_collection(coll_r)

    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_title(
        f"{title} | refine={len(refine_set)}, coarsen={len(coarsen_set)}",
        fontsize=10,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.tick_params(labelsize=8)

    if file_name:
        plt.savefig(file_name, dpi=170, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def _build_stats_text(mesh, areas: np.ndarray) -> str:
    h = np.sqrt(np.maximum(areas, 1e-16))
    return (
        f"Elems: {mesh.num_elems}\n"
        f"Nodes: {mesh.num_nodes} | DOFs: {mesh.num_nodes * 2}\n"
        f"A_min/max: {areas.min():.3e} / {areas.max():.3e}\n"
        f"h_min/max: {h.min():.3e} / {h.max():.3e}"
    )


def plot_mesh_stress(
    mesh,
    stress,
    title="Von Mises Stress",
    file_name=None,
    stress_unit: str = "MPa",
    vmin=None,
    vmax=None,
):
    """Plot element-wise stress on the mesh with explicit units and mesh lines."""
    polys = _mesh_polygons(mesh)
    areas = compute_element_areas(mesh)

    stress = np.asarray(stress, dtype=float)
    stress_plot = _convert_stress_units(stress, stress_unit)

    coll = PolyCollection(
        polys,
        array=stress_plot,
        cmap="turbo",
        edgecolors="black",
        linewidths=0.25,
    )
    if vmin is not None or vmax is not None:
        coll.set_clim(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.add_collection(coll)
    ax.autoscale()
    ax.set_aspect("equal")
    plt.colorbar(coll, label=f"Von Mises Stress ({stress_unit})")
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    ax.text(
        0.01,
        0.99,
        _build_stats_text(mesh, areas),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    if file_name:
        plt.savefig(file_name, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_step_design(
    mesh,
    stress,
    step: int,
    rel_error: float,
    file_name=None,
    stress_unit: str = "MPa",
    vmin=None,
    vmax=None,
    cmap: str = "viridis",
):
    """
    Single paper-style figure per step: mesh + Von Mises stress.
    Minimal annotation (step, N_elems, est. error %) — suitable for articles.
    """
    polys = _mesh_polygons(mesh)
    stress_plot = _convert_stress_units(np.asarray(stress, dtype=float), stress_unit)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    coll = PolyCollection(
        polys,
        array=stress_plot,
        cmap=cmap,
        edgecolors="black",
        linewidths=0.2,
    )
    if vmin is not None or vmax is not None:
        coll.set_clim(vmin=vmin, vmax=vmax)
    ax.add_collection(coll)
    ax.autoscale()
    ax.set_aspect("equal")
    cbar = plt.colorbar(coll, ax=ax, label=f"σ_vM ({stress_unit})", shrink=0.8)
    cbar.ax.tick_params(labelsize=8)
    ax.set_title(f"Step {step}  —  N = {mesh.num_elems}  ·  η = {rel_error:.2f}%", fontsize=11)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.tick_params(labelsize=9)

    if file_name:
        plt.savefig(file_name, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_density_design(
    mesh,
    density,
    iteration: int | None = None,
    title: str | None = None,
    file_name=None,
    threshold: float | None = None,
    cmap: str = "gray_r",
):
    """
    Plot element density field for topology optimization.
    """
    polys = _mesh_polygons(mesh)
    rho = np.asarray(density, dtype=float)
    rho = np.clip(rho, 0.0, 1.0)
    if threshold is not None:
        rho = (rho >= threshold).astype(float)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    coll = PolyCollection(
        polys,
        array=rho,
        cmap=cmap,
        edgecolors="none",
        linewidths=0.0,
    )
    coll.set_clim(0.0, 1.0)
    ax.add_collection(coll)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()

    if title is None and iteration is not None:
        title = f"Iteration {iteration}"
    if title is not None:
        ax.set_title(title, fontsize=11)

    if file_name:
        plt.savefig(file_name, dpi=180, bbox_inches="tight", pad_inches=0.02)
        plt.close()
    else:
        plt.show()


def plot_design_mesh_amr(
    mesh,
    density,
    title: str | None = None,
    file_name: str | None = None,
    rho_min: float = 1e-3,
    edge_color: str = "#3344aa",
    edge_linewidth: float = 0.22,
    show_colorbar: bool = True,
    figsize: tuple[float, float] | None = None,
    dpi: int = 250,
):
    """
    Paper-style topology view (Wang et al. 2010, Figures 5-6):
    density field on a **log-scale jet** colormap overlaid with thin
    uniform mesh edges so the adaptive mesh structure is clearly visible.

    Colorbar ticks: 0.001 / 0.01 / 0.1 / 1  (log scale).
    """
    polys = _mesh_polygons(mesh)
    rho = np.asarray(density, dtype=float).copy()
    rho = np.nan_to_num(rho, nan=rho_min, posinf=1.0, neginf=rho_min)
    rho = np.clip(rho, rho_min, 1.0)

    norm = LogNorm(vmin=rho_min, vmax=1.0)

    # Determine figure size from domain aspect ratio
    if figsize is None:
        xs = mesh.nodes[:, 0]
        ys = mesh.nodes[:, 1]
        aspect = (xs.max() - xs.min()) / max(ys.max() - ys.min(), 1e-12)
        fig_h = 4.8
        fig_w = min(fig_h * aspect + 1.6, 16.0)  # +1.6 for colorbar room
        figsize = (fig_w, fig_h)

    fig, ax = plt.subplots(figsize=figsize)

    # --- density fill ---
    coll = PolyCollection(
        polys,
        array=rho,
        cmap="jet",
        norm=norm,
        edgecolors="none",
        linewidths=0.0,
    )
    ax.add_collection(coll)

    # --- mesh edges (uniform thin blue, visible on both solid & void) ---
    edge_coll = PolyCollection(
        polys,
        facecolors="none",
        edgecolors=edge_color,
        linewidths=edge_linewidth,
    )
    ax.add_collection(edge_coll)

    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=11, pad=8)

    # --- colorbar (log ticks matching the paper) ---
    if show_colorbar:
        cbar = plt.colorbar(
            coll, ax=ax, fraction=0.046, pad=0.03, aspect=25,
        )
        ticks = [t for t in [rho_min, 1e-2, 1e-1, 1.0] if rho_min <= t <= 1.0]
        if ticks:
            cbar.set_ticks(ticks)
            cbar.ax.set_yticklabels([f"{t:g}" for t in ticks])
        cbar.ax.tick_params(labelsize=10, length=3)
        if hasattr(cbar.outline, "set_linewidth"):
            cbar.outline.set_linewidth(0.8)
        if hasattr(cbar.outline, "set_linestyle"):
            cbar.outline.set_linestyle("--")

    fig.tight_layout(pad=0.3)
    if file_name:
        plt.savefig(file_name, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
        plt.close()
    else:
        plt.show()


def plot_initial_mesh(
    mesh,
    title: str | None = None,
    file_name: str | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int = 200,
):
    """
    Plot the initial wireframe mesh (before any optimisation) as in the
    paper's problem-setup figures (e.g. Figure 4a).
    """
    polys = _mesh_polygons(mesh)

    if figsize is None:
        xs = mesh.nodes[:, 0]
        ys = mesh.nodes[:, 1]
        aspect = (xs.max() - xs.min()) / max(ys.max() - ys.min(), 1e-12)
        fig_h = 4.2
        fig_w = min(fig_h * aspect + 0.4, 14.0)
        figsize = (fig_w, fig_h)

    fig, ax = plt.subplots(figsize=figsize)
    coll = PolyCollection(
        polys,
        facecolors="white",
        edgecolors="black",
        linewidths=0.3,
    )
    ax.add_collection(coll)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=10)
    ax.set_ylabel("y", fontsize=10)
    ax.tick_params(labelsize=9)
    if title is None:
        title = (
            f"Initial mesh — {mesh.num_elems} elements, "
            f"{mesh.num_nodes * 2} DOFs"
        )
    ax.set_title(title, fontsize=11, pad=6)
    fig.tight_layout()

    if file_name:
        plt.savefig(file_name, dpi=dpi, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def _hex_to_rgba(hex_color: str) -> np.ndarray:
    """Convert hex color to RGBA array (0-1)."""
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 6:
        r = int(hex_color[0:2], 16) / 255.0
        g = int(hex_color[2:4], 16) / 255.0
        b = int(hex_color[4:6], 16) / 255.0
        return np.array([r, g, b, 1.0], dtype=float)
    return np.array([0.0, 0.2, 1.0, 1.0], dtype=float)


def plot_amr_convergence_efficiency(
    opt_steps: list[int] | np.ndarray,
    rel_l1_diff_pct: list[float] | np.ndarray,
    unknowns: list[int] | np.ndarray,
    lmax_hist: list[int] | np.ndarray | None = None,
    title: str = "Dynamic AMR Convergence/Efficiency",
    file_name: str | None = None,
):
    """
    One clean benchmark figure:
    - Relative L1 difference (%) vs optimization step (log scale)
    - Number of unknowns vs optimization step
    """
    if len(opt_steps) == 0:
        return

    x = np.asarray(opt_steps, dtype=int)
    y_l1 = np.maximum(np.asarray(rel_l1_diff_pct, dtype=float), 1e-8)
    y_u = np.asarray(unknowns, dtype=float)

    fig, ax1 = plt.subplots(figsize=(8.4, 4.4))
    ax1.semilogy(x, y_l1, "-o", color="#d1495b", lw=1.5, ms=3.2, label="Relative L1 diff (%)")
    ax1.set_xlabel("Optimization Step")
    ax1.set_ylabel("Relative L1 Difference (%)", color="#d1495b")
    ax1.tick_params(axis="y", labelcolor="#d1495b")
    ax1.grid(True, which="both", ls="-", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(x, y_u, "-", color="#2a6fdb", lw=1.5, label="#Unknowns")
    ax2.set_ylabel("#Unknowns", color="#2a6fdb")
    ax2.tick_params(axis="y", labelcolor="#2a6fdb")

    if lmax_hist is not None and len(lmax_hist) == len(x):
        lmax = np.asarray(lmax_hist, dtype=int)
        for i in range(1, len(lmax)):
            if lmax[i] > lmax[i - 1]:
                ax1.axvline(x[i], color="0.25", lw=0.8, ls="--", alpha=0.6)

    ax1.set_title(title)
    fig.tight_layout()

    if file_name:
        plt.savefig(file_name, dpi=180, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_topopt_history(
    compliance_hist: list[float],
    change_hist: list[float],
    file_name: str | None = None,
):
    """
    Plot topology optimization convergence history.
    """
    if not compliance_hist:
        return

    it = np.arange(1, len(compliance_hist) + 1)
    comp = np.asarray(compliance_hist, dtype=float)
    comp_norm = comp / max(comp[0], 1e-16)
    chg = np.asarray(change_hist, dtype=float)

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(it, comp_norm, "-o", color="tab:blue", ms=3, lw=1.3)
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Normalized Compliance", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, ls="-", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.semilogy(it, np.maximum(chg, 1e-12), "-", color="tab:red", lw=1.2)
    ax2.set_ylabel("max|rho(k+1)-rho(k)|", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax1.set_title("Topology Optimization Convergence")

    fig.tight_layout()
    if file_name:
        plt.savefig(file_name, dpi=180, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def build_step_animation(
    image_files: list[str],
    output_file: str = "results_steps.gif",
    duration_ms: int = 700,
):
    """
    Build an animated GIF from per-step image files.
    """
    existing = [p for p in image_files if p]
    if not existing:
        return None

    frames = []
    for path in existing:
        try:
            frames.append(Image.open(path).convert("RGB"))
        except OSError:
            continue

    if not frames:
        return None

    frames[0].save(
        output_file,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    for f in frames:
        f.close()
    return output_file


def build_design_panel(
    image_files: list[str],
    labels: list[str] | None = None,
    output_file: str = "results_design_panel.png",
    ncols: int = 2,
):
    """
    Build a panel figure from selected step images (e.g., early/mid/late/final).
    """
    files = [p for p in image_files if p]
    if not files:
        return None

    n = len(files)
    ncols = max(1, int(ncols))
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for i, ax in enumerate(axes):
        if i >= n:
            ax.axis("off")
            continue
        img = plt.imread(files[i])
        ax.imshow(img)
        ax.axis("off")
        if labels is not None and i < len(labels):
            ax.set_title(labels[i], fontsize=10)

    fig.tight_layout()
    if output_file:
        plt.savefig(output_file, dpi=180, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
    return output_file


def plot_mesh_size(
    mesh,
    title="Mesh Unit Size",
    file_name=None,
):
    """Plot per-element area and characteristic size h=sqrt(A)."""
    polys = _mesh_polygons(mesh)
    areas = compute_element_areas(mesh)
    h = np.sqrt(np.maximum(areas, 1e-16))

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    area_min = max(float(np.min(areas)), 1e-16)
    area_max = max(float(np.max(areas)), area_min * 1.000001)
    area_norm = LogNorm(vmin=area_min, vmax=area_max)
    coll_a = PolyCollection(
        polys,
        array=areas,
        cmap="magma",
        edgecolors="black",
        linewidths=0.2,
        norm=area_norm,
    )
    axes[0].add_collection(coll_a)
    axes[0].autoscale()
    axes[0].set_aspect("equal")
    axes[0].set_title("Element Area A (length^2)")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")
    plt.colorbar(coll_a, ax=axes[0], label="A (length^2)")

    h_min = max(float(np.min(h)), 1e-16)
    h_max = max(float(np.max(h)), h_min * 1.000001)
    h_norm = LogNorm(vmin=h_min, vmax=h_max)
    coll_h = PolyCollection(
        polys,
        array=h,
        cmap="cividis",
        edgecolors="black",
        linewidths=0.2,
        norm=h_norm,
    )
    axes[1].add_collection(coll_h)
    axes[1].autoscale()
    axes[1].set_aspect("equal")
    axes[1].set_title("Element Size h = sqrt(A) (length)")
    axes[1].set_xlabel("X")
    axes[1].set_ylabel("Y")
    plt.colorbar(coll_h, ax=axes[1], label="h (length)")

    fig.suptitle(f"{title}\n{_build_stats_text(mesh, areas)}", fontsize=10)
    fig.tight_layout()

    if file_name:
        plt.savefig(file_name, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_mesh_transition(
    mesh_before,
    mesh_after,
    operation: str,
    step: int,
    file_name=None,
):
    """Show mesh topology before/after one adaptivity operation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    _plot_wire_mesh(
        axes[0],
        mesh_before,
        title=f"Before {operation} (step {step})\nElems={mesh_before.num_elems}, DOFs={mesh_before.num_nodes * 2}",
    )
    _plot_wire_mesh(
        axes[1],
        mesh_after,
        title=f"After {operation} (step {step})\nElems={mesh_after.num_elems}, DOFs={mesh_after.num_nodes * 2}",
    )
    fig.tight_layout()

    if file_name:
        plt.savefig(file_name, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


# ===================================================================
# Edge-only density renderer (Figure 4b/c, Figure 6 — paper style)
# ===================================================================

def _atomic_edge_segments(mesh):
    """Build the set of *atomic* drawable edge segments for a possibly
    nonconforming quad mesh.

    At a hanging-node interface the coarse side has one long edge while
    the fine side has two short edges.  We split every element edge at
    all intermediate mesh nodes (hanging nodes) so that each segment is
    a minimal drawable unit.  Segments are keyed by a sorted endpoint
    pair to allow deduplication.

    Returns
    -------
    segments : dict[(int,int), list[int]]
        Maps (nodeA, nodeB) with A<B  →  list of adjacent element indices.
    """
    nodes = mesh.nodes
    elems = mesh.elems
    n_nodes = len(nodes)

    # Collect raw topological edges per element
    raw_edges: list[tuple[int, int, int]] = []  # (a, b, elem_idx)
    for ei, conn in enumerate(elems):
        for i in range(4):
            a, b = int(conn[i]), int(conn[(i + 1) % 4])
            raw_edges.append((a, b, ei))

    # Pre-bucket nodes by rounded x and y for axis-aligned lookup
    decimals = 12
    x_bucket: dict[float, list[tuple[float, int]]] = {}
    y_bucket: dict[float, list[tuple[float, int]]] = {}
    for nid in range(n_nodes):
        xr = round(float(nodes[nid, 0]), decimals)
        yr = round(float(nodes[nid, 1]), decimals)
        x_bucket.setdefault(xr, []).append((float(nodes[nid, 1]), nid))
        y_bucket.setdefault(yr, []).append((float(nodes[nid, 0]), nid))
    for v in x_bucket.values():
        v.sort()
    for v in y_bucket.values():
        v.sort()

    tol = 1e-10
    segments: dict[tuple[int, int], list[int]] = {}

    def _add_seg(na: int, nb: int, ei: int):
        key = (na, nb) if na < nb else (nb, na)
        segments.setdefault(key, []).append(ei)

    for a, b, ei in raw_edges:
        pa, pb = nodes[a], nodes[b]
        dx = float(pb[0] - pa[0])
        dy = float(pb[1] - pa[1])

        # Find intermediate nodes on this edge (hanging nodes)
        intermediates: list[tuple[float, int]] = []

        if abs(dx) <= tol:
            # Vertical edge: look up nodes at same x
            key = round(float(0.5 * (pa[0] + pb[0])), decimals)
            packed = x_bucket.get(key, [])
            lo = min(float(pa[1]), float(pb[1])) + tol
            hi = max(float(pa[1]), float(pb[1])) - tol
            for coord, nid in packed:
                if nid != a and nid != b and lo < coord < hi:
                    intermediates.append((coord, nid))
            intermediates.sort()
        elif abs(dy) <= tol:
            # Horizontal edge: look up nodes at same y
            key = round(float(0.5 * (pa[1] + pb[1])), decimals)
            packed = y_bucket.get(key, [])
            lo = min(float(pa[0]), float(pb[0])) + tol
            hi = max(float(pa[0]), float(pb[0])) - tol
            for coord, nid in packed:
                if nid != a and nid != b and lo < coord < hi:
                    intermediates.append((coord, nid))
            intermediates.sort()

        if not intermediates:
            _add_seg(a, b, ei)
        else:
            # Split edge: a -> n1 -> n2 -> ... -> b
            chain = [a] + [nid for _, nid in intermediates] + [b]
            for k in range(len(chain) - 1):
                _add_seg(chain[k], chain[k + 1], ei)

    return segments


def plot_edge_density(
    mesh,
    density,
    title: str | None = None,
    file_name: str | None = None,
    rho_min: float = 1e-3,
    linewidth: float = 0.6,
    figsize: tuple[float, float] | None = None,
    dpi: int = 250,
):
    """Paper-style Figure 4/6 renderer: white cell interiors with edges
    colored by density on a log-scale jet colormap.

    Edges at nonconforming interfaces are split into atomic segments at
    hanging-node locations so that no overlapping long+short edges appear.
    Each interior segment's color is the average density of its two
    adjacent elements; boundary segments use the single adjacent element.
    """
    from matplotlib.collections import LineCollection

    rho = np.asarray(density, dtype=float).copy()
    rho = np.clip(np.nan_to_num(rho, nan=rho_min), rho_min, 1.0)

    segments_map = _atomic_edge_segments(mesh)

    # Build line segments and per-segment density
    lines = []
    seg_rho = []
    for (na, nb), adj_elems in segments_map.items():
        p0 = mesh.nodes[na]
        p1 = mesh.nodes[nb]
        lines.append([p0, p1])
        adj_vals = [rho[e] for e in adj_elems if 0 <= e < len(rho)]
        seg_rho.append(float(np.mean(adj_vals)) if adj_vals else rho_min)

    seg_rho = np.clip(np.array(seg_rho, dtype=float), rho_min, 1.0)
    norm = LogNorm(vmin=rho_min, vmax=1.0)

    if figsize is None:
        xs = mesh.nodes[:, 0]
        ys = mesh.nodes[:, 1]
        aspect = (xs.max() - xs.min()) / max(ys.max() - ys.min(), 1e-12)
        fig_h = 4.8
        fig_w = min(fig_h * aspect + 1.6, 16.0)
        figsize = (fig_w, fig_h)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("white")

    lc = LineCollection(
        lines,
        array=seg_rho,
        cmap="jet",
        norm=norm,
        linewidths=linewidth,
    )
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()

    if title:
        ax.set_title(title, fontsize=11, pad=8)

    cbar = plt.colorbar(lc, ax=ax, fraction=0.046, pad=0.03, aspect=25)
    ticks = [t for t in [rho_min, 1e-2, 1e-1, 1.0] if rho_min <= t <= 1.0]
    if ticks:
        cbar.set_ticks(ticks)
        cbar.ax.set_yticklabels([f"{t:g}" for t in ticks])
    cbar.ax.tick_params(labelsize=10, length=3)

    fig.tight_layout(pad=0.3)
    if file_name:
        plt.savefig(file_name, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
        plt.close()
    else:
        plt.show()


# ===================================================================
# BC / load schematic (Figure 4a)
# ===================================================================

def plot_bc_load_schematic(
    schematic: dict,
    file_name: str | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int = 200,
):
    """Draw the problem configuration diagram (domain rectangle, boundary
    conditions, load arrows) — Figure 4(a) style.

    Fully data-driven: all problem-specific geometry comes from
    *schematic*, which is returned by ``problem.get_schematic()``.

    Expected keys
    -------------
    name : str            — title label
    L, H : float          — domain dimensions
    fixed_edges : list     — each has ``side`` ("left"/"right"/"top"/"bottom"),
                             ``type`` ("clamp" or "roller"), optional ``dof``,
                             optional ``label``
    pin_supports : list    — each has ``x``, ``y``, ``dof`` ("ux"/"uy"),
                             optional ``label``
    loads : list           — each has ``x``, ``y``, ``dx``, ``dy``, ``label``
    """
    L = schematic["L"]
    H = schematic["H"]
    name = schematic.get("name", "Problem")

    if figsize is None:
        aspect = L / max(H, 1e-12)
        fig_h = 3.5
        fig_w = min(fig_h * aspect + 1.0, 12.0)
        figsize = (fig_w, fig_h)

    fig, ax = plt.subplots(figsize=figsize)

    rect = plt.Rectangle(
        (0, -H / 2), L, H, fill=False, edgecolor="black", linewidth=1.5,
    )
    ax.add_patch(rect)

    margin = 0.15 * H
    hatch_len = 0.08 * H
    arrow_len = 0.25 * H

    _SIDE_COORDS = {
        "left":   lambda _L, _H: (0.0,  np.linspace(-_H / 2, _H / 2, 12), "vertical"),
        "right":  lambda _L, _H: (_L,   np.linspace(-_H / 2, _H / 2, 12), "vertical"),
        "bottom": lambda _L, _H: (np.linspace(0, _L, 12), -_H / 2, "horizontal"),
        "top":    lambda _L, _H: (np.linspace(0, _L, 12), _H / 2,  "horizontal"),
    }

    # --- Fixed edges ---
    for fe in schematic.get("fixed_edges", []):
        side = fe["side"]
        bc_type = fe.get("type", "clamp")
        label = fe.get("label", "fixed" if bc_type == "clamp" else "roller")
        x_or_xs, y_or_ys, orient = _SIDE_COORDS[side](L, H)

        if orient == "vertical":
            x0 = float(x_or_xs)
            ys = np.asarray(y_or_ys)
            if bc_type == "clamp":
                for y in ys:
                    ax.plot(
                        [x0 - hatch_len, x0], [y - hatch_len, y],
                        color="gray", linewidth=0.8, clip_on=False,
                    )
                ax.plot([x0, x0], [ys.min(), ys.max()],
                        color="black", linewidth=2.5)
            else:
                roller_r = 0.018 * H
                for y in ys[::max(1, len(ys) // 8)]:
                    circ = plt.Circle(
                        (x0 - roller_r * 2, y), roller_r,
                        fill=False, edgecolor="blue", linewidth=0.8,
                        clip_on=False,
                    )
                    ax.add_patch(circ)
                ax.plot([x0, x0], [ys.min(), ys.max()],
                        color="blue", linewidth=2, linestyle="--")
            label_x = x0 - margin * 2.5 if side == "left" else x0 + margin * 2.5
            ax.annotate(
                label, xy=(label_x, 0), fontsize=8,
                ha="center", va="center",
                color="blue" if bc_type == "roller" else "0.3",
                rotation=90,
            )
        else:
            y0 = float(y_or_ys)
            xs = np.asarray(x_or_xs)
            if bc_type == "clamp":
                for x in xs:
                    ax.plot(
                        [x - hatch_len, x], [y0 - hatch_len, y0],
                        color="gray", linewidth=0.8, clip_on=False,
                    )
                ax.plot([xs.min(), xs.max()], [y0, y0],
                        color="black", linewidth=2.5)
            else:
                roller_r = 0.018 * H
                for x in xs[::max(1, len(xs) // 8)]:
                    circ = plt.Circle(
                        (x, y0 - roller_r * 2), roller_r,
                        fill=False, edgecolor="blue", linewidth=0.8,
                        clip_on=False,
                    )
                    ax.add_patch(circ)
                ax.plot([xs.min(), xs.max()], [y0, y0],
                        color="blue", linewidth=2, linestyle="--")
            label_y = y0 - margin * 2.5 if side == "bottom" else y0 + margin * 2.5
            ax.annotate(
                label, xy=(L / 2, label_y), fontsize=8,
                ha="center", va="center",
                color="blue" if bc_type == "roller" else "0.3",
            )

    # --- Pin supports ---
    tri_h = 0.08 * H
    tri_w = 0.06 * H
    for ps in schematic.get("pin_supports", []):
        px, py = ps["x"], ps["y"]
        label = ps.get("label", ps.get("dof", "pin"))
        tri = plt.Polygon(
            [[px, py], [px - tri_w, py - tri_h], [px + tri_w, py - tri_h]],
            closed=True, fill=False, edgecolor="green", linewidth=1.5,
            clip_on=False,
        )
        ax.add_patch(tri)
        ax.text(px, py - tri_h - margin * 0.5, label,
                fontsize=8, ha="center", va="top", color="green")

    # --- Load arrows ---
    for ld in schematic.get("loads", []):
        lx, ly = ld["x"], ld["y"]
        dx, dy = ld.get("dx", 0), ld.get("dy", -1)
        label = ld.get("label", "P")
        ax.annotate(
            "", xy=(lx, ly),
            xytext=(lx - dx * arrow_len, ly - dy * arrow_len),
            arrowprops=dict(arrowstyle="-|>", color="red", lw=2),
        )
        ax.text(
            lx - dx * arrow_len + margin * 0.5,
            ly - dy * arrow_len * 0.6,
            label, fontsize=12, color="red", fontweight="bold", ha="left",
        )

    # --- Dimension annotations ---
    ax.annotate(
        "", xy=(0, -H / 2 - margin), xytext=(L, -H / 2 - margin),
        arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.8),
    )
    ax.text(L / 2, -H / 2 - margin * 1.8, f"L = {L}", fontsize=9,
            ha="center", va="top", color="0.3")
    ax.annotate(
        "", xy=(L + margin, -H / 2), xytext=(L + margin, H / 2),
        arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.8),
    )
    ax.text(L + margin * 2.0, 0, f"H = {H}", fontsize=9,
            ha="left", va="center", color="0.3", rotation=90)

    ax.set_xlim(-margin * 4, L + margin * 4)
    ax.set_ylim(-H / 2 - margin * 4, H / 2 + margin * 4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"{name} — problem setup", fontsize=11)

    fig.tight_layout()
    if file_name:
        plt.savefig(file_name, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
        plt.close()
    else:
        plt.show()


def plot_convergence(dofs_log, error_log, title="Convergence", file_name=None):
    """Plot Error vs DOFs on Log-Log scale."""
    plt.figure(figsize=(6, 5))
    plt.loglog(dofs_log, error_log, '-o', label='h-Adaptive')

    # Reference slope -0.5
    if len(dofs_log) > 1:
        ref_dofs = np.array([dofs_log[0], dofs_log[-1]])
        ref_err = error_log[0] * (ref_dofs/ref_dofs[0])**(-0.5)
        plt.loglog(ref_dofs, ref_err, 'k--', label='O(N^-0.5)')

    plt.xlabel("Degrees of Freedom (DOF)")
    plt.ylabel("Relative Energy Error (%)")
    plt.grid(True, which="both", ls="-")
    plt.legend()
    plt.title(title)

    if file_name:
        plt.savefig(file_name, dpi=150, bbox_inches='tight')
        print(f"Convergence plot saved to {file_name}")
        plt.close()
    else:
        plt.show()
