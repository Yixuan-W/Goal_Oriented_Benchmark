"""Plotting utilities."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
import math


def _mesh_polygons(mesh) -> list[np.ndarray]:
    nodes = mesh.nodes
    return [nodes[el] for el in mesh.elems]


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
    _, ax = plt.subplots(figsize=(8.5, 3.8))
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

    _, ax = plt.subplots(figsize=(8, 3.5))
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


def plot_amr_convergence_efficiency(
    opt_steps: list[int] | np.ndarray,
    rel_l1_diff_pct: list[float] | np.ndarray,
    unknowns: list[int] | np.ndarray,
    lmax_hist: list[int] | np.ndarray | None = None,
    compliance_hist: list[float] | np.ndarray | None = None,
    title: str = "Dynamic AMR Convergence/Efficiency",
    file_name: str | None = None,
):
    """
    One benchmark figure:
    - Left: relative L1 difference (%) vs step (log scale)
    - Right: number of unknowns vs step
    - Right (offset): compliance vs step, if compliance_hist is provided
    - Vertical dashed lines at lmax increases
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

    if compliance_hist is not None and len(compliance_hist) == len(x):
        y_c = np.asarray(compliance_hist, dtype=float)
        ax3 = ax1.twinx()
        ax3.spines["right"].set_position(("outward", 55))
        ax3.plot(x, y_c, "-", color="#2e7d32", lw=1.5, label="Compliance")
        ax3.set_ylabel("Compliance", color="#2e7d32")
        ax3.tick_params(axis="y", labelcolor="#2e7d32")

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
