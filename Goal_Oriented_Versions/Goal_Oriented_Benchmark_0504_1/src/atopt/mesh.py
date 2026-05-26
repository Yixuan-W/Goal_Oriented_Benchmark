"""Triangular mesh tools for the ATOPT benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .problems.base import AtoptProblem, MeshSpec


def _coord_key(point: np.ndarray, decimals: int = 12) -> tuple[float, float]:
    pt = np.round(np.asarray(point, dtype=float), decimals=decimals)
    return float(pt[0]), float(pt[1])


def _point_on_open_segment(point: np.ndarray, a: np.ndarray, b: np.ndarray, tol: float = 1e-10) -> bool:
    p = np.asarray(point, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ab = b - a
    ap = p - a
    cross = abs(ab[0] * ap[1] - ab[1] * ap[0])
    if cross > tol * max(float(np.linalg.norm(ab)), 1.0):
        return False
    dot = float(ap @ ab)
    seg_len_sq = float(ab @ ab)
    return dot > tol and dot < seg_len_sq - tol


@dataclass
class TriMesh:
    """Conforming triangular mesh with lightweight refinement metadata."""

    nodes: np.ndarray
    elems: np.ndarray
    elem_ids: np.ndarray | None = None
    ref_edges: np.ndarray | None = None
    tri_parent: dict[int, int] = field(default_factory=dict)
    tri_children: dict[int, tuple[int, int]] = field(default_factory=dict)
    tri_level: dict[int, int] = field(default_factory=dict)
    tri_coords: dict[int, np.ndarray] = field(default_factory=dict)
    tri_ref_edge_coords: dict[int, np.ndarray] = field(default_factory=dict)
    next_elem_id: int | None = None
    seed_metadata: dict[str, object] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def num_elems(self) -> int:
        return int(self.elems.shape[0])

    def copy(self) -> "TriMesh":
        return TriMesh(
            nodes=self.nodes.copy(),
            elems=self.elems.copy(),
            elem_ids=None if self.elem_ids is None else self.elem_ids.copy(),
            ref_edges=None if self.ref_edges is None else self.ref_edges.copy(),
            tri_parent=self.tri_parent.copy(),
            tri_children=self.tri_children.copy(),
            tri_level=self.tri_level.copy(),
            tri_coords={int(k): np.asarray(v, dtype=float).copy() for k, v in self.tri_coords.items()},
            tri_ref_edge_coords={
                int(k): np.asarray(v, dtype=float).copy() for k, v in self.tri_ref_edge_coords.items()
            },
            next_elem_id=self.next_elem_id,
            seed_metadata=self.seed_metadata.copy(),
        )


def _orient_ccw(nodes: np.ndarray, elems: np.ndarray) -> np.ndarray:
    tri = np.asarray(elems, dtype=np.int64).copy()
    pts = np.asarray(nodes, dtype=float)[tri]
    twice_area = (
        (pts[:, 1, 0] - pts[:, 0, 0]) * (pts[:, 2, 1] - pts[:, 0, 1])
        - (pts[:, 2, 0] - pts[:, 0, 0]) * (pts[:, 1, 1] - pts[:, 0, 1])
    )
    flip = twice_area < 0.0
    tri[flip, 1], tri[flip, 2] = tri[flip, 2], tri[flip, 1].copy()
    return tri


def _compress_active_mesh(mesh: TriMesh) -> TriMesh:
    used = np.unique(np.asarray(mesh.elems, dtype=np.int64).ravel())
    old_to_new = np.full(mesh.num_nodes, -1, dtype=np.int64)
    old_to_new[used] = np.arange(len(used), dtype=np.int64)
    return TriMesh(
        nodes=np.asarray(mesh.nodes[used], dtype=float),
        elems=np.asarray(old_to_new[np.asarray(mesh.elems, dtype=np.int64)], dtype=np.int64),
        elem_ids=None if mesh.elem_ids is None else np.asarray(mesh.elem_ids, dtype=np.int64).copy(),
        ref_edges=None if mesh.ref_edges is None else np.asarray(old_to_new[np.asarray(mesh.ref_edges, dtype=np.int64)], dtype=np.int64),
        tri_parent=mesh.tri_parent.copy(),
        tri_children=mesh.tri_children.copy(),
        tri_level=mesh.tri_level.copy(),
        tri_coords={int(k): np.asarray(v, dtype=float).copy() for k, v in mesh.tri_coords.items()},
        tri_ref_edge_coords={
            int(k): np.asarray(v, dtype=float).copy() for k, v in mesh.tri_ref_edge_coords.items()
        },
        next_elem_id=mesh.next_elem_id,
        seed_metadata=mesh.seed_metadata.copy(),
    )


def _attach_seed_metadata(mesh: TriMesh, metadata: dict[str, object]) -> TriMesh:
    mesh.seed_metadata = dict(metadata)
    return mesh


def _grid_metadata(
    *,
    pattern: str,
    domain_kind: str,
    target_triangles: int,
    x: np.ndarray,
    y: np.ndarray,
    active_cells: int,
) -> dict[str, object]:
    dx = np.diff(np.asarray(x, dtype=float))
    dy = np.diff(np.asarray(y, dtype=float))
    return {
        "seed_pattern": str(pattern),
        "seed_domain_kind": str(domain_kind),
        "seed_target_triangles": int(target_triangles),
        "seed_grid_nx": int(len(x) - 1),
        "seed_grid_ny": int(len(y) - 1),
        "seed_hx_min": float(np.min(dx)) if len(dx) else np.nan,
        "seed_hx_max": float(np.max(dx)) if len(dx) else np.nan,
        "seed_hy_min": float(np.min(dy)) if len(dy) else np.nan,
        "seed_hy_max": float(np.max(dy)) if len(dy) else np.nan,
        "seed_raw_cells": int((len(x) - 1) * (len(y) - 1)),
        "seed_active_cells": int(active_cells),
    }


def _triangle_inside_problem(mesh: TriMesh, problem: AtoptProblem, tol: float = 1e-10) -> np.ndarray:
    pts = mesh.nodes[mesh.elems]
    centroids = np.mean(pts, axis=1)
    mids01 = 0.5 * (pts[:, 0] + pts[:, 1])
    mids12 = 0.5 * (pts[:, 1] + pts[:, 2])
    mids20 = 0.5 * (pts[:, 2] + pts[:, 0])
    samples = np.vstack([centroids, mids01, mids12, mids20])
    inside = problem.point_in_domain(samples, tol=tol)
    inside = inside.reshape(4, mesh.num_elems)
    return np.all(inside, axis=0)


def _identity_sources(n: int) -> list[list[int]]:
    return [[int(i)] for i in range(int(n))]


def _build_mesh_from_grid(problem: AtoptProblem, x: np.ndarray, y: np.ndarray) -> TriMesh:
    """Build a triangular mesh from a tensor-product grid and clip it to the domain."""

    xx, yy = np.meshgrid(x, y, indexing="xy")
    nodes = np.column_stack([xx.ravel(), yy.ravel()])

    tris: list[list[int]] = []
    ref_edges: list[list[int]] = []
    elem_ids: list[int] = []
    tri_parent: dict[int, int] = {}
    tri_level: dict[int, int] = {}
    tri_coords: dict[int, np.ndarray] = {}
    tri_ref_edge_coords: dict[int, np.ndarray] = {}

    nx = int(len(x) - 1)
    ny = int(len(y) - 1)
    stride = nx + 1
    next_elem_id = 0
    for j in range(ny):
        for i in range(nx):
            n00 = j * stride + i
            n10 = n00 + 1
            n01 = n00 + stride
            n11 = n01 + 1
            cell_tris = ([n00, n10, n11], [n00, n11, n01])
            diag = [n00, n11]
            for tri_nodes in cell_tris:
                tri_arr = np.asarray(tri_nodes, dtype=np.int64)
                tri_oriented = _orient_ccw(nodes, tri_arr[None, :])[0]
                tris.append(tri_oriented.tolist())
                ref_edges.append(diag)
                elem_ids.append(next_elem_id)
                tri_parent[next_elem_id] = -1
                tri_level[next_elem_id] = 0
                tri_coords[next_elem_id] = np.asarray(nodes[tri_oriented], dtype=float)
                tri_ref_edge_coords[next_elem_id] = np.asarray(nodes[np.asarray(diag, dtype=np.int64)], dtype=float)
                next_elem_id += 1

    elems = np.asarray(tris, dtype=np.int64)
    ref_edges_arr = np.asarray(ref_edges, dtype=np.int64)
    elem_ids_arr = np.asarray(elem_ids, dtype=np.int64)
    mesh = TriMesh(
        nodes=np.asarray(nodes, dtype=float),
        elems=elems,
        elem_ids=elem_ids_arr,
        ref_edges=ref_edges_arr,
        tri_parent=tri_parent,
        tri_level=tri_level,
        tri_coords=tri_coords,
        tri_ref_edge_coords=tri_ref_edge_coords,
        next_elem_id=next_elem_id,
    )

    inside = _triangle_inside_problem(mesh, problem)
    kept_ids = set(int(i) for i in elem_ids_arr[inside])
    filtered = TriMesh(
        nodes=mesh.nodes,
        elems=mesh.elems[inside],
        elem_ids=mesh.elem_ids[inside],
        ref_edges=mesh.ref_edges[inside],
        tri_parent={k: v for k, v in mesh.tri_parent.items() if k in kept_ids},
        tri_level={k: v for k, v in mesh.tri_level.items() if k in kept_ids},
        tri_coords={k: v for k, v in mesh.tri_coords.items() if k in kept_ids},
        tri_ref_edge_coords={k: v for k, v in mesh.tri_ref_edge_coords.items() if k in kept_ids},
        next_elem_id=mesh.next_elem_id,
    )
    return _compress_active_mesh(filtered)


def _build_cross_mesh_from_grid(problem: AtoptProblem, x: np.ndarray, y: np.ndarray) -> TriMesh:
    """Build a four-triangle-per-cell cross mesh from a tensor-product grid."""

    xx, yy = np.meshgrid(x, y, indexing="xy")
    node_list = np.column_stack([xx.ravel(), yy.ravel()]).tolist()

    tris: list[list[int]] = []
    ref_edges: list[list[int]] = []
    elem_ids: list[int] = []
    tri_parent: dict[int, int] = {}
    tri_level: dict[int, int] = {}
    tri_coords: dict[int, np.ndarray] = {}
    tri_ref_edge_coords: dict[int, np.ndarray] = {}

    nx = int(len(x) - 1)
    ny = int(len(y) - 1)
    stride = nx + 1
    next_elem_id = 0
    for j in range(ny):
        for i in range(nx):
            n00 = j * stride + i
            n10 = n00 + 1
            n01 = n00 + stride
            n11 = n01 + 1
            center = len(node_list)
            node_list.append([0.5 * (float(x[i]) + float(x[i + 1])), 0.5 * (float(y[j]) + float(y[j + 1]))])
            cell_tris = (
                ([n00, n10, center], [n00, n10]),
                ([n10, n11, center], [n10, n11]),
                ([n11, n01, center], [n11, n01]),
                ([n01, n00, center], [n01, n00]),
            )
            nodes_arr = np.asarray(node_list, dtype=float)
            for tri_nodes, ref_edge in cell_tris:
                tri_arr = np.asarray(tri_nodes, dtype=np.int64)
                tri_oriented = _orient_ccw(nodes_arr, tri_arr[None, :])[0]
                tris.append(tri_oriented.tolist())
                ref_edges.append([int(ref_edge[0]), int(ref_edge[1])])
                elem_ids.append(next_elem_id)
                tri_parent[next_elem_id] = -1
                tri_level[next_elem_id] = 0
                tri_coords[next_elem_id] = np.asarray(nodes_arr[tri_oriented], dtype=float)
                tri_ref_edge_coords[next_elem_id] = np.asarray(nodes_arr[np.asarray(ref_edge, dtype=np.int64)], dtype=float)
                next_elem_id += 1

    elems = np.asarray(tris, dtype=np.int64)
    ref_edges_arr = np.asarray(ref_edges, dtype=np.int64)
    elem_ids_arr = np.asarray(elem_ids, dtype=np.int64)
    mesh = TriMesh(
        nodes=np.asarray(node_list, dtype=float),
        elems=elems,
        elem_ids=elem_ids_arr,
        ref_edges=ref_edges_arr,
        tri_parent=tri_parent,
        tri_level=tri_level,
        tri_coords=tri_coords,
        tri_ref_edge_coords=tri_ref_edge_coords,
        next_elem_id=next_elem_id,
    )

    inside = _triangle_inside_problem(mesh, problem)
    kept_ids = set(int(i) for i in elem_ids_arr[inside])
    filtered = TriMesh(
        nodes=mesh.nodes,
        elems=mesh.elems[inside],
        elem_ids=mesh.elem_ids[inside],
        ref_edges=mesh.ref_edges[inside],
        tri_parent={k: v for k, v in mesh.tri_parent.items() if k in kept_ids},
        tri_level={k: v for k, v in mesh.tri_level.items() if k in kept_ids},
        tri_coords={k: v for k, v in mesh.tri_coords.items() if k in kept_ids},
        tri_ref_edge_coords={k: v for k, v in mesh.tri_ref_edge_coords.items() if k in kept_ids},
        next_elem_id=mesh.next_elem_id,
    )
    return _compress_active_mesh(filtered)


def _structured_counts_for_cells(num_cells: int, width: float, height: float) -> tuple[int, int]:
    """Return tensor-product cell counts closest to isotropic physical cells."""

    total = int(num_cells)
    if total <= 0:
        raise ValueError(f"num_cells must be positive, got {num_cells!r}.")
    target_ratio = float(width) / float(height)
    best_spec: tuple[float, int, int] | None = None
    for nx in range(1, int(np.sqrt(total)) + 1):
        if total % nx != 0:
            continue
        ny = total // nx
        for cand_nx, cand_ny in ((nx, ny), (ny, nx)):
            ratio = float(cand_nx) / max(float(cand_ny), 1e-14)
            score = abs(np.log(ratio) - np.log(target_ratio))
            candidate = (score, -int(cand_ny), int(cand_nx))
            if best_spec is None or candidate < best_spec:
                best_spec = candidate
    if best_spec is None:
        raise ValueError(f"Failed to derive structured counts for {num_cells} cells.")
    _, neg_ny, nx = best_spec
    return int(nx), int(-neg_ny)


def _generate_seed_mesh(problem: AtoptProblem, spec: MeshSpec, mesh_pattern: str = "standard") -> TriMesh:
    """Generate the coarse seed mesh associated with one mesh specification."""

    pattern = str(mesh_pattern).strip().lower()
    if pattern not in {"standard", "cross_4tri"}:
        raise ValueError(f"Unknown mesh_pattern '{mesh_pattern}'. Expected one of: standard, cross_4tri.")

    if problem.domain_kind == "rectangle":
        if pattern == "standard":
            x = np.linspace(0.0, float(problem.width), int(spec.nx) + 1)
            y = np.linspace(0.0, float(problem.height), int(spec.ny) + 1)
            return _attach_seed_metadata(
                _build_mesh_from_grid(problem, x, y),
                _grid_metadata(
                    pattern=pattern,
                    domain_kind=problem.domain_kind,
                    target_triangles=int(spec.num_triangles),
                    x=x,
                    y=y,
                    active_cells=int(spec.num_triangles) // 2,
                ),
            )
        num_cells, remainder = divmod(int(spec.num_triangles), 4)
        if remainder != 0:
            raise ValueError(f"Cross 4-triangle mesh target must be divisible by 4, got {spec.display_name}.")
        if int(spec.ny) > 0 and num_cells % int(spec.ny) == 0:
            nx, ny = int(num_cells // int(spec.ny)), int(spec.ny)
        elif int(spec.nx) > 0 and num_cells % int(spec.nx) == 0:
            nx, ny = int(spec.nx), int(num_cells // int(spec.nx))
        else:
            nx, ny = _structured_counts_for_cells(num_cells, float(problem.width), float(problem.height))
        x = np.linspace(0.0, float(problem.width), int(nx) + 1)
        y = np.linspace(0.0, float(problem.height), int(ny) + 1)
        return _attach_seed_metadata(
            _build_cross_mesh_from_grid(problem, x, y),
            _grid_metadata(
                pattern=pattern,
                domain_kind=problem.domain_kind,
                target_triangles=int(spec.num_triangles),
                x=x,
                y=y,
                active_cells=int(num_cells),
            ),
        )

    if problem.domain_kind == "l_shape":
        if problem.notch_origin is None:
            raise ValueError("L-shaped problem requires notch_origin.")
        triangles_per_cell = 4 if pattern == "cross_4tri" else 2
        if int(spec.num_triangles) % int(triangles_per_cell) != 0:
            raise ValueError(
                f"{pattern} L-shaped problem seed mesh is not compatible with target size {spec.display_name}."
            )

        def _reduced_span_parts(a: float, b: float) -> tuple[int, int]:
            fa = Fraction(str(float(a))).limit_denominator(10_000)
            fb = Fraction(str(float(b))).limit_denominator(10_000)
            lcm_den = np.lcm(int(fa.denominator), int(fb.denominator))
            ia = int(fa.numerator * (lcm_den // int(fa.denominator)))
            ib = int(fb.numerator * (lcm_den // int(fb.denominator)))
            common = int(np.gcd(ia, ib))
            return ia // common, ib // common

        nx0, ny0 = problem.notch_origin
        left_unit, right_unit = _reduced_span_parts(float(nx0), float(problem.width) - float(nx0))
        bottom_unit, top_unit = _reduced_span_parts(float(ny0), float(problem.height) - float(ny0))
        base_cells = left_unit * bottom_unit + left_unit * top_unit + right_unit * bottom_unit
        if base_cells <= 0:
            raise ValueError("Invalid L-shaped block decomposition.")

        pair_product, remainder = divmod(int(spec.num_triangles), int(triangles_per_cell) * int(base_cells))
        if remainder != 0 or pair_product <= 0:
            raise ValueError(
                "L-shaped problem seed mesh is not compatible with the required structured block decomposition "
                f"for target size {spec.display_name}."
            )

        target_ratio = max(float(spec.nx), 1.0) / max(float(spec.ny), 1.0)

        def _best_l_shape_pair(product: int) -> tuple[int, int]:
            best_pair: tuple[int, int] | None = None
            best_score: tuple[float, float, int] | None = None
            for mx_cand in range(1, int(np.sqrt(product)) + 1):
                if product % mx_cand != 0:
                    continue
                my_cand = product // mx_cand
                for cols_scale, rows_scale in ((mx_cand, my_cand), (my_cand, mx_cand)):
                    ratio = float(cols_scale) / max(float(rows_scale), 1.0)
                    score = (
                        abs(np.log(ratio) - np.log(target_ratio)),
                        abs(cols_scale - rows_scale),
                        -min(cols_scale, rows_scale),
                    )
                    if best_score is None or score < best_score:
                        best_score = score
                        best_pair = (int(cols_scale), int(rows_scale))
            if best_pair is None:
                raise ValueError("Failed to derive structured counts for the L-shaped mesh.")
            return best_pair

        if pattern == "cross_4tri":
            standard_product, standard_remainder = divmod(int(spec.num_triangles), 2 * int(base_cells))
            if standard_remainder == 0 and standard_product > 0:
                _, standard_rows_scale = _best_l_shape_pair(int(standard_product))
                if pair_product % int(standard_rows_scale) == 0:
                    best_pair = (int(pair_product // int(standard_rows_scale)), int(standard_rows_scale))
                else:
                    best_pair = _best_l_shape_pair(int(pair_product))
            else:
                best_pair = _best_l_shape_pair(int(pair_product))
        else:
            best_pair = _best_l_shape_pair(int(pair_product))

        mx, my = best_pair
        left_cols = int(left_unit * mx)
        right_cols = int(right_unit * mx)
        bottom_rows = int(bottom_unit * my)
        top_rows = int(top_unit * my)
        x = np.concatenate(
            [
                np.linspace(0.0, float(nx0), left_cols + 1),
                np.linspace(float(nx0), float(problem.width), right_cols + 1)[1:],
            ]
        )
        y = np.concatenate(
            [
                np.linspace(0.0, float(ny0), bottom_rows + 1),
                np.linspace(float(ny0), float(problem.height), top_rows + 1)[1:],
            ]
        )
        active_cells = int(base_cells * mx * my)
        metadata = _grid_metadata(
            pattern=pattern,
            domain_kind=problem.domain_kind,
            target_triangles=int(spec.num_triangles),
            x=x,
            y=y,
            active_cells=active_cells,
        )
        metadata.update(
            {
                "seed_lshape_mx": int(mx),
                "seed_lshape_my": int(my),
                "seed_left_cols": int(left_cols),
                "seed_right_cols": int(right_cols),
                "seed_bottom_rows": int(bottom_rows),
                "seed_top_rows": int(top_rows),
            }
        )
        if pattern == "cross_4tri":
            return _attach_seed_metadata(_build_cross_mesh_from_grid(problem, x, y), metadata)
        return _attach_seed_metadata(_build_mesh_from_grid(problem, x, y), metadata)

    raise ValueError(f"Unsupported domain kind '{problem.domain_kind}'.")


def _uniform_refinement_steps(base_elements: int, target_elements: int) -> int | None:
    if int(target_elements) < int(base_elements) or int(target_elements) % int(base_elements) != 0:
        return None
    ratio = int(target_elements) // int(base_elements)
    if ratio <= 0 or ratio & (ratio - 1):
        return None
    return int(ratio.bit_length() - 1)


def generate_problem_mesh(problem: AtoptProblem, spec: MeshSpec, mesh_pattern: str = "standard") -> TriMesh:
    """Generate the initial or fixed mesh for one ATOPT problem."""

    base_mesh = _generate_seed_mesh(problem, problem.initial_mesh, mesh_pattern=mesh_pattern)
    if spec == problem.initial_mesh:
        return base_mesh

    try:
        return _generate_seed_mesh(problem, spec, mesh_pattern=mesh_pattern)
    except ValueError:
        steps = _uniform_refinement_steps(base_mesh.num_elems, spec.num_triangles)
        if steps is not None:
            mesh = base_mesh
            for _ in range(steps):
                mesh = refine_marked_triangles(mesh, np.arange(mesh.num_elems, dtype=np.int64))
            return mesh
        raise


def triangle_centroids(mesh: TriMesh) -> np.ndarray:
    return np.mean(mesh.nodes[mesh.elems], axis=1)


def triangle_areas(mesh: TriMesh) -> np.ndarray:
    pts = mesh.nodes[mesh.elems]
    return 0.5 * np.abs(
        (pts[:, 1, 0] - pts[:, 0, 0]) * (pts[:, 2, 1] - pts[:, 0, 1])
        - (pts[:, 2, 0] - pts[:, 0, 0]) * (pts[:, 1, 1] - pts[:, 0, 1])
    )


def triangle_diameters(mesh: TriMesh) -> np.ndarray:
    pts = mesh.nodes[mesh.elems]
    e0 = np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1)
    e1 = np.linalg.norm(pts[:, 2] - pts[:, 1], axis=1)
    e2 = np.linalg.norm(pts[:, 0] - pts[:, 2], axis=1)
    return np.maximum(np.maximum(e0, e1), e2)


def build_edge_table(mesh: TriMesh) -> dict[tuple[int, int], list[dict[str, np.ndarray | int | float]]]:
    """Return edge adjacency with per-triangle outward normals."""

    nodes = mesh.nodes
    edges: dict[tuple[int, int], list[dict[str, np.ndarray | int | float]]] = {}
    local_pairs = ((0, 1), (1, 2), (2, 0))

    for tri_idx, tri in enumerate(mesh.elems):
        tri_pts = nodes[tri]
        for local_edge, (i0, i1) in enumerate(local_pairs):
            a = int(tri[i0])
            b = int(tri[i1])
            p0 = tri_pts[i0]
            p1 = tri_pts[i1]
            edge_vec = p1 - p0
            length = float(np.linalg.norm(edge_vec))
            if length <= 1e-14:
                continue
            outward = np.array([edge_vec[1], -edge_vec[0]], dtype=float) / length
            key = (a, b) if a < b else (b, a)
            edges.setdefault(key, []).append(
                {
                    "triangle": int(tri_idx),
                    "local_edge": int(local_edge),
                    "normal": outward,
                    "length": length,
                    "p0": np.asarray(p0, dtype=float),
                    "p1": np.asarray(p1, dtype=float),
                }
            )
    return edges

def map_field_by_sources(
    field: np.ndarray,
    elem_sources: list[list[int]],
    source_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Map an element field through a source-index list."""

    vals = np.asarray(field, dtype=float)
    if source_weights is None:
        return np.asarray([float(np.mean(vals[src])) for src in elem_sources], dtype=float)

    weights = np.asarray(source_weights, dtype=float)
    out = np.zeros(len(elem_sources), dtype=float)
    for i, src in enumerate(elem_sources):
        src_idx = np.asarray(src, dtype=np.int64)
        ws = weights[src_idx]
        denom = float(np.sum(ws))
        if denom <= 1e-14:
            out[i] = float(np.mean(vals[src_idx]))
        else:
            out[i] = float(np.sum(vals[src_idx] * ws) / denom)
    return out


def refine_marked_triangles(
    mesh: TriMesh,
    marked_indices: list[int] | np.ndarray,
    *,
    return_elem_sources: bool = False,
) -> TriMesh | tuple[TriMesh, list[list[int]]]:
    """Refine marked triangles by recursive reference-edge bisection."""

    if mesh.elem_ids is None or mesh.ref_edges is None:
        raise ValueError("Refinement requires mesh hierarchy metadata.")

    marked_leaf_ids = [
        int(mesh.elem_ids[int(idx)])
        for idx in np.asarray(marked_indices, dtype=np.int64).ravel()
        if 0 <= int(idx) < mesh.num_elems
    ]
    if not marked_leaf_ids:
        copied = mesh.copy()
        if return_elem_sources:
            return copied, _identity_sources(mesh.num_elems)
        return copied

    leaf_tris = {
        int(elem_id): np.asarray(mesh.elems[i], dtype=np.int64).copy()
        for i, elem_id in enumerate(mesh.elem_ids)
    }
    leaf_ref_edges = {
        int(elem_id): np.asarray(mesh.ref_edges[i], dtype=np.int64).copy()
        for i, elem_id in enumerate(mesh.elem_ids)
    }
    leaf_source = {
        int(elem_id): [int(i)]
        for i, elem_id in enumerate(mesh.elem_ids)
    }

    edge_to_leaf_ids: dict[tuple[int, int], set[int]] = {}

    def _leaf_edges(tri_nodes: np.ndarray) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        a, b, c = (int(v) for v in tri_nodes)
        return (
            tuple(sorted((a, b))),
            tuple(sorted((b, c))),
            tuple(sorted((c, a))),
        )

    def _add_leaf_edges(elem_id: int, tri_nodes: np.ndarray) -> None:
        for edge_key in _leaf_edges(tri_nodes):
            edge_to_leaf_ids.setdefault(edge_key, set()).add(int(elem_id))

    def _remove_leaf_edges(elem_id: int, tri_nodes: np.ndarray) -> None:
        for edge_key in _leaf_edges(tri_nodes):
            owners = edge_to_leaf_ids.get(edge_key)
            if owners is None:
                continue
            owners.discard(int(elem_id))
            if not owners:
                edge_to_leaf_ids.pop(edge_key, None)

    for elem_id, tri_nodes in leaf_tris.items():
        _add_leaf_edges(elem_id, tri_nodes)

    midpoint_nodes: dict[tuple[int, int], int] = {}
    node_list = mesh.nodes.tolist()

    tri_parent = mesh.tri_parent.copy()
    tri_children = mesh.tri_children.copy()
    tri_level = mesh.tri_level.copy()
    tri_coords = {int(k): np.asarray(v, dtype=float).copy() for k, v in mesh.tri_coords.items()}
    tri_ref_edge_coords = {
        int(k): np.asarray(v, dtype=float).copy() for k, v in mesh.tri_ref_edge_coords.items()
    }
    next_elem_id = int(mesh.next_elem_id or 0)

    def _edge_key(nodes_pair: np.ndarray) -> tuple[int, int]:
        return tuple(sorted((int(nodes_pair[0]), int(nodes_pair[1]))))

    def _midpoint_node(edge_key: tuple[int, int]) -> int:
        if edge_key in midpoint_nodes:
            return int(midpoint_nodes[edge_key])
        idx = len(node_list)
        midpoint_nodes[edge_key] = idx
        coords = np.asarray(node_list, dtype=float)
        node_list.append((0.5 * (coords[edge_key[0]] + coords[edge_key[1]])).tolist())
        return idx

    def _neighbor_ids(elem_id: int, edge_key: tuple[int, int]) -> list[int]:
        return [int(v) for v in edge_to_leaf_ids.get(edge_key, set()) if int(v) != int(elem_id)]

    def _split_leaf(elem_id: int) -> tuple[int, int]:
        nonlocal next_elem_id
        if int(elem_id) not in leaf_tris:
            children = tri_children.get(int(elem_id))
            if children is None:
                raise ValueError(f"Triangle {elem_id} is not an active leaf.")
            return tuple(int(v) for v in children)

        tri_nodes = np.asarray(leaf_tris[int(elem_id)], dtype=np.int64)
        ref_nodes = np.asarray(leaf_ref_edges[int(elem_id)], dtype=np.int64)
        is_ref_vertex = np.isin(tri_nodes, ref_nodes)
        if int(np.sum(is_ref_vertex)) != 2:
            raise ValueError("Reference edge does not belong to the active triangle.")

        edge_key = _edge_key(ref_nodes)
        midpoint = _midpoint_node(edge_key)
        apex = int(tri_nodes[~is_ref_vertex][0])
        edge_endpoints = tri_nodes[is_ref_vertex]
        child_defs = [
            (
                _orient_ccw(np.asarray(node_list, dtype=float), np.array([[apex, int(edge_endpoints[0]), midpoint]], dtype=np.int64))[0],
                np.array([apex, int(edge_endpoints[0])], dtype=np.int64),
            ),
            (
                _orient_ccw(np.asarray(node_list, dtype=float), np.array([[apex, midpoint, int(edge_endpoints[1])]], dtype=np.int64))[0],
                np.array([apex, int(edge_endpoints[1])], dtype=np.int64),
            ),
        ]

        child_ids = (int(next_elem_id), int(next_elem_id + 1))
        next_elem_id += 2

        _remove_leaf_edges(int(elem_id), tri_nodes)
        parent_source = list(leaf_source[int(elem_id)])
        leaf_tris.pop(int(elem_id), None)
        leaf_ref_edges.pop(int(elem_id), None)
        leaf_source.pop(int(elem_id), None)

        tri_children[int(elem_id)] = child_ids
        for child_id, (child_tri, child_ref) in zip(child_ids, child_defs):
            leaf_tris[int(child_id)] = np.asarray(child_tri, dtype=np.int64)
            leaf_ref_edges[int(child_id)] = np.asarray(child_ref, dtype=np.int64)
            leaf_source[int(child_id)] = list(parent_source)
            _add_leaf_edges(int(child_id), leaf_tris[int(child_id)])
            tri_parent[int(child_id)] = int(elem_id)
            tri_level[int(child_id)] = int(tri_level.get(int(elem_id), 0)) + 1
            tri_coords[int(child_id)] = np.asarray(np.asarray(node_list, dtype=float)[leaf_tris[int(child_id)]], dtype=float)
            tri_ref_edge_coords[int(child_id)] = np.asarray(
                np.asarray(node_list, dtype=float)[leaf_ref_edges[int(child_id)]],
                dtype=float,
            )
        return child_ids

    def _bisect_leaf(elem_id: int) -> None:
        if int(elem_id) not in leaf_tris:
            return

        ref_nodes = np.asarray(leaf_ref_edges[int(elem_id)], dtype=np.int64)
        edge_key = _edge_key(ref_nodes)
        nbr_ids = _neighbor_ids(int(elem_id), edge_key)
        if len(nbr_ids) > 1:
            raise ValueError("Nonconforming mesh encountered before refinement.")

        if nbr_ids:
            nbr_id = int(nbr_ids[0])
            if int(nbr_id) in leaf_tris:
                nbr_ref_key = _edge_key(np.asarray(leaf_ref_edges[int(nbr_id)], dtype=np.int64))
                if nbr_ref_key != edge_key:
                    _bisect_leaf(int(nbr_id))

        nbr_ids = _neighbor_ids(int(elem_id), edge_key)
        compatible_nbr = None
        if nbr_ids:
            nbr_id = int(nbr_ids[0])
            if int(nbr_id) in leaf_tris:
                nbr_ref_key = _edge_key(np.asarray(leaf_ref_edges[int(nbr_id)], dtype=np.int64))
                if nbr_ref_key == edge_key:
                    compatible_nbr = int(nbr_id)

        if compatible_nbr is not None and compatible_nbr in leaf_tris:
            _split_leaf(int(compatible_nbr))
        _split_leaf(int(elem_id))

    for elem_id in marked_leaf_ids:
        _bisect_leaf(int(elem_id))

    leaf_ids = sorted(int(v) for v in leaf_tris.keys())
    elem_sources = [list(leaf_source[elem_id]) for elem_id in leaf_ids]
    refined = TriMesh(
        nodes=np.asarray(node_list, dtype=float),
        elems=np.asarray([leaf_tris[elem_id] for elem_id in leaf_ids], dtype=np.int64),
        elem_ids=np.asarray(leaf_ids, dtype=np.int64),
        ref_edges=np.asarray([leaf_ref_edges[elem_id] for elem_id in leaf_ids], dtype=np.int64),
        tri_parent=tri_parent,
        tri_children=tri_children,
        tri_level=tri_level,
        tri_coords=tri_coords,
        tri_ref_edge_coords=tri_ref_edge_coords,
        next_elem_id=next_elem_id,
    )
    refined = _compress_active_mesh(refined)
    if return_elem_sources:
        return refined, elem_sources
    return refined


def coarsen_marked_triangles(
    mesh: TriMesh,
    marked_indices: list[int] | np.ndarray,
    *,
    return_elem_sources: bool = False,
) -> TriMesh | tuple[TriMesh, list[list[int]]]:
    """Coarsen marked sibling pairs while preserving a conforming hierarchy.

    The admissibility checks are evaluated against a live working set of active
    leaves, not a frozen snapshot of the input mesh. This lets one accepted
    merge unblock neighboring candidate pairs in the same coarsening pass,
    which is essential for reclaiming larger void regions on adaptive meshes.
    """

    if mesh.elem_ids is None or mesh.ref_edges is None:
        raise ValueError("Coarsening requires mesh hierarchy metadata.")

    marked = {
        int(idx)
        for idx in np.asarray(marked_indices, dtype=np.int64).ravel()
        if 0 <= int(idx) < mesh.num_elems
    }
    if not marked:
        copied = mesh.copy()
        if return_elem_sources:
            return copied, _identity_sources(mesh.num_elems)
        return copied

    leaf_tris = {
        int(elem_id): np.asarray(mesh.elems[i], dtype=np.int64).copy()
        for i, elem_id in enumerate(mesh.elem_ids)
    }
    leaf_ref_edges = {
        int(elem_id): np.asarray(mesh.ref_edges[i], dtype=np.int64).copy()
        for i, elem_id in enumerate(mesh.elem_ids)
    }
    leaf_source = {
        int(elem_id): [int(i)]
        for i, elem_id in enumerate(mesh.elem_ids)
    }
    marked_leaf_ids = {
        int(mesh.elem_ids[int(idx)])
        for idx in marked
    }

    coord_to_node = {_coord_key(pt): int(i) for i, pt in enumerate(mesh.nodes)}

    parent_leaf_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _parent_leaf_data(parent_id: int) -> tuple[np.ndarray, np.ndarray]:
        cached = parent_leaf_cache.get(int(parent_id))
        if cached is not None:
            return cached
        parent_coords = np.asarray(mesh.tri_coords[int(parent_id)], dtype=float)
        parent_ref_coords = np.asarray(mesh.tri_ref_edge_coords[int(parent_id)], dtype=float)
        try:
            parent_nodes = np.asarray([coord_to_node[_coord_key(pt)] for pt in parent_coords], dtype=np.int64)
            parent_ref_nodes = np.asarray([coord_to_node[_coord_key(pt)] for pt in parent_ref_coords], dtype=np.int64)
        except KeyError as exc:
            raise ValueError("Failed to reconstruct parent triangle during coarsening.") from exc
        parent_elem = _orient_ccw(mesh.nodes, parent_nodes[None, :])[0]
        parent_leaf_cache[int(parent_id)] = (np.asarray(parent_elem, dtype=np.int64), np.asarray(parent_ref_nodes, dtype=np.int64))
        return parent_leaf_cache[int(parent_id)]

    def _candidate_parents() -> list[int]:
        candidates: list[tuple[int, int]] = []
        seen: set[int] = set()
        for child_id in sorted(marked_leaf_ids):
            if int(child_id) not in leaf_tris:
                continue
            parent_id = int(mesh.tri_parent.get(int(child_id), -1))
            if parent_id < 0 or parent_id in seen:
                continue
            siblings = mesh.tri_children.get(parent_id)
            if siblings is None or len(siblings) != 2:
                continue
            sibling_ids = tuple(int(v) for v in siblings)
            if not all(sib in leaf_tris for sib in sibling_ids):
                continue
            if not all(sib in marked_leaf_ids for sib in sibling_ids):
                continue
            parent_level = int(mesh.tri_level.get(int(parent_id), 0))
            candidates.append((parent_level, int(parent_id)))
            seen.add(int(parent_id))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return [parent_id for _, parent_id in candidates]

    def _tentative_selected(parents: list[int]) -> set[int]:
        selected = set(int(parent_id) for parent_id in parents)
        while selected:
            removed_children = {
                int(child_id)
                for parent_id in selected
                for child_id in mesh.tri_children[int(parent_id)]
            }
            tentative_ids = sorted((set(leaf_tris.keys()) - removed_children) | selected)
            tentative_tris: dict[int, np.ndarray] = {}
            for elem_id in tentative_ids:
                if int(elem_id) in selected:
                    tentative_tris[int(elem_id)] = _parent_leaf_data(int(elem_id))[0]
                else:
                    tentative_tris[int(elem_id)] = leaf_tris[int(elem_id)]

            invalid: set[int] = set()
            for parent_id in sorted(selected):
                parent_coords = np.asarray(mesh.tri_coords[int(parent_id)], dtype=float)
                parent_corners = {_coord_key(pt) for pt in parent_coords}
                for elem_id, tri_nodes in tentative_tris.items():
                    if int(elem_id) == int(parent_id):
                        continue
                    for node_id in tri_nodes:
                        coord = np.asarray(mesh.nodes[int(node_id)], dtype=float)
                        if _coord_key(coord) in parent_corners:
                            continue
                        if any(
                            _point_on_open_segment(coord, parent_coords[i], parent_coords[(i + 1) % 3])
                            for i in range(3)
                        ):
                            invalid.add(int(parent_id))
                            break
                    if int(parent_id) in invalid:
                        break
            if not invalid:
                return selected
            selected -= invalid
        return set()

    def _apply_parent_merge(parent_id: int) -> None:
        siblings = mesh.tri_children.get(int(parent_id))
        if siblings is None or len(siblings) != 2:
            return
        sibling_ids = tuple(int(v) for v in siblings)
        child_sources: list[int] = []
        for child_id in sibling_ids:
            child_sources.extend(int(src) for src in leaf_source[int(child_id)])
            leaf_tris.pop(int(child_id), None)
            leaf_ref_edges.pop(int(child_id), None)
            leaf_source.pop(int(child_id), None)
            marked_leaf_ids.discard(int(child_id))

        parent_elem, parent_ref_nodes = _parent_leaf_data(int(parent_id))
        leaf_tris[int(parent_id)] = np.asarray(parent_elem, dtype=np.int64)
        leaf_ref_edges[int(parent_id)] = np.asarray(parent_ref_nodes, dtype=np.int64)
        leaf_source[int(parent_id)] = child_sources
        marked_leaf_ids.add(int(parent_id))

    merged_any = False
    while True:
        selected = _tentative_selected(_candidate_parents())
        if not selected:
            break
        for parent_id in sorted(selected, key=lambda item: (-int(mesh.tri_level.get(int(item), 0)), int(item))):
            _apply_parent_merge(int(parent_id))
            merged_any = True

    if not merged_any:
        copied = mesh.copy()
        if return_elem_sources:
            return copied, _identity_sources(mesh.num_elems)
        return copied

    leaf_ids = sorted(int(v) for v in leaf_tris.keys())
    elem_sources = [list(leaf_source[elem_id]) for elem_id in leaf_ids]
    coarsened = TriMesh(
        nodes=mesh.nodes.copy(),
        elems=np.asarray([leaf_tris[elem_id] for elem_id in leaf_ids], dtype=np.int64),
        elem_ids=np.asarray(leaf_ids, dtype=np.int64),
        ref_edges=np.asarray([leaf_ref_edges[elem_id] for elem_id in leaf_ids], dtype=np.int64),
        tri_parent=mesh.tri_parent.copy(),
        tri_children=mesh.tri_children.copy(),
        tri_level=mesh.tri_level.copy(),
        tri_coords={int(k): np.asarray(v, dtype=float).copy() for k, v in mesh.tri_coords.items()},
        tri_ref_edge_coords={
            int(k): np.asarray(v, dtype=float).copy() for k, v in mesh.tri_ref_edge_coords.items()
        },
        next_elem_id=mesh.next_elem_id,
    )
    coarsened = _compress_active_mesh(coarsened)
    if return_elem_sources:
        return coarsened, elem_sources
    return coarsened
