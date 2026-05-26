"""Triangular mesh tools for the ATOPT benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field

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
    )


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


def _generate_seed_mesh(problem: AtoptProblem, spec: MeshSpec) -> TriMesh:
    """Generate the coarse seed mesh associated with one mesh specification."""

    if problem.domain_kind == "rectangle":
        x = np.linspace(0.0, float(problem.width), int(spec.nx) + 1)
        y = np.linspace(0.0, float(problem.height), int(spec.ny) + 1)
        return _build_mesh_from_grid(problem, x, y)

    if problem.domain_kind == "l_shape":
        if problem.notch_origin is None:
            raise ValueError("L-shaped problem requires notch_origin.")
        if int(spec.num_triangles) % 2 != 0:
            raise ValueError("Triangular mesh target must be even.")

        cells = int(spec.num_triangles) // 2
        h = np.sqrt(float(problem.area) / max(float(cells), 1.0))
        nx0, ny0 = problem.notch_origin
        spans = np.array([nx0, float(problem.width) - float(nx0), ny0, float(problem.height) - float(ny0)], dtype=float)
        counts = np.rint(spans / max(h, 1e-14)).astype(int)
        if np.any(counts <= 0):
            raise ValueError("Invalid L-shaped seed mesh counts derived from the target size.")
        if not np.allclose(spans, counts * h, atol=1e-8, rtol=1e-8):
            raise ValueError(
                "L-shaped problem seed mesh is not compatible with a uniform block decomposition "
                f"for target size {spec.display_name}."
            )

        left_cols, right_cols, bottom_rows, top_rows = (int(v) for v in counts)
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
        return _build_mesh_from_grid(problem, x, y)

    raise ValueError(f"Unsupported domain kind '{problem.domain_kind}'.")


def _uniform_refinement_steps(base_elements: int, target_elements: int) -> int | None:
    if int(target_elements) < int(base_elements) or int(target_elements) % int(base_elements) != 0:
        return None
    ratio = int(target_elements) // int(base_elements)
    if ratio <= 0 or ratio & (ratio - 1):
        return None
    return int(ratio.bit_length() - 1)


def generate_problem_mesh(problem: AtoptProblem, spec: MeshSpec) -> TriMesh:
    """Generate the initial or fixed mesh for one ATOPT problem."""

    base_mesh = _generate_seed_mesh(problem, problem.initial_mesh)
    if spec == problem.initial_mesh:
        return base_mesh

    steps = _uniform_refinement_steps(base_mesh.num_elems, spec.num_triangles)
    if steps is not None:
        mesh = base_mesh
        for _ in range(steps):
            mesh = refine_marked_triangles(mesh, np.arange(mesh.num_elems, dtype=np.int64))
        return mesh

    return _generate_seed_mesh(problem, spec)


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

    node_list = mesh.nodes.tolist()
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
    """Coarsen sibling pairs conservatively while preserving the hierarchy."""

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

    leaf_id_to_index = {int(elem_id): int(i) for i, elem_id in enumerate(mesh.elem_ids)}
    candidate_parents: set[int] = set()
    for elem_idx in marked:
        child_id = int(mesh.elem_ids[elem_idx])
        parent_id = int(mesh.tri_parent.get(child_id, -1))
        if parent_id < 0:
            continue
        siblings = mesh.tri_children.get(parent_id)
        if siblings is None or len(siblings) != 2:
            continue
        sib_idx = [leaf_id_to_index.get(int(s), -1) for s in siblings]
        if all(idx >= 0 for idx in sib_idx) and all(idx in marked for idx in sib_idx):
            candidate_parents.add(parent_id)

    if not candidate_parents:
        copied = mesh.copy()
        if return_elem_sources:
            return copied, _identity_sources(mesh.num_elems)
        return copied

    neighbors = {int(i): set() for i in range(mesh.num_elems)}
    for adj in build_edge_table(mesh).values():
        if len(adj) != 2:
            continue
        e0 = int(adj[0]["triangle"])
        e1 = int(adj[1]["triangle"])
        neighbors[e0].add(e1)
        neighbors[e1].add(e0)

    selected_parents: list[int] = []
    for parent_id in sorted(candidate_parents):
        siblings = tuple(int(v) for v in mesh.tri_children[parent_id])
        sib_idx = [leaf_id_to_index[int(s)] for s in siblings]
        sib_levels = [int(mesh.tri_level.get(int(s), 0)) for s in siblings]
        if min(sib_levels) != max(sib_levels):
            continue
        level_here = sib_levels[0]
        sibling_set = set(siblings)
        incompatible = False
        for elem_idx in sib_idx:
            for nbr in neighbors[elem_idx]:
                nbr_id = int(mesh.elem_ids[nbr])
                if nbr_id in sibling_set:
                    continue
                if int(mesh.tri_level.get(nbr_id, 0)) > level_here:
                    incompatible = True
                    break
            if incompatible:
                break
        if incompatible:
            continue

        parent_coords = np.asarray(mesh.tri_coords[parent_id], dtype=float)
        parent_corners = {_coord_key(pt) for pt in parent_coords}
        for elem_idx, elem_id in enumerate(mesh.elem_ids):
            if int(elem_id) in sibling_set:
                continue
            tri_nodes = mesh.elems[elem_idx]
            for node_id in tri_nodes:
                coord = np.asarray(mesh.nodes[int(node_id)], dtype=float)
                if _coord_key(coord) in parent_corners:
                    continue
                if any(
                    _point_on_open_segment(coord, parent_coords[i], parent_coords[(i + 1) % 3])
                    for i in range(3)
                ):
                    incompatible = True
                    break
            if incompatible:
                break
        if not incompatible:
            selected_parents.append(parent_id)

    if not selected_parents:
        copied = mesh.copy()
        if return_elem_sources:
            return copied, _identity_sources(mesh.num_elems)
        return copied

    coord_to_node = {_coord_key(pt): int(i) for i, pt in enumerate(mesh.nodes)}
    removed_leaf_ids = {
        int(child_id)
        for parent_id in selected_parents
        for child_id in mesh.tri_children[parent_id]
    }

    new_elems: list[np.ndarray] = []
    new_ref_edges: list[np.ndarray] = []
    new_elem_ids: list[int] = []
    elem_sources: list[list[int]] = []

    for elem_idx, elem_id in enumerate(mesh.elem_ids):
        if int(elem_id) in removed_leaf_ids:
            continue
        new_elems.append(np.asarray(mesh.elems[elem_idx], dtype=np.int64).copy())
        new_ref_edges.append(np.asarray(mesh.ref_edges[elem_idx], dtype=np.int64).copy())
        new_elem_ids.append(int(elem_id))
        if return_elem_sources:
            elem_sources.append([int(elem_idx)])

    for parent_id in selected_parents:
        parent_coords = np.asarray(mesh.tri_coords[parent_id], dtype=float)
        parent_ref_coords = np.asarray(mesh.tri_ref_edge_coords[parent_id], dtype=float)
        try:
            parent_nodes = np.asarray([coord_to_node[_coord_key(pt)] for pt in parent_coords], dtype=np.int64)
            parent_ref_nodes = np.asarray([coord_to_node[_coord_key(pt)] for pt in parent_ref_coords], dtype=np.int64)
        except KeyError as exc:
            raise ValueError("Failed to reconstruct parent triangle during coarsening.") from exc

        parent_elem = _orient_ccw(mesh.nodes, parent_nodes[None, :])[0]
        new_elems.append(parent_elem)
        new_ref_edges.append(parent_ref_nodes)
        new_elem_ids.append(int(parent_id))
        if return_elem_sources:
            elem_sources.append([leaf_id_to_index[int(v)] for v in mesh.tri_children[parent_id]])

    coarsened = TriMesh(
        nodes=mesh.nodes.copy(),
        elems=np.asarray(new_elems, dtype=np.int64),
        elem_ids=np.asarray(new_elem_ids, dtype=np.int64),
        ref_edges=np.asarray(new_ref_edges, dtype=np.int64),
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
