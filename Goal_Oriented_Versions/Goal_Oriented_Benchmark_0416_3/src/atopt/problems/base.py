"""Shared problem data structures for the ATOPT benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeshSpec:
    """Structured seed used to generate an initial/fixed triangular mesh."""

    nx: int
    ny: int
    label: str | None = None

    @property
    def num_triangles(self) -> int:
        return 2 * int(self.nx) * int(self.ny)

    @property
    def display_name(self) -> str:
        return self.label or f"{self.num_triangles}"


def near_isotropic_mesh_spec(
    num_triangles: int,
    width: float,
    height: float,
    *,
    label: str | None = None,
) -> MeshSpec:
    """Return the structured mesh with this triangle count closest to square cells.

    The paper reports fixed-grid sizes only by total element count. For the
    structured triangle grids used here, many ``(nx, ny)`` pairs can realize
    the same triangle count ``2 * nx * ny``. We choose the factorization whose
    underlying tensor-product cells are closest to isotropic in physical space,
    and break ties in favour of more rows so short vertical load segments are
    not under-resolved.
    """

    total = int(num_triangles)
    if total <= 0 or total % 2 != 0:
        raise ValueError(f"num_triangles must be a positive even integer, got {num_triangles!r}.")
    if float(width) <= 0.0 or float(height) <= 0.0:
        raise ValueError("width and height must be positive.")

    num_rects = total // 2
    target_ratio = float(width) / float(height)
    best_spec: tuple[float, int, int] | None = None
    for nx in range(1, int(np.sqrt(num_rects)) + 1):
        if num_rects % nx != 0:
            continue
        ny = num_rects // nx
        for cand_nx, cand_ny in ((nx, ny), (ny, nx)):
            ratio = float(cand_nx) / float(cand_ny)
            score = abs(np.log(ratio) - np.log(target_ratio))
            candidate = (score, -int(cand_ny), int(cand_nx))
            if best_spec is None or candidate < best_spec:
                best_spec = candidate

    if best_spec is None:
        raise RuntimeError(f"Failed to derive a structured mesh for {num_triangles} triangles.")

    _, neg_ny, nx = best_spec
    ny = -neg_ny
    return MeshSpec(nx=int(nx), ny=int(ny), label=label)


@dataclass(frozen=True)
class Segment:
    """Closed line segment in 2D."""

    start: tuple[float, float]
    end: tuple[float, float]


@dataclass(frozen=True)
class DimensionSpec:
    """Dimension annotation for the problem-setup figure."""

    start: tuple[float, float]
    end: tuple[float, float]
    label: str
    offset: tuple[float, float] = (0.0, 0.0)
    text_offset: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class PaperTableRow:
    """Published Table 1 reference values for one grid configuration."""

    grid: str
    initial_elements: int
    final_elements: int
    gC: float
    gq: float
    cost_index: float

    @property
    def elements_display(self) -> str:
        if int(self.initial_elements) == int(self.final_elements):
            return str(int(self.final_elements))
        return f"{int(self.initial_elements)} -> {int(self.final_elements)}"


@dataclass(frozen=True)
class AtoptProblem:
    """Problem definition for one ATOPT example."""

    name: str
    title: str
    domain_kind: str
    width: float
    height: float
    volume_fraction: float
    filter_radius: float
    initial_mesh: MeshSpec
    fixed_meshes: tuple[MeshSpec, ...]
    clamp_segments: tuple[Segment, ...]
    load_segment: Segment
    setup_dimensions: tuple[DimensionSpec, ...]
    young_modulus: float = 1.0
    poisson_ratio: float = 0.3
    thickness: float = 1.0
    traction: tuple[float, float] = (0.0, -1.0)
    notch_origin: tuple[float, float] | None = None
    paper_adaptive_mesh_sequence: tuple[int, ...] = ()
    paper_table_rows: tuple[PaperTableRow, ...] = ()

    def get_material_props(self) -> tuple[float, float]:
        return float(self.young_modulus), float(self.poisson_ratio)

    @property
    def area(self) -> float:
        if self.domain_kind == "rectangle":
            return float(self.width) * float(self.height)
        if self.domain_kind == "l_shape":
            if self.notch_origin is None:
                raise ValueError("L-shaped problem requires notch_origin.")
            nx, ny = self.notch_origin
            return float(self.width) * float(self.height) - (float(self.width) - float(nx)) * (float(self.height) - float(ny))
        raise ValueError(f"Unsupported domain kind '{self.domain_kind}'.")

    @property
    def polygon(self) -> tuple[tuple[float, float], ...]:
        if self.domain_kind == "rectangle":
            return (
                (0.0, 0.0),
                (self.width, 0.0),
                (self.width, self.height),
                (0.0, self.height),
            )
        if self.domain_kind == "l_shape":
            if self.notch_origin is None:
                raise ValueError("L-shaped problem requires notch_origin.")
            nx, ny = self.notch_origin
            return (
                (0.0, 0.0),
                (self.width, 0.0),
                (self.width, ny),
                (nx, ny),
                (nx, self.height),
                (0.0, self.height),
            )
        raise ValueError(f"Unsupported domain kind '{self.domain_kind}'.")

    def point_in_domain(self, points: np.ndarray, tol: float = 1e-10) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        x = pts[:, 0]
        y = pts[:, 1]
        inside = (
            (x >= -tol)
            & (x <= float(self.width) + tol)
            & (y >= -tol)
            & (y <= float(self.height) + tol)
        )
        if self.domain_kind == "l_shape":
            nx, ny = self.notch_origin or (0.0, 0.0)
            inside &= ~((x > float(nx) + tol) & (y > float(ny) + tol))
        return inside

    def boundary_segments(self) -> tuple[Segment, ...]:
        pts = self.polygon
        return tuple(
            Segment(start=pts[i], end=pts[(i + 1) % len(pts)])
            for i in range(len(pts))
        )

    def _points_on_segment(
        self,
        points: np.ndarray,
        segment: Segment,
        tol: float = 1e-9,
    ) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        p0 = np.asarray(segment.start, dtype=float)
        p1 = np.asarray(segment.end, dtype=float)
        vec = p1 - p0
        rel = pts - p0
        cross = np.abs(vec[0] * rel[:, 1] - vec[1] * rel[:, 0])
        dot = rel[:, 0] * vec[0] + rel[:, 1] * vec[1]
        seg_len_sq = float(vec @ vec)
        return (
            (cross <= tol * max(np.sqrt(seg_len_sq), 1.0))
            & (dot >= -tol)
            & (dot <= seg_len_sq + tol)
        )

    def get_fixed_dofs(self, nodes: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        fixed_nodes = np.zeros(len(nodes), dtype=bool)
        for seg in self.clamp_segments:
            fixed_nodes |= self._points_on_segment(nodes, seg, tol=tol)
        idx = np.flatnonzero(fixed_nodes)
        dofs = np.empty(2 * len(idx), dtype=np.int64)
        dofs[0::2] = 2 * idx
        dofs[1::2] = 2 * idx + 1
        return dofs

    def _segment_overlap_params(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        segment: Segment,
        tol: float = 1e-9,
    ) -> tuple[float, float] | None:
        """Return the parameter interval where a segment overlaps the edge."""

        p0 = np.asarray(p0, dtype=float)
        p1 = np.asarray(p1, dtype=float)
        s0 = np.asarray(segment.start, dtype=float)
        s1 = np.asarray(segment.end, dtype=float)

        edge_vec = p1 - p0
        seg_vec = s1 - s0
        edge_len_sq = float(edge_vec @ edge_vec)
        seg_len_sq = float(seg_vec @ seg_vec)
        if edge_len_sq <= tol or seg_len_sq <= tol:
            return None

        cross0 = abs(edge_vec[0] * (s0[1] - p0[1]) - edge_vec[1] * (s0[0] - p0[0]))
        cross1 = abs(edge_vec[0] * (s1[1] - p0[1]) - edge_vec[1] * (s1[0] - p0[0]))
        parallel = abs(edge_vec[0] * seg_vec[1] - edge_vec[1] * seg_vec[0])
        if cross0 > tol * max(np.sqrt(edge_len_sq), 1.0):
            return None
        if cross1 > tol * max(np.sqrt(edge_len_sq), 1.0):
            return None
        if parallel > tol * max(np.sqrt(edge_len_sq * seg_len_sq), 1.0):
            return None

        t0 = float(((s0 - p0) @ edge_vec) / edge_len_sq)
        t1 = float(((s1 - p0) @ edge_vec) / edge_len_sq)
        a = max(0.0, min(t0, t1))
        b = min(1.0, max(t0, t1))
        if b - a <= tol:
            return None
        return float(a), float(b)

    def natural_boundary_tractions_on_edge(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        tol: float = 1e-9,
    ) -> tuple[tuple[np.ndarray, float, float], ...]:
        """Return natural-boundary traction pieces on a boundary edge.

        Dirichlet-covered portions are excluded. Loaded portions carry the
        prescribed traction, while uncovered natural-boundary portions carry
        zero traction.
        """

        def _subtract_interval_list(
            intervals: list[tuple[float, float]],
            cut: tuple[float, float],
        ) -> list[tuple[float, float]]:
            cut_a, cut_b = cut
            out: list[tuple[float, float]] = []
            for start, end in intervals:
                left_a = float(start)
                left_b = min(float(end), float(cut_a))
                if left_b - left_a > tol:
                    out.append((left_a, left_b))
                right_a = max(float(start), float(cut_b))
                right_b = float(end)
                if right_b - right_a > tol:
                    out.append((right_a, right_b))
            return out

        is_boundary_edge = any(
            self._segment_overlap_params(p0, p1, seg, tol=tol) is not None
            for seg in self.boundary_segments()
        )
        if not is_boundary_edge:
            return ()

        natural_intervals: list[tuple[float, float]] = [(0.0, 1.0)]
        for seg in self.clamp_segments:
            overlap = self._segment_overlap_params(p0, p1, seg, tol=tol)
            if overlap is None:
                continue
            natural_intervals = _subtract_interval_list(natural_intervals, overlap)
            if not natural_intervals:
                return ()

        load_overlap = self._segment_overlap_params(p0, p1, self.load_segment, tol=tol)
        pieces: list[tuple[np.ndarray, float, float]] = []
        zero_traction = np.zeros(2, dtype=float)
        applied_traction = np.asarray(self.traction, dtype=float)

        for interval in natural_intervals:
            remaining = [interval]
            if load_overlap is not None:
                load_a = max(float(interval[0]), float(load_overlap[0]))
                load_b = min(float(interval[1]), float(load_overlap[1]))
                if load_b - load_a > tol:
                    pieces.append((applied_traction, float(load_a), float(load_b)))
                    remaining = _subtract_interval_list(remaining, (load_a, load_b))
            for free_a, free_b in remaining:
                if free_b - free_a > tol:
                    pieces.append((zero_traction, float(free_a), float(free_b)))

        return tuple(pieces)

    def traction_on_edge(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        tol: float = 1e-9,
    ) -> tuple[np.ndarray, float, float] | None:
        overlap = self._segment_overlap_params(p0, p1, self.load_segment, tol=tol)
        if overlap is None:
            return None
        a, b = overlap
        return np.asarray(self.traction, dtype=float), float(a), float(b)
