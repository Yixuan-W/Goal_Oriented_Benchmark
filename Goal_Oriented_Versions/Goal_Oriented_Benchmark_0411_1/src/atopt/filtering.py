"""Density sensitivity filtering for the ATOPT benchmark."""
import numpy as np
from scipy.spatial import cKDTree

from .mesh import triangle_centroids


_WARNED_SMALL_RMIN: set[tuple[float, float]] = set()


def _point_to_triangles_distance(
    point: np.ndarray,
    triangles: np.ndarray,
    *,
    tol: float = 1e-12,
) -> np.ndarray:
    """Return distances from one point to a batch of 2D triangles."""

    tris = np.asarray(triangles, dtype=float)
    if tris.size == 0:
        return np.empty(0, dtype=float)

    p = np.asarray(point, dtype=float)
    tri_next = np.roll(tris, -1, axis=1)
    edge_vec = tri_next - tris
    rel = p[None, None, :] - tris
    cross = edge_vec[..., 0] * rel[..., 1] - edge_vec[..., 1] * rel[..., 0]
    inside = np.all(cross >= -tol, axis=1) | np.all(cross <= tol, axis=1)

    seg_len_sq = np.sum(edge_vec * edge_vec, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.sum(rel * edge_vec, axis=2) / np.maximum(seg_len_sq, 1e-30)
    t = np.clip(t, 0.0, 1.0)
    proj = tris + t[..., None] * edge_vec
    dist = np.linalg.norm(proj - p[None, None, :], axis=2).min(axis=1)
    dist[inside] = 0.0
    return dist


def filter_sensitivities(
    mesh,
    rho: np.ndarray,
    dc: np.ndarray,
    rmin: float,
    elem_areas: np.ndarray,
    *,
    rho_min: float = 1e-3,
) -> np.ndarray:
    """Filter element-integrated compliance derivatives on nonuniform meshes.

    The FE routine returns ``dc`` as an element-integrated derivative, i.e.
    ``dc[T] = -int_T p rho^(p-1) eps(U):eps(U) dx``. To avoid double-counting
    adaptive element areas, we filter the corresponding sensitivity density and
    then rescale it back to the current element area:

      dc_hat[e] = (V_e / rho[e]) * sum_d(H_ed * rho[d] * dc[d]) /
                  sum_d(H_ed * V_d)

    where ``V_e`` is the area of the current triangle and ``H_ed`` is the
    paper's radius kernel. This collapses to the standard density filter on
    uniform meshes while staying consistent with the integrated FE sensitivity
    used in the optimizer.

    A warning is emitted when ``rmin`` is smaller than the minimum element
    size, because the filter support may become very local on coarse meshes.
    """
    if rmin <= 0.0:
        return dc

    centroids = triangle_centroids(mesh)
    tri_pts = np.asarray(mesh.nodes[mesh.elems], dtype=float)
    cover_radii = np.max(
        np.linalg.norm(tri_pts - centroids[:, None, :], axis=2),
        axis=1,
    )

    min_h = float(np.sqrt(np.min(elem_areas)))
    warn_key = (round(float(rmin), 6), round(float(min_h), 6))
    if rmin < min_h and warn_key not in _WARNED_SMALL_RMIN:
        _WARNED_SMALL_RMIN.add(warn_key)
        ratio = float(rmin) / max(min_h, 1e-30)
        print(
            f"  [WARNING] Filter radius rmin={rmin:.4f} < min element size "
            f"h_min={min_h:.4f} (rmin/h_min={ratio:.2f}); "
            f"filter support may be very local on coarse elements."
        )

    tree = cKDTree(centroids)
    dc_f = np.zeros_like(dc, dtype=float)
    eps = 1e-12

    # Prefilter candidates by a conservative centroid radius, then keep only
    # triangles whose polygon lies within the centroid-centered filter ball.
    search_radius = float(rmin) + float(np.max(cover_radii))
    idx_all = tree.query_ball_point(centroids, r=search_radius)

    for i, idx in enumerate(idx_all):
        if not idx:
            dc_f[i] = dc[i]
            continue

        nb = np.asarray(idx, dtype=np.int64)
        dist = _point_to_triangles_distance(centroids[i], tri_pts[nb])
        support = dist <= float(rmin) + 1e-12
        if not np.any(support):
            dc_f[i] = dc[i]
            continue
        nb = nb[support]
        dist = dist[support]
        w = np.maximum(0.0, rmin - dist)

        rho_floor = max(float(rho_min), 1e-12)
        rho_nb = np.maximum(rho[nb], rho_floor)
        rho_e = max(float(rho[i]), rho_floor)
        num = np.sum(w * rho_nb * dc[nb])
        den = max(eps, np.sum(w * elem_areas[nb]))
        dc_f[i] = float((float(elem_areas[i]) / rho_e) * (num / den))

    return dc_f
