"""Density sensitivity filtering for the ATOPT benchmark."""
import numpy as np
from scipy.spatial import cKDTree

from .mesh import triangle_centroids


_WARNED_SMALL_RMIN: set[tuple[float, float]] = set()


def filter_sensitivities(
    mesh,
    rho: np.ndarray,
    dc: np.ndarray,
    rmin: float,
    elem_areas: np.ndarray,
) -> np.ndarray:
    """Filter element-integrated compliance derivatives on nonuniform meshes.

    The FE solve returns ``dc`` as the derivative of compliance with respect to
    the element density variable, so each entry already contains one factor of
    the local element area. To match the paper's area-weighted filter without
    double-counting that area on adaptive meshes, we average the density-scaled
    element derivatives over the neighborhood and then rescale by the area of
    the current element:

      dc_hat[e] = (V_e / rho[e]) * sum_d(rho[d] * H_ed * dc[d]) /
                                   sum_d(H_ed * V_d)

    For uniform meshes this reduces to the standard element-wise sensitivity
    filter. A warning is emitted when ``rmin`` is smaller than the minimum
    element size, because filtering is then effectively inactive on coarse
    elements.
    """
    if rmin <= 0.0:
        return dc

    centroids = triangle_centroids(mesh)

    min_h = float(np.sqrt(np.min(elem_areas)))
    warn_key = (round(float(rmin), 6), round(float(min_h), 6))
    if rmin < min_h and warn_key not in _WARNED_SMALL_RMIN:
        _WARNED_SMALL_RMIN.add(warn_key)
        ratio = float(rmin) / max(min_h, 1e-30)
        print(
            f"  [WARNING] Filter radius rmin={rmin:.4f} < min element size "
            f"h_min={min_h:.4f} (rmin/h_min={ratio:.2f}); "
            f"filter may be inactive on coarse elements."
        )

    tree = cKDTree(centroids)
    dc_f = np.zeros_like(dc, dtype=float)
    eps = 1e-12

    # Batch radius queries for all centroids (one tree call instead of N)
    idx_all = tree.query_ball_point(centroids, r=rmin)

    for i, idx in enumerate(idx_all):
        if not idx:
            dc_f[i] = dc[i]
            continue

        nb = np.asarray(idx, dtype=np.int64)
        dist = np.linalg.norm(centroids[nb] - centroids[i], axis=1)
        w = np.maximum(0.0, rmin - dist)

        rho_nb = np.maximum(rho[nb], 1e-3)
        rho_e = max(float(rho[i]), 1e-3)
        num = np.sum(w * rho_nb * dc[nb])
        den = max(eps, np.sum(w * elem_areas[nb]))
        dc_f[i] = float(elem_areas[i]) * (num / den) / rho_e

    return dc_f
