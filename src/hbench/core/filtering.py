"""Sensitivity filtering (Eq. 5, Wang et al. 2010)."""
import numpy as np
from scipy.spatial import cKDTree

from ..mesh.geometry import element_centroids


_WARNED_SMALL_RMIN: set[tuple[float, float]] = set()


def filter_sensitivities(
    mesh,
    rho: np.ndarray,
    dc: np.ndarray,
    rmin: float,
    elem_areas: np.ndarray,
) -> np.ndarray:
    """Mesh-aware sensitivity filter with area weighting for nonuniform
    meshes. Implements Eq. 5 from Wang et al. (2010):
      dc_hat[e] = (1/rho[e]) * sum_d(rho[d] * H_ed * V_d * dc[d]) /
                             sum_d(H_ed * V_d).
    Warns when *rmin* is smaller than the minimum element size (filter
    effectively deactivated on coarse elements)."""
    if rmin <= 0.0:
        return dc

    centroids = element_centroids(mesh)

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

        vol_w = w * elem_areas[nb]
        rho_nb = np.maximum(rho[nb], 1e-3)
        rho_e = max(float(rho[i]), 1e-3)
        num = np.sum(vol_w * rho_nb * dc[nb])
        den = max(eps, np.sum(vol_w))
        dc_f[i] = (num / den) / rho_e

    return dc_f
