"""Sensitivity filtering (Eq. 5, Wang et al. 2010)."""
import numpy as np
from scipy.spatial import cKDTree

from ..mesh.geometry import element_centroids


def filter_sensitivities(
    mesh,
    rho: np.ndarray,
    dc: np.ndarray,
    rmin: float,
    elem_areas: np.ndarray,
) -> np.ndarray:
    """Mesh-aware sensitivity filter with area weighting for nonuniform
    meshes.  Warns when *rmin* is smaller than the minimum element size
    (filter effectively deactivated on coarse elements)."""
    if rmin <= 0.0:
        return dc

    centroids = element_centroids(mesh)

    min_h = float(np.sqrt(np.min(elem_areas)))
    if rmin < min_h:
        print(
            f"  [WARNING] Filter radius rmin={rmin:.4f} < min element size "
            f"h_min={min_h:.4f}; filter may be inactive on coarse elements."
        )

    tree = cKDTree(centroids)
    dc_f = np.zeros_like(dc, dtype=float)
    eps = 1e-12

    for i, c in enumerate(centroids):
        idx = tree.query_ball_point(c, r=rmin)
        if not idx:
            dc_f[i] = dc[i]
            continue

        nb = np.asarray(idx, dtype=np.int64)
        dist = np.linalg.norm(centroids[nb] - c, axis=1)
        w = np.maximum(0.0, rmin - dist)

        vol_w = w * elem_areas[nb]
        num = np.sum(vol_w * rho[nb] * dc[nb])
        den = max(eps, max(rho[i], 1e-3) * np.sum(vol_w))
        dc_f[i] = num / den

    return dc_f
