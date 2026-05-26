"""Density sensitivity filtering for the ATOPT benchmark.

Implements the sensitivity filter from Bruggi & Verani (2011) Eq. (9):

    G̃(T; U, ρ) = [Σ_{T̃} K(T,T̃) ∫_{T̃} ρ G(T̃;U,ρ) dx]
                / [∫_T ρ Σ_{T̃} K(T,T̃) dx]

where K(T,T̃) = max(0, r − dist(T,T̃)) and dist(T,T̃) is the
Euclidean distance between the CENTROIDS of triangles T and T̃
(paper Section 3.1: "the distance between the centers of the triangles").

Discrete realization
--------------------
The FE solver returns ``dc[T] = ∫_T dC/dρ dx`` as an **element-integrated**
quantity because ``K_T^0 = ∫_T B^T D B dx`` already contains the area
integration.  With ρ piecewise-constant per element and the raw pointwise
sensitivity G(T̃; U, ρ) constant on T̃, paper Eq. (9) reduces to

    ∫_{T̃} ρ G dx = ρ_{T̃} · dc[T̃],     ∫_T ρ Σ_{T̃} K dx = ρ_T · V_T · Σ_{T̃} K,

so the pointwise filtered sensitivity on T is

    G̃(T) = [Σ_j w_ij ρ_j dc_j] / [ρ_i · V_i · Σ_j w_ij].

The optimizer (MMA) consumes element-integrated sensitivities, so we
return V_T · G̃(T); the V_T factor cancels exactly and we obtain the
area-free paper-literal expression

    dĉ_i = [Σ_j w_ij ρ_j dc_j] / [ρ_i · Σ_j w_ij].

On uniform meshes this matches Sigmund's 99-line convention
``dcn(i) = Σ H ρ dc / (ρ_i Σ H)`` term-for-term.

Notes
-----
* The filter is intentionally inactive when r < centroid-to-centroid
  distances between adjacent elements (coarse meshes).  This is the
  paper's described and expected behaviour for the first 1–2 adaptive
  loops of Example 4 (Section 4.4).
* When a neighbour set collapses to the element itself (self-only
  stencil), the single weight ``w_ii = r`` makes the expression reduce
  exactly to the raw integrated sensitivity ``dc_i``. The code still
  keeps an explicit zero-weight fallback for numerical safety.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .mesh import triangle_centroids


def filter_sensitivities(
    mesh,
    rho: np.ndarray,
    dc: np.ndarray,
    rmin: float,
    *,
    rho_min: float = 1e-3,
) -> np.ndarray:
    """Filter element-integrated compliance derivatives (paper Eq. 9).

    Parameters
    ----------
    mesh:
        Triangular mesh object (must expose ``.nodes`` and ``.elems``).
    rho:
        Current density field, shape ``(n_elems,)``.
    dc:
        Raw element-integrated sensitivity field ``dc[T] = ∫_T dC/dρ dx``,
        shape ``(n_elems,)``.
    rmin:
        Filter radius r (in the same length units as the mesh coordinates).
    rho_min:
        Lower bound applied to densities before division to avoid 0/0.

    Returns
    -------
    dc_f : np.ndarray
        Filtered integrated sensitivities, same shape as ``dc``.
    """
    if rmin <= 0.0:
        return dc.copy()

    centroids = triangle_centroids(mesh)
    n = mesh.num_elems

    rho_f = np.maximum(np.asarray(rho, dtype=float), max(float(rho_min), 1e-12))
    dc_arr = np.asarray(dc, dtype=float)
    dc_f = np.empty(n, dtype=float)

    tree = cKDTree(centroids)
    # Each element's support: all centroids within radius rmin.
    # (Includes the element itself, since dist(i,i)=0 < rmin.)
    idx_all = tree.query_ball_point(centroids, r=float(rmin))

    for i, idx in enumerate(idx_all):
        nb = np.asarray(idx, dtype=np.int64)

        # Centroid-to-centroid distances (paper's dist(T, T̃) definition)
        diff = centroids[nb] - centroids[i]
        dist = np.sqrt(np.sum(diff * diff, axis=1))

        # Filter kernel weights: w_j = max(0, r − dist(i,j))
        w = np.maximum(0.0, float(rmin) - dist)
        sum_w = float(np.sum(w))

        if sum_w < 1e-30:
            # Degenerate: no support at all — pass through unchanged
            dc_f[i] = dc_arr[i]
            continue

        # Paper-literal Eq. (9) in the integrated-dc convention:
        #   dĉ_i = [Σ_j w_ij ρ_j dc_j] / [ρ_i · Σ_j w_ij]
        num = float(np.dot(w, rho_f[nb] * dc_arr[nb]))
        dc_f[i] = num / (float(rho_f[i]) * sum_w)

    return dc_f
