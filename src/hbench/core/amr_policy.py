"""AMR marking and trigger policy (Section 4, Wang et al. 2010)."""
import numpy as np
from scipy.spatial import cKDTree

from ..mesh.geometry import element_centroids
from ..mesh.coarsening import get_coarsenable_groups


def compute_r_amr(
    rmin: float,
    amr_band_scale: float,
) -> float:
    """Compute paper-style AMR-band radius in physical coordinates.

    Paper Section 4 uses a single distance threshold r_AMR. This helper keeps
    that literal form:

      r_AMR = amr_band_scale * rmin
    """
    if rmin <= 0.0 or amr_band_scale <= 0.0:
        return 0.0
    return float(amr_band_scale) * float(rmin)


def select_paper_marks(
    mesh,
    rho: np.ndarray,
    rmin: float,
    rho_s: float,
    amr_band_scale: float,
    coarsen_hysteresis: float = 1.25,
):
    """Deterministic AMR marking per Section 4 of Wang et al. (2010).

    Refinement  -- mark ALL elements that are solid (*rho_e >= rho_s*) or
    within distance *r_AMR* from a solid element.

    Derefinement -- mark ALL coarsenable sibling groups where every child
    is void (*rho_e < rho_s*) and far from any solid element
    (*distance > coarsen_hysteresis * r_AMR*).  The hysteresis factor
    (> 1) prevents refine/coarsen oscillation near the band boundary.
    """
    n_elems = mesh.num_elems
    if n_elems == 0:
        return [], []

    rho = np.clip(np.asarray(rho, dtype=float), 0.0, 1.0)
    centroids = element_centroids(mesh)

    solid = rho >= rho_s
    if np.any(solid):
        tree = cKDTree(centroids[solid])
        dist_to_solid = tree.query(centroids, k=1)[0]
    else:
        dist_to_solid = np.full(n_elems, np.inf, dtype=float)

    r_amr = compute_r_amr(rmin=rmin, amr_band_scale=amr_band_scale)
    r_amr_coarsen = max(float(coarsen_hysteresis), 1.0) * r_amr

    marked_refine = np.flatnonzero(solid | (dist_to_solid <= r_amr)).tolist()

    marked_coarsen: list[list[int]] = []
    coarsenable = get_coarsenable_groups(mesh)
    for grp in coarsenable:
        g = np.asarray(grp, dtype=np.int64)
        if float(np.max(rho[g])) >= rho_s:
            continue
        if bool(np.any(dist_to_solid[g] <= r_amr_coarsen)):
            continue
        marked_coarsen.append([int(e) for e in g.tolist()])

    coarsen_set = {int(e) for grp in marked_coarsen for e in grp}
    marked_refine = [int(e) for e in marked_refine if int(e) not in coarsen_set]

    return marked_refine, marked_coarsen


def should_adapt(
    step: int,
    last_adapt_step: int,
    rel_comp_change: float,
    density_change: float,
    adapt_start_step: int,
    adapt_min_interval: int,
    adapt_max_interval: int,
    comp_tol: float,
    density_tol: float,
) -> tuple[bool, str]:
    """Paper-like trigger logic (Section 4, Wang et al. 2010).

    CASE (i): near-local-minimum state (compliance and density-change stable)
    and min-interval reached.
    CASE (ii): max-interval reached (unconditional, per paper).
    """
    if step < adapt_start_step:
        return False, ""

    since_last = step - last_adapt_step

    # CASE (i): near local minimum + min-interval.
    if (
        since_last >= adapt_min_interval
        and rel_comp_change < comp_tol
        and density_change < density_tol
    ):
        return True, "case_i_comp_stable"

    # CASE (ii): max-interval reached (fallback, per paper).
    if since_last >= adapt_max_interval:
        return True, "case_ii_max_interval"

    return False, ""
