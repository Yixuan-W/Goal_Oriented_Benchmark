"""AMR marking and trigger policy (Section 4, Wang et al. 2010)."""
import numpy as np
from scipy.spatial import cKDTree

from ..mesh.geometry import element_centroids
from ..mesh.coarsening import get_coarsenable_groups


def select_paper_marks(
    mesh,
    rho: np.ndarray,
    rmin: float,
    rho_s: float,
    amr_band_scale: float,
):
    """Deterministic AMR marking per Section 4 of Wang et al. (2010).

    Refinement  -- mark ALL elements that are solid (*rho_e >= rho_s*) or
    within distance *r_AMR = amr_band_scale * rmin* from a solid element.

    Derefinement -- mark ALL coarsenable sibling groups where every child
    is void (*rho_e < rho_s*) and far from any solid element
    (*distance > r_AMR*).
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

    r_amr = max(1e-12, amr_band_scale * rmin)

    marked_refine = np.flatnonzero(solid | (dist_to_solid <= r_amr)).tolist()

    marked_coarsen: list[list[int]] = []
    coarsenable = get_coarsenable_groups(mesh)
    for grp in coarsenable:
        g = np.asarray(grp, dtype=np.int64)
        if float(np.max(rho[g])) >= rho_s:
            continue
        if float(np.min(dist_to_solid[g])) <= r_amr:
            continue
        marked_coarsen.append([int(e) for e in g.tolist()])

    coarsen_set = {int(e) for grp in marked_coarsen for e in grp}
    marked_refine = [int(e) for e in marked_refine if int(e) not in coarsen_set]

    return marked_refine, marked_coarsen


def should_adapt(
    step: int,
    last_adapt_step: int,
    rel_comp_change: float,
    adapt_start_step: int,
    adapt_min_interval: int,
    adapt_max_interval: int,
    comp_tol: float,
) -> bool:
    """Trigger logic: CASE (i) compliance stabilised after min-interval;
    CASE (ii) max-interval reached."""
    if step < adapt_start_step:
        return False

    since_last = step - last_adapt_step

    if since_last >= adapt_min_interval and rel_comp_change < comp_tol:
        return True

    if since_last >= adapt_max_interval:
        return True

    return False
