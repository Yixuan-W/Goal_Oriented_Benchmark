"""Optimality Criteria (OC) update for SIMP density field."""
import numpy as np


def oc_update(
    rho: np.ndarray,
    dc: np.ndarray,
    areas: np.ndarray,
    volfrac_target: float,
    move: float = 0.08,
    rho_min: float = 1e-3,
) -> np.ndarray:
    """Bisection-based OC update."""
    l1, l2 = 0.0, 1e9
    rho_new = rho.copy()

    for _ in range(100):
        lmid = 0.5 * (l1 + l2)
        ratio = -dc / (lmid + 1e-30)
        ratio = np.maximum(ratio, 1e-30)

        candidate = rho * np.sqrt(ratio)
        candidate = np.minimum(rho + move, np.maximum(rho - move, candidate))
        candidate = np.clip(candidate, rho_min, 1.0)

        vol_num = float(np.sum(candidate * areas))
        vol_den = max(float(np.sum(areas)), 1e-14)
        if vol_num / vol_den > volfrac_target:
            l1 = lmid
        else:
            l2 = lmid

        rho_new = candidate
        if (l2 - l1) / (l2 + l1 + 1e-30) < 1e-3:
            break

    return rho_new
