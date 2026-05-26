"""Marking rules for ATOPT refinement and coarsening."""

from __future__ import annotations

import numpy as np


def mark_refinement(
    indicators: np.ndarray,
    theta: float,
    *,
    eligible: np.ndarray | None = None,
    target_total: float | None = None,
) -> np.ndarray:
    """Greedy Dörfler-style bulk marking for refinement.

    When ``eligible`` is provided, the Dörfler threshold is evaluated only over
    that subset. This is useful for the paper's two-pass compliance marking,
    where the second pass is applied to elements not already selected by the
    first one. ``target_total`` can be used to keep the threshold tied to the
    original indicator mass even when the candidate set has been restricted.
    """

    vals = np.maximum(np.asarray(indicators, dtype=float), 0.0)
    if eligible is None:
        eligible_mask = np.ones_like(vals, dtype=bool)
    else:
        eligible_mask = np.asarray(eligible, dtype=bool)
        if eligible_mask.shape != vals.shape:
            raise ValueError("eligible mask must have the same shape as indicators.")

    total = float(np.sum(vals[eligible_mask]))
    if total <= 0.0 or float(theta) <= 0.0:
        return np.zeros_like(vals, dtype=bool)

    if target_total is None:
        reference_total = total
    else:
        reference_total = float(target_total)
    target = min(float(theta) * reference_total, total)
    order = np.argsort(vals)[::-1]
    marked = np.zeros_like(vals, dtype=bool)
    accum = 0.0
    for idx in order:
        if not eligible_mask[idx]:
            continue
        if vals[idx] <= 0.0 and accum > 0.0:
            break
        marked[idx] = True
        accum += float(vals[idx])
        if accum >= target:
            break
    return marked


def mark_coarsening(
    indicators: np.ndarray,
    *,
    tol: float = 0.0,
    theta: float = 1.0,
) -> np.ndarray:
    """Mark triangles for coarsening from low indicator values.

    The paper uses ``g_coar,T = q_T - q_min`` together with ``Hc = 1`` to
    collect triangles at the density floor. We therefore special-case the
    published default by marking the minimum-indicator set, while still
    providing a monotone smallest-first bulk rule for exploratory ``theta < 1``.
    """

    vals = np.maximum(np.asarray(indicators, dtype=float), 0.0)
    if vals.size == 0 or float(theta) <= 0.0:
        return np.zeros_like(vals, dtype=bool)

    floor = float(np.min(vals))
    floor_marked = vals <= (floor + float(tol))
    if float(theta) >= 1.0 - 1e-12:
        return floor_marked

    total = float(np.sum(vals))
    if total <= 0.0:
        return floor_marked

    target = float(theta) * total
    order = np.argsort(vals)
    marked = np.zeros_like(vals, dtype=bool)
    accum = 0.0
    for idx in order:
        marked[idx] = True
        accum += float(vals[idx])
        if accum >= target:
            break
    return marked
