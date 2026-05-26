"""Marking rules for ATOPT refinement and coarsening."""

from __future__ import annotations

import numpy as np


def mark_refinement(
    indicators: np.ndarray,
    theta: float,
) -> np.ndarray:
    """Greedy Dörfler-style bulk marking for refinement."""

    vals = np.maximum(np.asarray(indicators, dtype=float), 0.0)
    total = float(np.sum(vals))
    if total <= 0.0 or float(theta) <= 0.0:
        return np.zeros_like(vals, dtype=bool)

    target = min(float(theta) * total, total)
    order = np.argsort(vals)[::-1]
    marked = np.zeros_like(vals, dtype=bool)
    accum = 0.0
    for idx in order:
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
    published default by marking only the zero-indicator floor set (within
    ``tol``), while still providing a monotone smallest-first bulk rule for
    exploratory ``theta < 1``.
    """

    vals = np.maximum(np.asarray(indicators, dtype=float), 0.0)
    if vals.size == 0 or float(theta) <= 0.0:
        return np.zeros_like(vals, dtype=bool)

    floor_marked = vals <= max(float(tol), 0.0)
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
