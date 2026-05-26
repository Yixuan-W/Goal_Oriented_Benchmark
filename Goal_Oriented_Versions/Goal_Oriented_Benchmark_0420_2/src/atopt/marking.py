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


def mark_refinement_complement(
    indicators: np.ndarray,
    blocked: np.ndarray,
    target_mass: float,
) -> np.ndarray:
    """Greedy Dörfler marking on the complement of ``blocked``.

    The target mass is absolute (typically ``Hr2 * sum(max(indicators, 0))``),
    so the marked set's mass is measured against the *original* indicator
    mass rather than the residual after removing ``blocked``. This lets the
    paper's second compliance refinement pass (Hr2) add elements that Hr1's
    bulk rule cannot reach, without redefining the meaning of Hr2 itself.

    Let ``vals = max(indicators, 0)`` and ``eligible = ~blocked``. Elements
    in ``eligible`` are sorted by ``vals`` descending and accumulated until
    the marked mass reaches ``target_mass``.

    Saturation
    ----------
    * If ``target_mass <= 0`` or the eligible positive mass is zero, return
      all-False.
    * If the eligible positive mass is smaller than ``target_mass``, mark
      all eligible elements with positive indicator value. We do not mark
      zero-indicator elements just to satisfy bookkeeping, mirroring the
      ``mark_refinement`` convention.
    """

    vals = np.maximum(np.asarray(indicators, dtype=float), 0.0)
    eligible = ~np.asarray(blocked, dtype=bool).reshape(-1)
    marked = np.zeros_like(vals, dtype=bool)

    if float(target_mass) <= 0.0:
        return marked

    eligible_mass = float(np.sum(vals[eligible]))
    if eligible_mass <= 0.0:
        return marked

    if eligible_mass <= float(target_mass):
        # Saturated: mark every eligible element that carries positive mass.
        marked[eligible & (vals > 0.0)] = True
        return marked

    order = np.argsort(vals)[::-1]
    accum = 0.0
    target = float(target_mass)
    for idx in order:
        if not eligible[idx]:
            continue
        v = float(vals[idx])
        if v <= 0.0:
            break
        marked[idx] = True
        accum += v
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
