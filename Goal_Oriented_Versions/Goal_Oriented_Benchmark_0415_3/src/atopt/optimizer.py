"""Canonical single-constraint MMA density update for the ATOPT benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MMAState:
    """Persistent asymptote state for the separable MMA update."""

    iteration: int = 0
    x_old1: np.ndarray | None = None
    x_old2: np.ndarray | None = None
    low: np.ndarray | None = None
    upp: np.ndarray | None = None


@dataclass(frozen=True)
class MMAStepDiagnostics:
    """Per-step diagnostics for saturation and asymptote widths."""

    frac_at_alpha: float
    frac_at_beta: float
    frac_near_move_limit: float
    median_asymptote_width: float
    p90_asymptote_width: float


def _update_asymptotes(
    xval: np.ndarray,
    xmin: np.ndarray,
    xmax: np.ndarray,
    state: MMAState | None,
    *,
    asyinit: float,
    asyincr: float,
    asydecr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the lower/upper moving asymptotes."""

    span = xmax - xmin
    if (
        state is None
        or state.iteration < 2
        or state.x_old1 is None
        or state.x_old2 is None
        or state.low is None
        or state.upp is None
    ):
        low = xval - asyinit * span
        upp = xval + asyinit * span
        return low, upp

    prev = np.asarray(state.x_old1, dtype=float)
    prev2 = np.asarray(state.x_old2, dtype=float)
    low_prev = np.asarray(state.low, dtype=float)
    upp_prev = np.asarray(state.upp, dtype=float)

    trend = (xval - prev) * (prev - prev2)
    factor = np.ones_like(xval)
    factor[trend > 0.0] = asyincr
    factor[trend < 0.0] = asydecr

    low = xval - factor * (prev - low_prev)
    upp = xval + factor * (upp_prev - prev)

    low = np.minimum(low, xval - 0.01 * span)
    low = np.maximum(low, xval - 10.0 * span)
    upp = np.maximum(upp, xval + 0.01 * span)
    upp = np.minimum(upp, xval + 10.0 * span)
    return low, upp


def mma_update(
    rho: np.ndarray,
    dc: np.ndarray,
    areas: np.ndarray,
    volfrac_target: float,
    *,
    state: MMAState | None = None,
    rho_min: float = 1e-3,
    asyinit: float = 0.5,
    asyincr: float = 1.2,
    asydecr: float = 0.7,
    regularization: float = 1e-5,
    albefa: float = 0.1,
    move: float = 0.25,
    max_dual_iters: int = 80,
) -> tuple[np.ndarray, MMAState, MMAStepDiagnostics]:
    """Perform one canonical MMA update for the single volume constraint.

    This follows the ordinary MMA subproblem structure for:
    - one design variable field ``rho``
    - one global volume inequality
    - box constraints ``rho_min <= rho <= 1``.

    The move bound is threaded in explicitly because the paper does not specify
    it and the benchmark is sensitive to this choice on the hardest adaptive
    case.
    """

    xval = np.clip(np.asarray(rho, dtype=float), float(rho_min), 1.0)
    df0dx = np.asarray(dc, dtype=float)
    areas = np.asarray(areas, dtype=float)
    if xval.ndim != 1 or df0dx.shape != xval.shape or areas.shape != xval.shape:
        raise ValueError("mma_update expects rho, dc, and areas to be 1D arrays of the same length.")
    move = float(move)
    if move <= 0.0:
        raise ValueError(f"mma_update expects a positive move bound, got {move!r}.")
    n = xval.size

    xmin = np.full(n, float(rho_min), dtype=float)
    xmax = np.ones(n, dtype=float)
    xspan = np.maximum(xmax - xmin, 1e-9)
    vol_grad = areas / max(float(np.sum(areas)), 1e-14)
    fval = float(np.sum(vol_grad * xval) - float(volfrac_target))

    low, upp = _update_asymptotes(
        xval,
        xmin,
        xmax,
        state,
        asyinit=asyinit,
        asyincr=asyincr,
        asydecr=asydecr,
    )
    ux1 = np.maximum(upp - xval, 1e-9)
    xl1 = np.maximum(xval - low, 1e-9)
    ux2 = ux1 * ux1
    xl2 = xl1 * xl1

    alpha = np.maximum.reduce(
        [
            xmin,
            xval - move * xspan,
            low + albefa * (xval - low),
        ]
    )
    beta = np.minimum.reduce(
        [
            xmax,
            xval + move * xspan,
            upp - albefa * (upp - xval),
        ]
    )
    beta = np.maximum(beta, alpha + 1e-9)

    p0 = np.maximum(df0dx, 0.0)
    q0 = np.maximum(-df0dx, 0.0)
    pq0 = 0.001 * (p0 + q0) + regularization / xspan
    p0 = (p0 + pq0) * ux2
    q0 = (q0 + pq0) * xl2

    P = np.maximum(vol_grad, 0.0)
    Q = np.maximum(-vol_grad, 0.0)
    PQ = 0.001 * (P + Q) + regularization / xspan
    P = (P + PQ) * ux2
    Q = (Q + PQ) * xl2

    def x_of_lambda(lam: float) -> np.ndarray:
        lam = max(float(lam), 0.0)
        sqrt_p = np.sqrt(np.maximum(p0 + lam * P, 1e-30))
        sqrt_q = np.sqrt(np.maximum(q0 + lam * Q, 1e-30))
        x = (sqrt_p * low + sqrt_q * upp) / np.maximum(sqrt_p + sqrt_q, 1e-30)
        return np.minimum(beta, np.maximum(alpha, x))

    def approx_constraint(x: np.ndarray) -> float:
        return float(
            fval
            + np.sum(P / np.maximum(upp - x, 1e-30) + Q / np.maximum(x - low, 1e-30))
            - np.sum(P / ux1 + Q / xl1)
        )

    if approx_constraint(x_of_lambda(0.0)) <= 0.0:
        lam = 0.0
    else:
        lam_lo = 0.0
        lam_hi = 1.0
        while approx_constraint(x_of_lambda(lam_hi)) > 0.0:
            lam_hi *= 2.0
            if lam_hi > 1e12:
                break
        for _ in range(int(max_dual_iters)):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            if approx_constraint(x_of_lambda(lam_mid)) > 0.0:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid
            if (lam_hi - lam_lo) / max(lam_hi + lam_lo, 1.0) < 1e-8:
                break
        lam = lam_hi

    xnew = np.clip(x_of_lambda(lam), xmin, xmax)
    width = np.maximum(upp - low, 0.0)
    delta = np.abs(xnew - xval)
    move_cap = move * xspan
    atol = 1e-9
    diagnostics = MMAStepDiagnostics(
        frac_at_alpha=float(np.mean(np.abs(xnew - alpha) <= atol)),
        frac_at_beta=float(np.mean(np.abs(xnew - beta) <= atol)),
        frac_near_move_limit=float(np.mean(delta >= 0.99 * move_cap)),
        median_asymptote_width=float(np.median(width)),
        p90_asymptote_width=float(np.percentile(width, 90.0)),
    )
    next_state = MMAState(
        iteration=1 if state is None else int(state.iteration) + 1,
        x_old1=xval.copy(),
        x_old2=xval.copy() if state is None or state.x_old1 is None else np.asarray(state.x_old1, dtype=float).copy(),
        low=low.copy(),
        upp=upp.copy(),
    )
    return xnew, next_state, diagnostics


__all__ = ["MMAStepDiagnostics", "MMAState", "mma_update"]
