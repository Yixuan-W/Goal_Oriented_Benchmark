"""Linear system solver with diagonal rescaling (Section 5, Wang et al. 2010).

Supports:
  - direct sparse solve (`spsolve`)
  - MINRES with IC(0)-style symmetric preconditioning

The diagonal rescaling  K̃ = D^{-1/2} K D^{-1/2}  where D = diag(K) equalises
the diagonal entries and improves conditioning for SIMP-penalised systems with
large density variation.
"""
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, minres, spilu, spsolve, spsolve_triangular
import numpy as np


def _coerce_solver_inputs(K, F):
    """Force NumPy/SciPy-owned buffers for sparse solve inputs.

    This prevents SciPy iterative/direct solvers from touching backend-specific
    array types (e.g., JAX device arrays) that may leak into sparse buffers.
    """
    A_csc = sparse.csc_matrix(K)
    data = np.asarray(A_csc.data, dtype=float)

    idx_dtype = A_csc.indices.dtype if np.issubdtype(A_csc.indices.dtype, np.integer) else np.int64
    ptr_dtype = A_csc.indptr.dtype if np.issubdtype(A_csc.indptr.dtype, np.integer) else np.int64
    indices = np.asarray(A_csc.indices, dtype=idx_dtype)
    indptr = np.asarray(A_csc.indptr, dtype=ptr_dtype)

    A_clean = sparse.csc_matrix((data, indices, indptr), shape=A_csc.shape)
    b_clean = np.asarray(F, dtype=float).ravel()
    return A_clean, b_clean


def _build_rescaled_system(K, F):
    """Return (K_scaled, F_scaled, d_inv_sqrt) for diagonal rescaling."""
    diag_K = np.abs(K.diagonal())
    diag_K = np.maximum(diag_K, 1e-30)  # avoid division by zero
    d_inv_sqrt = 1.0 / np.sqrt(diag_K)

    D_inv_sqrt = sparse.diags(d_inv_sqrt)
    K_scaled = D_inv_sqrt @ K @ D_inv_sqrt
    F_scaled = d_inv_sqrt * np.asarray(F, dtype=float).ravel()
    return K_scaled, F_scaled, d_inv_sqrt


def _jacobi_inverse_operator(A):
    """Build a symmetric Jacobi inverse-preconditioner M^{-1}."""
    diag_A = np.abs(A.diagonal())
    diag_A = np.maximum(diag_A, 1e-30)
    inv_diag_A = 1.0 / diag_A
    n = A.shape[0]
    return LinearOperator(
        shape=(n, n),
        dtype=float,
        matvec=lambda x: inv_diag_A * np.asarray(x, dtype=float).ravel(),
        rmatvec=lambda x: inv_diag_A * np.asarray(x, dtype=float).ravel(),
    )


def _ic0_inverse_operator(A):
    """Build an IC(0)-style symmetric inverse-preconditioner.

    Implementation notes
    --------------------
    SciPy does not expose a native incomplete Cholesky routine. We therefore
    compute an ILU(0) factorisation with natural ordering and no diagonal
    pivoting, then construct a symmetric approximation:

      M ~= L D L^T,  with D = diag(U)

    and apply M^{-1} via two triangular solves. This keeps MINRES assumptions
    intact (symmetric preconditioner) while preserving zero-fill structure.
    """
    A_csc = sparse.csc_matrix(A)
    n = int(A_csc.shape[0])
    ident = np.arange(n, dtype=np.int64)
    eye = sparse.eye(n, format="csc")

    shift = 0.0
    last_err: Exception | None = None
    for _ in range(6):
        A_fac = A_csc if shift == 0.0 else (A_csc + shift * eye)
        try:
            ilu = spilu(
                A_fac,
                drop_tol=0.0,
                fill_factor=1.0,
                permc_spec="NATURAL",
                diag_pivot_thresh=0.0,
            )

            perm_r = np.asarray(ilu.perm_r, dtype=np.int64)
            perm_c = np.asarray(ilu.perm_c, dtype=np.int64)
            if not (np.array_equal(perm_r, ident) and np.array_equal(perm_c, ident)):
                raise RuntimeError("ILU(0) introduced permutations; IC(0) form not preserved.")

            L = ilu.L.tocsr()
            d = np.abs(np.asarray(ilu.U.diagonal(), dtype=float))
            if d.shape[0] != n or not np.all(np.isfinite(d)):
                raise RuntimeError("Invalid diagonal extracted from ILU factorisation.")
            d = np.maximum(d, 1e-30)
            inv_d = 1.0 / d
            l_diag = np.asarray(L.diagonal(), dtype=float)
            unit_diag = bool(np.allclose(l_diag, 1.0, rtol=1e-10, atol=1e-12))

            def _matvec(x):
                x = np.asarray(x, dtype=float).ravel()
                y = spsolve_triangular(L, x, lower=True, unit_diagonal=unit_diag)
                y = inv_d * y
                z = spsolve_triangular(L.T, y, lower=False, unit_diagonal=unit_diag)
                return np.asarray(z, dtype=float).ravel()

            m_inv = LinearOperator((n, n), matvec=_matvec, rmatvec=_matvec, dtype=float)
            return m_inv, shift
        except Exception as err:  # includes SuperLU and triangular-solve build failures
            last_err = err
            shift = 1e-12 if shift == 0.0 else shift * 10.0

    if last_err is None:
        raise RuntimeError("IC(0) preconditioner build failed for unknown reason.")
    raise RuntimeError(f"IC(0) preconditioner build failed: {last_err}")


def _relative_residual(A, x, b):
    r = np.asarray(A @ x - b, dtype=float).ravel()
    bnorm = max(float(np.linalg.norm(b)), 1e-30)
    return float(np.linalg.norm(r) / bnorm)


def solve_linear_system(
    K,
    F,
    rescale=True,
    solver="direct",
    minres_rtol=1e-8,
    minres_maxiter=2000,
    warm_start_u=None,
    return_info=False,
):
    """
    Solve Ku = F with optional diagonal rescaling.

    Parameters
    ----------
    K : sparse matrix
    F : (n,) array
    rescale : bool
        Apply diagonal rescaling before solving (recommended for SIMP).
    solver : {"direct", "minres"}
        Linear solver backend.
    minres_rtol : float
        Relative residual tolerance for MINRES.
    minres_maxiter : int
        Maximum MINRES iterations.
    warm_start_u : (n,) array or None
        Optional warm-start in physical displacement coordinates.
        Used only when solver="minres".
    return_info : bool
        If True, return ``(u, info_dict)``.

    Returns
    -------
    u : (n,) array
        Displacement solution.
    info_dict : dict (optional)
        Solver diagnostics when ``return_info=True``.
    """
    solver_name = str(solver).strip().lower()
    if solver_name not in {"direct", "minres"}:
        raise ValueError(
            f"Unknown solver '{solver}'. Expected one of: direct, minres."
        )

    A_base, F_arr = _coerce_solver_inputs(K, F)
    A = A_base
    b = F_arr
    d_inv_sqrt = None
    if rescale:
        A, b, d_inv_sqrt = _build_rescaled_system(A_base, F_arr)

    info = {
        "requested_solver": solver_name,
        "used_solver": "direct",
        "rescaled": bool(rescale),
        "preconditioner": "",
        "iterations": 0,
        "info_code": 0,
        "rel_residual": np.nan,
        "fallback_to_direct": False,
        "warm_start_used": False,
        "converged": True,
    }

    if solver_name == "direct":
        x = spsolve(A, b)
        rel_res = _relative_residual(A, x, b)
        info["used_solver"] = "direct"
        info["rel_residual"] = rel_res
        info["converged"] = bool(np.isfinite(rel_res))
    else:
        try:
            M_inv, ic_shift = _ic0_inverse_operator(A)
            info["preconditioner"] = "ic0" if ic_shift == 0.0 else f"ic0_shift({ic_shift:.0e})"
        except Exception:
            M_inv = _jacobi_inverse_operator(A)
            info["preconditioner"] = "jacobi_fallback"

        x0 = None
        if warm_start_u is not None:
            ws = np.asarray(warm_start_u, dtype=float).ravel()
            if ws.shape[0] == A.shape[0]:
                info["warm_start_used"] = True
                # warm_start_u is in physical displacement coordinates.
                # Convert to scaled coordinates when solving K_scaled x = F_scaled.
                x0 = ws if d_inv_sqrt is None else ws / d_inv_sqrt

        iter_count = [0]

        def _cb(_):
            iter_count[0] += 1

        x, minres_info = minres(
            A,
            b,
            x0=x0,
            rtol=float(minres_rtol),
            maxiter=int(minres_maxiter),
            M=M_inv,
            callback=_cb,
        )
        info["iterations"] = int(iter_count[0])
        info["info_code"] = int(minres_info)

        if int(minres_info) != 0 or not np.all(np.isfinite(x)):
            x = spsolve(A, b)
            info["fallback_to_direct"] = True
            info["used_solver"] = "direct_fallback"
            info["converged"] = False
        else:
            info["used_solver"] = "minres"
            info["converged"] = True

        info["rel_residual"] = _relative_residual(A, x, b)

    u = np.asarray(x, dtype=float).ravel()
    if d_inv_sqrt is not None:
        u = d_inv_sqrt * u

    if return_info:
        return u, info
    return u
