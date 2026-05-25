"""Linear system solver with diagonal rescaling for SIMP stiffness matrices.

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

    This prevents SciPy iterative/direct solvers from touching foreign array
    backends that may leak into sparse buffers.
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


def solve_linear_system(
    K,
    F,
    rescale=True,
    solver="direct",
    minres_rtol=1e-8,
    minres_maxiter=2000,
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

    Returns
    -------
    u : (n,) array
        Displacement solution.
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

    if solver_name == "direct":
        x = spsolve(A, b)
    else:
        try:
            M_inv, _ = _ic0_inverse_operator(A)
        except Exception:
            M_inv = _jacobi_inverse_operator(A)

        x, minres_info = minres(
            A,
            b,
            rtol=float(minres_rtol),
            maxiter=int(minres_maxiter),
            M=M_inv,
        )

        if int(minres_info) != 0 or not np.all(np.isfinite(x)):
            x = spsolve(A, b)

    u = np.asarray(x, dtype=float).ravel()
    if d_inv_sqrt is not None:
        u = d_inv_sqrt * u

    return u
