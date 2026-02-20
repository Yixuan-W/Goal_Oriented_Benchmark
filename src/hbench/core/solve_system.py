"""Linear system solver with diagonal rescaling (Section 5, Wang et al. 2010).

The diagonal rescaling  K̃ = D^{-1/2} K D^{-1/2}  where D = diag(K) equalises
the diagonal entries and dramatically improves conditioning for SIMP-penalised
systems with large density variation.
"""
from scipy.sparse.linalg import spsolve
from scipy import sparse
import numpy as np


def solve_linear_system(K, F, rescale=True):
    """
    Solve Ku = F with optional diagonal rescaling.

    Parameters
    ----------
    K : sparse matrix
    F : (n,) array
    rescale : bool
        Apply diagonal rescaling before solving (recommended for SIMP).

    Returns
    -------
    u : (n,) array
    """
    if not rescale:
        return spsolve(K, F)

    diag_K = np.abs(K.diagonal())
    diag_K = np.maximum(diag_K, 1e-30)  # avoid division by zero
    d_inv_sqrt = 1.0 / np.sqrt(diag_K)

    D_inv_sqrt = sparse.diags(d_inv_sqrt)
    K_scaled = D_inv_sqrt @ K @ D_inv_sqrt
    F_scaled = d_inv_sqrt * F

    u_scaled = spsolve(K_scaled, F_scaled)
    u = d_inv_sqrt * u_scaled
    return u
