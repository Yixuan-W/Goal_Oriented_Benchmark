"""Linear system solver."""
from scipy.sparse.linalg import spsolve
import numpy as np

def solve_linear_system(K, F):
    """
    Solve Ku = F.
    
    Returns
    -------
    u : (N_nodes * 2, ) array
    """
    u = spsolve(K, F)
    return u