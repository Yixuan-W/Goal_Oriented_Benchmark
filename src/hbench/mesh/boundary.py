"""Boundary detection utilities."""
import numpy as np
from .mesh import Mesh

def find_boundary_nodes(
    mesh_or_nodes, 
    condition_func, 
    tolerance: float = 1e-6
) -> np.ndarray:
    """
    Find indices of nodes satisfying a geometric condition.

    Parameters
    ----------
    mesh_or_nodes : Mesh object OR np.ndarray
        The mesh object containing .nodes, or the (N,2) coordinate array directly.
    condition_func : callable
        Function taking (x, y, tol) and returning boolean array.
    tolerance : float
        Tolerance for coordinate comparisons.

    Returns
    -------
    np.ndarray of node indices.
    """
    # Robustly handle both Mesh objects and raw arrays
    if hasattr(mesh_or_nodes, 'nodes'):
        nodes = mesh_or_nodes.nodes
    else:
        nodes = mesh_or_nodes
        
    x = nodes[:, 0]
    y = nodes[:, 1]
    
    mask = condition_func(x, y, tolerance)
    return np.flatnonzero(mask)

# --- Standard Selectors ---

def on_left_boundary(_length, _height):
    """Returns selector for x = 0. Params kept for consistent (length, height) API."""
    return lambda x, y, tol: np.abs(x) < tol

def on_right_boundary(length, _height):
    """Returns selector for x = L. Params kept for consistent (length, height) API."""
    return lambda x, y, tol: np.abs(x - length) < tol