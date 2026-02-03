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

def on_left_boundary(length, height):
    """Returns selector for x = 0"""
    return lambda x, y, tol: np.abs(x) < tol

def on_right_boundary(length, height):
    """Returns selector for x = L"""
    return lambda x, y, tol: np.abs(x - length) < tol

def on_bottom_boundary(length, height):
    """Returns selector for y = -H/2"""
    return lambda x, y, tol: np.abs(y + height/2) < tol

def on_top_boundary(length, height):
    """Returns selector for y = H/2"""
    return lambda x, y, tol: np.abs(y - height/2) < tol