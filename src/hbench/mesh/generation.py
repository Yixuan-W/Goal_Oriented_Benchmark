"""Initial mesh generation tools."""
import numpy as np
from .mesh import Mesh

def generate_uniform_mesh(
    length: float,
    height: float,
    nex: int,
    ney: int
) -> Mesh:
    """
    Generate a uniform 2D quadrilateral mesh for a rectangular domain.

    Parameters
    ----------
    length : float
        Length of the domain (x-direction).
    height : float
        Height of the domain (y-direction).
    nex : int
        Number of elements in x.
    ney : int
        Number of elements in y.

    Returns
    -------
    Mesh object with nodes and connectivity.
    """
    # 1. Generate Nodes
    nx = nex + 1
    ny = ney + 1
    
    x = np.linspace(0, length, nx)
    # Center y around 0 to match analytical solution conventions often used
    y = np.linspace(-height/2, height/2, ny) 
    
    xx, yy = np.meshgrid(x, y)
    nodes = np.column_stack([xx.ravel(), yy.ravel()])

    # 2. Generate Connectivity (CCW)
    # Node indexing: row by row, bottom to top
    elems = []
    for j in range(ney):
        for i in range(nex):
            # Bottom-left node of the element
            n0 = j * nx + i
            n1 = n0 + 1
            n2 = n0 + nx + 1
            n3 = n0 + nx
            elems.append([n0, n1, n2, n3])

    elems_arr = np.array(elems, dtype=int)
    # Start with one unique root group per element.
    elem_group_id = np.arange(len(elems_arr), dtype=np.int64)
    group_parent = {int(g): -1 for g in elem_group_id.tolist()}
    return Mesh(
        nodes=nodes,
        elems=elems_arr,
        elem_group_id=elem_group_id,
        group_parent=group_parent,
        next_group_id=int(len(elems_arr)),
    )
