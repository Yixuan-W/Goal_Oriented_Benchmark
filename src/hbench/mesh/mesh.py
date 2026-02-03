"""Mesh data structure."""
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class Mesh:
    """
    Container for 2D Finite Element Mesh data.

    Attributes
    ----------
    nodes : np.ndarray
        (N_nodes, 2) array of nodal coordinates [x, y].
    elems : np.ndarray
        (N_elems, 4) array of node indices for each element (CCW).
    elem_group_id : np.ndarray, optional
        (N_elems,) integer array. Sibling elements from the same 1-to-4 refinement
        share the same id; used for coarsening (merge 4 siblings into 1).
        If None, coarsening is not supported; refinement will initialize it.
    """
    nodes: np.ndarray
    elems: np.ndarray
    elem_group_id: Optional[np.ndarray] = None

    @property
    def num_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def num_elems(self) -> int:
        return self.elems.shape[0]

    def copy(self):
        """Return a deep copy of the mesh."""
        gid = self.elem_group_id.copy() if self.elem_group_id is not None else None
        return Mesh(self.nodes.copy(), self.elems.copy(), gid)