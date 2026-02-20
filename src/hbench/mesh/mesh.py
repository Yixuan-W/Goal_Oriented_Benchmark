"""Mesh data structure."""
from dataclasses import dataclass, field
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
        (N_elems,) integer array. Leaf elements created in the same 1-to-4 split
        share one group id; used for one-level sibling coarsening.
    group_parent : dict[int, int]
        Maps a child group id -> parent group id. Root groups map to -1.
        Keeps lineage across refine/coarsen cycles.
    next_group_id : int
        Monotone counter for assigning new unique group ids during refinement.
    """
    nodes: np.ndarray
    elems: np.ndarray
    elem_group_id: Optional[np.ndarray] = None
    group_parent: dict[int, int] = field(default_factory=dict)
    next_group_id: Optional[int] = None

    @property
    def num_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def num_elems(self) -> int:
        return self.elems.shape[0]

    def copy(self):
        """Return a deep copy of the mesh."""
        gid = self.elem_group_id.copy() if self.elem_group_id is not None else None
        return Mesh(
            nodes=self.nodes.copy(),
            elems=self.elems.copy(),
            elem_group_id=gid,
            group_parent=self.group_parent.copy(),
            next_group_id=self.next_group_id,
        )
