"""h-Coarsening logic: merge 4 sibling quads (from one refinement) into 1."""
import numpy as np
from .mesh import Mesh


def get_coarsenable_groups(mesh: Mesh) -> list[list[int]]:
    """
    Find all groups of 4 elements that can be merged (siblings from one 1-to-4 refinement).

    Returns
    -------
    list of groups; each group is a list of 4 element indices with the same elem_group_id.
    Coarsening is only supported when elem_group_id is present and a group_id appears
    exactly 4 times.
    """
    if mesh.elem_group_id is None:
        return []

    gid = mesh.elem_group_id
    n_elems = len(gid)
    # group_id -> list of element indices
    from collections import defaultdict
    group_to_elems = defaultdict(list)
    for e in range(n_elems):
        group_to_elems[gid[e]].append(e)

    out = []
    for _gid, indices in group_to_elems.items():
        if len(indices) == 4:
            out.append(indices)
    return out


def coarsen_marked_groups(
    mesh: Mesh,
    groups_to_coarsen: list[list[int]],
    return_elem_sources: bool = False,
):
    """
    Merge each group of 4 sibling elements into 1 quad. Removes interior nodes
    and renumbers. Requires mesh.elem_group_id.

    Parameters
    ----------
    mesh : Mesh
        Current mesh (must have elem_group_id).
    groups_to_coarsen : list of lists
        Each inner list is 4 element indices that form a coarsenable group
        (same group_id, from get_coarsenable_groups).
    return_elem_sources : bool
        If True, also return elem_sources: for each new element, the list of
        old element indices (length 1 for kept, 4 for merged). Use to map
        per-element errors to the coarsened mesh.

    Returns
    -------
    new_mesh : Mesh
    elem_sources : list[list[int]], optional
        Only if return_elem_sources=True. elem_sources[i] = old elem indices.
    """
    if mesh.elem_group_id is None or not groups_to_coarsen:
        if return_elem_sources:
            return mesh.copy(), [[e] for e in range(mesh.num_elems)]
        return mesh.copy()

    nodes = mesh.nodes
    connectivity = mesh.elems
    group_id = mesh.elem_group_id
    n_nodes = len(nodes)
    n_elems = len(connectivity)

    elements_to_remove = set()
    for grp in groups_to_coarsen:
        for e in grp:
            elements_to_remove.add(e)

    # Build merged elements: for each group, get 4 corners in CCW order
    new_elements = []  # list of (4 node indices, new_group_id, [4 old elem indices])
    next_gid = int(np.max(group_id)) + 1
    used_nodes = set()

    for grp in groups_to_coarsen:
        node_count = {}
        for e_idx in grp:
            for n in connectivity[e_idx]:
                node_count[n] = node_count.get(n, 0) + 1

        corners = [n for n, c in node_count.items() if c == 1]
        centroid_node = next((n for n, c in node_count.items() if c == 4), None)
        if len(corners) != 4 or centroid_node is None:
            continue

        cx, cy = nodes[centroid_node]
        corner_arr = np.array(corners)
        angles = np.arctan2(
            nodes[corner_arr, 1] - cy,
            nodes[corner_arr, 0] - cx,
        )
        ccw_order = corner_arr[np.argsort(angles)]
        new_elements.append((list(ccw_order), next_gid, grp))
        next_gid += 1
        for n in ccw_order:
            used_nodes.add(n)

    for e in range(n_elems):
        if e in elements_to_remove:
            continue
        for n in connectivity[e]:
            used_nodes.add(n)

    used_list = sorted(used_nodes)
    old_to_new = np.full(n_nodes, -1, dtype=np.int64)
    for new_i, old_i in enumerate(used_list):
        old_to_new[old_i] = new_i

    new_nodes = nodes[used_list]
    new_connectivity = []
    new_elem_group_id = []
    elem_sources = [] if return_elem_sources else None

    for e in range(n_elems):
        if e in elements_to_remove:
            continue
        new_connectivity.append([old_to_new[n] for n in connectivity[e]])
        new_elem_group_id.append(group_id[e])
        if return_elem_sources:
            elem_sources.append([e])

    for corners, gid, grp in new_elements:
        new_connectivity.append([old_to_new[n] for n in corners])
        new_elem_group_id.append(gid)
        if return_elem_sources:
            elem_sources.append(grp)

    new_mesh = Mesh(
        np.array(new_nodes),
        np.array(new_connectivity, dtype=int),
        elem_group_id=np.array(new_elem_group_id, dtype=np.int64),
    )
    if return_elem_sources:
        return new_mesh, elem_sources
    return new_mesh
