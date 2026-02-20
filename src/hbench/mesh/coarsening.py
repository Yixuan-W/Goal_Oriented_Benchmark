"""h-Coarsening logic: merge 4 sibling quads (from one refinement) into 1."""
import numpy as np
from .mesh import Mesh
from .refinement import _element_levels, _edge_to_elems


def filter_coarsen_groups_1_irregular(
    mesh: Mesh,
    groups_to_coarsen: list[list[int]],
) -> list[list[int]]:
    """
    Keep only groups whose coarsening would not create level-2 incompatibility.
    After coarsening, the 4 elements (level L) become 1 element (level L-1).
    If any neighbor of the 4 has level > L, coarsening would create |(L-1) - (L+1)| = 2.
    """
    if not groups_to_coarsen:
        return []
    elem_levels = _element_levels(mesh)
    edge_to_elems = _edge_to_elems(mesh.elems)
    connectivity = mesh.elems
    n_elems = len(connectivity)
    out = []
    for grp in groups_to_coarsen:
        g = [int(e) for e in grp if 0 <= int(e) < n_elems]
        if len(g) != 4:
            continue
        group_set = set(g)
        levels_g = elem_levels[g]
        if int(np.max(levels_g)) != int(np.min(levels_g)):
            continue
        L = int(levels_g[0])
        has_finer_neighbor = False
        for e in g:
            conn = connectivity[e]
            for i in range(4):
                a, b = int(conn[i]), int(conn[(i + 1) % 4])
                key = (min(a, b), max(a, b))
                for n in edge_to_elems.get(key, []):
                    if n in group_set:
                        continue
                    if int(elem_levels[n]) > L:
                        has_finer_neighbor = True
                        break
            if has_finer_neighbor:
                break
        if not has_finer_neighbor:
            out.append(grp)
    return out


def _is_valid_sibling_patch(connectivity: np.ndarray, group_indices: list[int]) -> bool:
    """
    Check whether 4 leaf quads form one standard red-refinement patch.

    Expected node multiplicities:
    - 4 corner nodes appear once,
    - 4 mid-edge nodes appear twice,
    - 1 center node appears four times.
    """
    if len(group_indices) != 4:
        return False

    node_count = {}
    for e_idx in group_indices:
        for n in connectivity[e_idx]:
            node_count[int(n)] = node_count.get(int(n), 0) + 1

    counts = sorted(node_count.values())
    return counts == [1, 1, 1, 1, 2, 2, 2, 2, 4]


def get_coarsenable_groups(mesh: Mesh) -> list[list[int]]:
    """
    Find all groups of 4 elements that can be merged (siblings from one 1-to-4 refinement).

    Returns
    -------
    list of groups; each group is a list of 4 element indices with the same
    elem_group_id and valid sibling topology.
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
        if len(indices) == 4 and _is_valid_sibling_patch(mesh.elems, indices):
            out.append(indices)
    return out


def coarsen_marked_groups(
    mesh: Mesh,
    groups_to_coarsen: list[list[int]],
    return_elem_sources: bool = False,
):
    """
    Merge each marked sibling group into one parent quad. Removes interior nodes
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
    group_id = np.array(mesh.elem_group_id, dtype=np.int64, copy=True)
    group_parent = mesh.group_parent.copy() if mesh.group_parent else {}
    if not group_parent:
        for g in np.unique(group_id):
            group_parent[int(g)] = -1

    if mesh.next_group_id is None:
        next_group_id = int(np.max(group_id)) + 1 if len(group_id) else 0
    else:
        next_group_id = int(mesh.next_group_id)

    n_nodes = len(nodes)
    n_elems = len(connectivity)

    # Build canonical current groups by gid.
    from collections import defaultdict

    group_to_elems = defaultdict(list)
    for e in range(n_elems):
        group_to_elems[int(group_id[e])].append(e)

    selected_gids = []
    seen = set()
    for grp in groups_to_coarsen:
        if not grp:
            continue
        first = int(grp[0])
        if first < 0 or first >= n_elems:
            continue
        gid_curr = int(group_id[first])
        if gid_curr in seen:
            continue
        full_group = group_to_elems.get(gid_curr, [])
        if len(full_group) != 4:
            continue
        if not _is_valid_sibling_patch(connectivity, full_group):
            continue
        selected_gids.append(gid_curr)
        seen.add(gid_curr)

    if not selected_gids:
        if return_elem_sources:
            return mesh.copy(), [[e] for e in range(mesh.num_elems)]
        return mesh.copy()

    elements_to_remove = set()
    for gid_sel in selected_gids:
        for e in group_to_elems[gid_sel]:
            elements_to_remove.add(e)

    # Build merged elements: for each group, get 4 corners in CCW order
    new_elements = []  # list of (corners, merged_gid, source_group)
    used_nodes = set()

    for gid_sel in selected_gids:
        grp = group_to_elems[gid_sel]
        node_count = {}
        for e_idx in grp:
            for n in connectivity[e_idx]:
                node_count[n] = node_count.get(n, 0) + 1

        corners = [n for n, c in node_count.items() if c == 1]
        centroid_node = next((n for n, c in node_count.items() if c == 4), None)
        if len(corners) != 4 or centroid_node is None:
            continue

        parent_gid = int(group_parent.get(gid_sel, -1))
        if parent_gid < 0:
            parent_gid = next_group_id
            next_group_id += 1
            group_parent[parent_gid] = -1
        elif parent_gid not in group_parent:
            group_parent[parent_gid] = -1

        cx, cy = nodes[centroid_node]
        corner_arr = np.array(corners)
        angles = np.arctan2(
            nodes[corner_arr, 1] - cy,
            nodes[corner_arr, 0] - cx,
        )
        ccw_order = corner_arr[np.argsort(angles)]
        new_elements.append((list(ccw_order), parent_gid, grp))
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
        nodes=np.array(new_nodes),
        elems=np.array(new_connectivity, dtype=int),
        elem_group_id=np.array(new_elem_group_id, dtype=np.int64),
        group_parent=group_parent,
        next_group_id=next_group_id,
    )
    if return_elem_sources:
        return new_mesh, elem_sources
    return new_mesh
