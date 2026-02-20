"""h-Refinement logic (Pure Python/NumPy)."""
import numpy as np
from collections import defaultdict
from .mesh import Mesh


def _element_levels(mesh: Mesh) -> np.ndarray:
    """Per-element refinement level (0 = root, 1 = one refinement, etc.)."""
    gid = mesh.elem_group_id
    if gid is None or len(gid) == 0:
        return np.zeros(mesh.num_elems, dtype=np.int64)
    group_parent = mesh.group_parent if mesh.group_parent else {}
    n = mesh.num_elems
    levels = np.zeros(n, dtype=np.int64)
    memo: dict[int, int] = {}
    for e in range(n):
        g = int(gid[e])
        if g in memo:
            levels[e] = memo[g]
            continue
        depth = 0
        p = group_parent.get(g, -1)
        while p >= 0 and p != g:
            depth += 1
            p = group_parent.get(p, -1)
        memo[g] = depth
        levels[e] = depth
    return levels


def _edge_to_elems(connectivity: np.ndarray) -> dict[tuple[int, int], list[int]]:
    """Map edge_key (min, max) -> list of element indices sharing that edge."""
    edge_to_elems: dict[tuple[int, int], list[int]] = defaultdict(list)
    n_elems = len(connectivity)
    for e in range(n_elems):
        conn = connectivity[e]
        for i in range(4):
            a, b = int(conn[i]), int(conn[(i + 1) % 4])
            key = (min(a, b), max(a, b))
            edge_to_elems[key].append(e)
    return dict(edge_to_elems)


def _closure_1_irregular(
    connectivity: np.ndarray,
    elem_levels: np.ndarray,
    edge_to_elems: dict[tuple[int, int], list[int]],
    marked_indices: list[int],
) -> set[int]:
    """
    Expand the refine set so that after refinement no two neighbors differ by
    more than one level (1-irregular / level-1 incompatibility only).
    If element e (level L) is refined, any neighbor with level <= L-1 must be refined too.
    """
    refine_set = set(int(e) for e in marked_indices if 0 <= int(e) < len(connectivity))
    n_elems = len(connectivity)
    if n_elems == 0 or len(elem_levels) != n_elems:
        return refine_set

    while True:
        to_add: set[int] = set()
        for e in refine_set:
            L = int(elem_levels[e])
            conn = connectivity[e]
            for i in range(4):
                a, b = int(conn[i]), int(conn[(i + 1) % 4])
                key = (min(a, b), max(a, b))
                for n in edge_to_elems.get(key, []):
                    if n in refine_set:
                        continue
                    if int(elem_levels[n]) <= L - 1:
                        to_add.add(n)
        if not to_add:
            break
        refine_set |= to_add
    return refine_set


def check_1_irregular(mesh: Mesh) -> None:
    """
    Verify that the mesh is 1-irregular: for every pair of elements sharing an edge,
    |level(e1) - level(e2)| <= 1. Raises AssertionError if any violation is found.
    """
    if mesh.num_elems == 0:
        return
    elem_levels = _element_levels(mesh)
    edge_to_elems = _edge_to_elems(mesh.elems)
    violations: list[tuple[int, int, int, int]] = []  # (e1, e2, level1, level2)
    for key, elems in edge_to_elems.items():
        if len(elems) < 2:
            continue
        for i in range(len(elems)):
            for j in range(i + 1, len(elems)):
                e1, e2 = elems[i], elems[j]
                L1, L2 = int(elem_levels[e1]), int(elem_levels[e2])
                if abs(L1 - L2) > 1:
                    violations.append((e1, e2, L1, L2))
    if violations:
        msg = (
            "1-irregular mesh violation: neighboring elements differ by more than one level. "
            f"First few: {violations[:5]}"
        )
        raise AssertionError(msg)


def refine_marked_elements(
    mesh: Mesh,
    marked_indices: list,
    return_elem_sources: bool = False,
):
    """
    Perform 1-to-4 isotropic refinement on the marked quadrilateral elements.

    Enforces a 1-irregular mesh: refinement is expanded (closure) so that no two
    neighboring elements differ by more than one refinement level, matching the
    paper's requirement and avoiding level-2 hanging nodes.
    """
    nodes = mesh.nodes
    connectivity = mesh.elems
    n_nodes = len(nodes)
    n_elems = len(connectivity)

    if mesh.elem_group_id is None:
        group_id = np.arange(n_elems, dtype=np.int64)
    else:
        group_id = np.array(mesh.elem_group_id, dtype=np.int64, copy=True)

    group_parent = mesh.group_parent.copy() if mesh.group_parent else {}
    if not group_parent:
        for gid in np.unique(group_id):
            group_parent[int(gid)] = -1

    if mesh.next_group_id is None:
        next_group_id = int(np.max(group_id)) + 1 if len(group_id) else 0
    else:
        next_group_id = int(mesh.next_group_id)

    # 1-irregular closure: expand marked set so |level(neighbor)| <= 1 after refine
    elem_levels = _element_levels(mesh)
    edge_to_elems = _edge_to_elems(connectivity)
    refine_set = _closure_1_irregular(
        connectivity, elem_levels, edge_to_elems,
        [int(e) for e in marked_indices if 0 <= int(e) < n_elems],
    )
    elements_to_refine = sorted(refine_set)
    if not elements_to_refine:
        if return_elem_sources:
            return mesh.copy(), [[e] for e in range(n_elems)]
        return mesh.copy()

    def get_edge_key(n1, n2):
        return tuple(sorted((int(n1), int(n2))))

    # 1. Mid-edge nodes for all edges belonging to refined elements.
    edges_to_split = set()
    for e_idx in elements_to_refine:
        conn = connectivity[e_idx]
        for i in range(4):
            edges_to_split.add(get_edge_key(conn[i], conn[(i + 1) % 4]))

    new_node_coords = []
    new_edge_nodes = {}
    current_node_id = n_nodes

    for edge in sorted(edges_to_split):
        n1, n2 = edge
        midpoint = 0.5 * (nodes[n1] + nodes[n2])
        new_node_coords.append(midpoint)
        new_edge_nodes[edge] = current_node_id
        current_node_id += 1

    # 2. One centroid node per refined element.
    new_elem_centroids = {}
    for e_idx in elements_to_refine:
        conn = connectivity[e_idx]
        centroid = np.mean(nodes[conn], axis=0)
        new_node_coords.append(centroid)
        new_elem_centroids[e_idx] = current_node_id
        current_node_id += 1

    if new_node_coords:
        new_nodes_array = np.vstack([nodes, np.array(new_node_coords)])
    else:
        new_nodes_array = nodes.copy()

    # 3. Rebuild connectivity and lineage-aware group ids.
    new_connectivity = []
    new_elem_group_id = []
    elem_sources = [] if return_elem_sources else None

    for e_idx in range(n_elems):
        old_gid = int(group_id[e_idx])
        if e_idx in refine_set:
            if old_gid not in group_parent:
                group_parent[old_gid] = -1
            child_gid = next_group_id
            next_group_id += 1
            group_parent[child_gid] = old_gid

            n0, n1, n2, n3 = connectivity[e_idx]
            m0 = new_edge_nodes[get_edge_key(n0, n1)]
            m1 = new_edge_nodes[get_edge_key(n1, n2)]
            m2 = new_edge_nodes[get_edge_key(n2, n3)]
            m3 = new_edge_nodes[get_edge_key(n3, n0)]
            c = new_elem_centroids[e_idx]

            # Four children in CCW order.
            new_connectivity.append([n0, m0, c, m3])
            new_elem_group_id.append(child_gid)
            if return_elem_sources:
                elem_sources.append([e_idx])
            new_connectivity.append([m0, n1, m1, c])
            new_elem_group_id.append(child_gid)
            if return_elem_sources:
                elem_sources.append([e_idx])
            new_connectivity.append([c, m1, n2, m2])
            new_elem_group_id.append(child_gid)
            if return_elem_sources:
                elem_sources.append([e_idx])
            new_connectivity.append([m3, c, m2, n3])
            new_elem_group_id.append(child_gid)
            if return_elem_sources:
                elem_sources.append([e_idx])
        else:
            new_connectivity.append(connectivity[e_idx])
            new_elem_group_id.append(old_gid)
            if return_elem_sources:
                elem_sources.append([e_idx])

    new_mesh = Mesh(
        nodes=new_nodes_array,
        elems=np.array(new_connectivity, dtype=int),
        elem_group_id=np.array(new_elem_group_id, dtype=np.int64),
        group_parent=group_parent,
        next_group_id=next_group_id,
    )
    if return_elem_sources:
        return new_mesh, elem_sources
    return new_mesh
