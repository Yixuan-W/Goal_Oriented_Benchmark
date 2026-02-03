"""h-Refinement logic (Pure Python/NumPy)."""
import numpy as np
from .mesh import Mesh

def refine_marked_elements(mesh: Mesh, marked_indices: list) -> Mesh:
    """
    Performs 1-to-4 isotropic refinement on marked quadrilateral elements.

    Enforces a strict 2:1 rule by propagating refinement to neighbors
    to avoid hanging nodes (closure). Maintains elem_group_id so that
    the four child elements share the parent's group id (for coarsening).

    Parameters
    ----------
    mesh : Mesh
        Current mesh.
    marked_indices : list or np.ndarray
        Indices of elements selected for refinement.

    Returns
    -------
    New Mesh object.
    """
    nodes = mesh.nodes
    connectivity = mesh.elems
    n_nodes = len(nodes)
    n_elems = len(connectivity)

    # Ensure group ids exist for coarsening support
    if mesh.elem_group_id is None:
        group_id = np.arange(n_elems, dtype=np.int64)
    else:
        group_id = mesh.elem_group_id
    
    # ---------------------------------------------------------
    # 1. Build Edge Topology to find Neighbors
    # ---------------------------------------------------------
    # Map: edge_key (min, max) -> list of element indices sharing it
    edge_to_elems = {}
    # Map: elem_index -> list of 4 edge keys
    elem_to_edges = [[] for _ in range(n_elems)]
    
    def get_edge_key(n1, n2):
        return tuple(sorted((n1, n2)))

    for e_idx, conn in enumerate(connectivity):
        for i in range(4):
            n1, n2 = conn[i], conn[(i+1)%4]
            key = get_edge_key(n1, n2)
            
            elem_to_edges[e_idx].append(key)
            
            if key not in edge_to_elems:
                edge_to_elems[key] = []
            edge_to_elems[key].append(e_idx)

    # ---------------------------------------------------------
    # 2. Propagate Refinement (Closure)
    # ---------------------------------------------------------
    # If an element is refined, all its edges are split.
    # If an edge is split, ALL elements sharing it must be refined.
    
    elements_to_refine = set(marked_indices)
    queue = list(elements_to_refine)
    
    while queue:
        current_elem = queue.pop(0)
        
        # Check all neighbors of this element
        for edge_key in elem_to_edges[current_elem]:
            neighbors = edge_to_elems[edge_key]
            for neighbor in neighbors:
                if neighbor not in elements_to_refine:
                    elements_to_refine.add(neighbor)
                    queue.append(neighbor)

    if not elements_to_refine:
        return mesh.copy()

    # ---------------------------------------------------------
    # 3. Create New Nodes
    # ---------------------------------------------------------
    # We need midpoints for every split edge and centroids for every refined elem.
    
    # Identify unique edges to split
    edges_to_split = set()
    for e_idx in elements_to_refine:
        for edge in elem_to_edges[e_idx]:
            edges_to_split.add(edge)
            
    # Calculate Midpoints
    new_node_coords = []
    new_edge_nodes = {} # edge_key -> new_node_id
    current_node_id = n_nodes
    
    sorted_edges = sorted(list(edges_to_split))
    for edge in sorted_edges:
        n1, n2 = edge
        midpoint = 0.5 * (nodes[n1] + nodes[n2])
        new_node_coords.append(midpoint)
        new_edge_nodes[edge] = current_node_id
        current_node_id += 1
        
    # Calculate Centroids
    new_elem_centroids = {} # elem_idx -> new_node_id
    sorted_elems = sorted(list(elements_to_refine))
    for e_idx in sorted_elems:
        conn = connectivity[e_idx]
        centroid = np.mean(nodes[conn], axis=0)
        new_node_coords.append(centroid)
        new_elem_centroids[e_idx] = current_node_id
        current_node_id += 1
        
    # Update Node List
    if new_node_coords:
        new_nodes_array = np.vstack([nodes, np.array(new_node_coords)])
    else:
        new_nodes_array = nodes

    # ---------------------------------------------------------
    # 4. Rebuild Connectivity and Group IDs
    # ---------------------------------------------------------
    new_connectivity = []
    new_elem_group_id = []

    for e_idx in range(n_elems):
        gid = group_id[e_idx]
        if e_idx in elements_to_refine:
            # ORIGINAL nodes
            n0, n1, n2, n3 = connectivity[e_idx]

            # MIDPOINT nodes (retrieve IDs)
            m0 = new_edge_nodes[get_edge_key(n0, n1)]  # Bottom
            m1 = new_edge_nodes[get_edge_key(n1, n2)]  # Right
            m2 = new_edge_nodes[get_edge_key(n2, n3)]  # Top
            m3 = new_edge_nodes[get_edge_key(n3, n0)]  # Left

            # CENTROID node
            c = new_elem_centroids[e_idx]

            # Create 4 new elements (CCW); all share same group id for coarsening
            new_connectivity.append([n0, m0, c, m3])
            new_elem_group_id.append(gid)
            new_connectivity.append([m0, n1, m1, c])
            new_elem_group_id.append(gid)
            new_connectivity.append([c, m1, n2, m2])
            new_elem_group_id.append(gid)
            new_connectivity.append([m3, c, m2, n3])
            new_elem_group_id.append(gid)
        else:
            new_connectivity.append(connectivity[e_idx])
            new_elem_group_id.append(gid)

    return Mesh(
        new_nodes_array,
        np.array(new_connectivity, dtype=int),
        elem_group_id=np.array(new_elem_group_id, dtype=np.int64),
    )