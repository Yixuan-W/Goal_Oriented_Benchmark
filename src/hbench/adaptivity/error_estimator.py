"""Zienkiewicz-Zhu (ZZ) Error Estimator using JAX."""
import jax
import jax.numpy as jnp
from functools import partial
from hbench.common import get_integration_points, get_shape_val_functions

# ----------------------------------------------------------------------
# 1. Stress Recovery Helper
# ----------------------------------------------------------------------

@partial(jax.jit, static_argnames=['gauss_num'])
def get_element_stress_tensor(
    nodes: jnp.ndarray,
    u_elem: jnp.ndarray,
    material_properties: jnp.ndarray,
    gauss_num: int = 2
) -> jnp.ndarray:
    """
    Compute stress tensor at the element centroid (xi=0, eta=0).
    Used for nodal averaging.
    
    Returns
    -------
    stress : (3,) array [sigma_xx, sigma_yy, tau_xy]
    """
    # Centroid
    xi, eta = 0.0, 0.0
    
    # 1. Shapes & Gradients
    shape_funcs, shape_grads = get_shape_val_functions()
    
    # 2. Jacobian
    xi_vec = jnp.array([xi, eta])
    dN_dxi = jnp.array([grad(xi_vec) for grad in shape_grads])
    J = dN_dxi.T @ nodes
    invJ = jnp.linalg.inv(J)
    dN_dx = dN_dxi @ invJ.T
    
    # 3. B-Matrix
    B_parts = []
    for i in range(4):
        bi = dN_dx[i, 0]
        ci = dN_dx[i, 1]
        B_i = jnp.array([[bi, 0.0], [0.0, ci], [ci, bi]])
        B_parts.append(B_i)
    B = jnp.hstack(B_parts)
    
    # 4. Stress
    strain = B @ u_elem
    stress = material_properties @ strain
    return stress

def recover_nodal_stresses(
    mesh_nodes: jnp.ndarray,
    mesh_elems: jnp.ndarray,
    u_global: jnp.ndarray,
    material_props: jnp.ndarray
) -> jnp.ndarray:
    """
    Smooth discontinuous element stresses to nodes (Superconvergent Patch Recovery - simplified).
    
    Returns
    -------
    nodal_stresses : (N_nodes, 3) array
    """
    num_nodes = mesh_nodes.shape[0]
    num_elems = mesh_elems.shape[0]
    
    # 1. Get centroid stress for all elements
    def get_u_el(nodes_indices):
        dofs = jnp.column_stack((nodes_indices*2, nodes_indices*2+1)).flatten()
        return u_global[dofs]

    u_elems = jax.vmap(get_u_el)(mesh_elems)
    elem_coords = mesh_nodes[mesh_elems]
    
    # (N_elems, 3)
    elem_stresses = jax.vmap(
        lambda c, u: get_element_stress_tensor(c, u, material_props)
    )(elem_coords, u_elems)
    
    # 2. Accumulate to nodes (Average)
    # Using JAX's scatter_add (at/add) idiom
    
    def body_fun(i, state):
        acc_stress, acc_count = state
        nodes = mesh_elems[i]
        stress = elem_stresses[i]
        
        # Add stress to all 4 nodes of this element
        acc_stress = acc_stress.at[nodes].add(stress)
        acc_count = acc_count.at[nodes].add(1.0)
        return (acc_stress, acc_count)
        
    init_stress = jnp.zeros((num_nodes, 3))
    init_count = jnp.zeros((num_nodes, 1))
    
    sum_stress, counts = jax.lax.fori_loop(0, num_elems, body_fun, (init_stress, init_count))
    
    # Avoid division by zero for isolated nodes (though shouldn't happen)
    counts = jnp.maximum(counts, 1.0)
    
    return sum_stress / counts

# ----------------------------------------------------------------------
# 2. Element Error Integration
# ----------------------------------------------------------------------

@partial(jax.jit, static_argnames=['gauss_num'])
def compute_element_energy_error(
    nodes: jnp.ndarray,
    u_elem: jnp.ndarray,
    nodal_stresses_elem: jnp.ndarray, # (4, 3) Stress at element nodes
    material_properties: jnp.ndarray,
    thickness: float,
    gauss_num: int = 3 # Higher quadrature for error estimation recommended
) -> float:
    """
    Integrate || sigma_star - sigma_h ||_E over one element.
    """
    qp, qw = get_integration_points(gauss_num)
    shape_funcs, shape_grads = get_shape_val_functions()
    invD = jnp.linalg.inv(material_properties)
    
    def error_at_point(xi, eta, w):
        xi_vec = jnp.array([xi, eta])
        
        # --- A. Raw Stress (sigma_h) ---
        dN_dxi = jnp.array([grad(xi_vec) for grad in shape_grads])
        J = dN_dxi.T @ nodes
        detJ = jnp.linalg.det(J)
        invJ = jnp.linalg.inv(J)
        dN_dx = dN_dxi @ invJ.T
        
        B_parts = []
        for i in range(4):
            bi, ci = dN_dx[i, 0], dN_dx[i, 1]
            B_parts.append(jnp.array([[bi, 0.0], [0.0, ci], [ci, bi]]))
        B = jnp.hstack(B_parts)
        sigma_h = material_properties @ (B @ u_elem)
        
        # --- B. Smoothed Stress (sigma_star) ---
        # Interpolate from nodal values using shape functions
        N_val = jnp.array([f(xi_vec) for f in shape_funcs]) # (4,)
        # nodal_stresses_elem is (4, 3)
        sigma_star = N_val @ nodal_stresses_elem # (3,)
        
        # --- C. Difference ---
        diff = sigma_star - sigma_h
        
        # Energy Norm: diff^T * D^-1 * diff
        energy_density = diff.T @ invD @ diff
        
        return 0.5 * energy_density * detJ * w * thickness

    def body_fun(carry, idx):
        xi, eta, w = qp[idx, 0], qp[idx, 1], qw[idx]
        return carry + error_at_point(xi, eta, w), None
        
    total_error_sq, _ = jax.lax.scan(body_fun, 0.0, jnp.arange(len(qw)))
    
    return jnp.sqrt(total_error_sq)

@partial(jax.jit)
def estimate_errors(
    mesh_nodes: jnp.ndarray,
    mesh_elems: jnp.ndarray,
    u_global: jnp.ndarray,
    material_props: jnp.ndarray,
    thickness: float
) -> jnp.ndarray:
    """
    Main entry point. Returns vector of error norms for all elements.
    """
    # 1. Smooth Stresses
    sigma_star_nodes = recover_nodal_stresses(mesh_nodes, mesh_elems, u_global, material_props)
    
    # 2. Prepare inputs for vmap
    elem_coords = mesh_nodes[mesh_elems]
    
    def get_u_el(nodes_indices):
        dofs = jnp.column_stack((nodes_indices*2, nodes_indices*2+1)).flatten()
        return u_global[dofs]
    u_elems = jax.vmap(get_u_el)(mesh_elems)
    
    sigma_star_elems = sigma_star_nodes[mesh_elems] # (N_elems, 4, 3)
    
    # 3. Compute Errors
    element_errors = jax.vmap(
        lambda c, u, s: compute_element_energy_error(c, u, s, material_props, thickness)
    )(elem_coords, u_elems, sigma_star_elems)
    
    return element_errors