"""Stress recovery computation."""
import jax
import jax.numpy as jnp
from functools import partial
from hbench.common import get_shape_val_functions

@partial(jax.jit, static_argnames=['gauss_num'])
def get_element_stress(
    nodes: jnp.ndarray,
    u_elem: jnp.ndarray,
    material_properties: jnp.ndarray,
    gauss_num: int = 2
) -> jnp.ndarray:
    """
    Compute Von Mises stress for one element (averaged over Gauss points).
    
    Returns
    -------
    avg_von_mises : float
        Scalar stress value for the element.
    """
    # 1. Setup
    # For a simplified indicator, we compute stress at the centroid (xi=0, eta=0)
    # or average over Gauss points. Averaging over GP is better.
    # Note: h-adaptivity often uses Superconvergent Patch Recovery (SPR),
    # but element-average is the simplest start.
    
    # We will compute stress at centroid (xi=0, eta=0) for speed/stability
    # in the error estimator later.
    xi, eta = 0.0, 0.0
    
    shape_funcs, shape_grads = get_shape_val_functions()
    
    # 2. Jacobian and Derivatives (Same as stiffness)
    xi_vec = jnp.array([xi, eta])
    dN_dxi = jnp.array([grad(xi_vec) for grad in shape_grads])
    J = dN_dxi.T @ nodes
    invJ = jnp.linalg.inv(J)
    dN_dx = dN_dxi @ invJ.T
    
    # 3. B-Matrix construction
    B_parts = []
    for i in range(4):
        bi = dN_dx[i, 0]
        ci = dN_dx[i, 1]
        B_i = jnp.array([
            [bi, 0.0],
            [0.0, ci],
            [ci, bi]
        ])
        B_parts.append(B_i)
    B = jnp.hstack(B_parts)
    
    # 4. Strain & Stress
    # u_elem is (8,) flat vector
    strain = B @ u_elem
    stress = material_properties @ strain
    
    # 5. Von Mises
    sx, sy, txy = stress[0], stress[1], stress[2]
    vm = jnp.sqrt(sx**2 - sx*sy + sy**2 + 3*txy**2)
    
    return vm

@partial(jax.jit)
def compute_all_stresses(
    mesh_nodes,
    mesh_elems,
    u_global,
    material_props
):
    """
    Compute vector of Von Mises stresses for all elements.
    """
    # Gather element displacements
    # u_global is (N*2,)
    # We need (N_elems, 8)
    
    def get_u_el(nodes_indices):
        dofs = jnp.column_stack((nodes_indices*2, nodes_indices*2+1)).flatten()
        return u_global[dofs]
        
    u_elems = jax.vmap(get_u_el)(mesh_elems)
    elem_coords = mesh_nodes[mesh_elems]
    
    vmapped_stress = jax.vmap(
        lambda coords, u: get_element_stress(coords, u, material_props)
    )
    
    return vmapped_stress(elem_coords, u_elems)