"""Element stiffness computation using JAX."""
import jax
import jax.numpy as jnp
from functools import partial
from hbench.common import get_integration_points, get_shape_val_functions

@partial(jax.jit, static_argnames=['gauss_num'])
def get_element_stiffness(
    nodes: jnp.ndarray,
    material_properties: jnp.ndarray,
    thickness: float,
    gauss_num: int = 2
) -> jnp.ndarray:
    """
    Compute stiffness matrix for a single 4-node quad element.
    
    Parameters
    ----------
    nodes : (4, 2) array of node coordinates.
    material_properties : (3, 3) constitutive matrix D.
    thickness : float.
    
    Returns
    -------
    (8, 8) Stiffness matrix K_e.
    """
    # 1. Get Quadrature and Shapes
    # Note: We hardcode 2 DOFs per node for this 2D benchmark
    qp, qw = get_integration_points(gauss_num)
    shape_funcs, shape_grads = get_shape_val_functions()
    
    # 2. Define integrand at a single Gauss point
    def stiffness_at_point(xi, eta, w):
        # Parametric coords vector
        xi_vec = jnp.array([xi, eta])
        
        # Derivatives of shape functions w.r.t xi, eta (4, 2)
        # dN_dxi = [[dN1/dxi, dN1/deta], ...]
        dN_dxi = jnp.array([grad(xi_vec) for grad in shape_grads])
        
        # Jacobian J = dN_dxi.T @ nodes  --> (2, 4) @ (4, 2) = (2, 2)
        J = dN_dxi.T @ nodes
        detJ = jnp.linalg.det(J)
        invJ = jnp.linalg.inv(J)
        
        # Derivatives w.r.t physical x, y
        # dN_dx = dN_dxi @ invJ.T
        dN_dx = dN_dxi @ invJ.T
        
        # B-matrix (Strain-Displacement)
        # Size (3, 8) for [eps_xx, eps_yy, gamma_xy]
        # Constructing column by column for each node
        B_parts = []
        for i in range(4):
             # dNi/dx, dNi/dy
            bi = dN_dx[i, 0]
            ci = dN_dx[i, 1]
            
            # [ b_i  0  ]
            # [ 0    c_i]
            # [ c_i  b_i]
            B_i = jnp.array([
                [bi, 0.0],
                [0.0, ci],
                [ci, bi]
            ])
            B_parts.append(B_i)
        B = jnp.hstack(B_parts)
        
        # K_local = B.T @ D @ B * detJ * weight * thickness
        return B.T @ material_properties @ B * detJ * w * thickness

    # 3. Integrate (Sum over Gauss points)
    # Using vmap to evaluate all integration points at once is cleaner
    # but a simple loop is fine for small N. Let's use scan or sum.
    
    # Helper to unpack and call
    def body_fun(carry, idx):
        xi = qp[idx, 0]
        eta = qp[idx, 1]
        w = qw[idx]
        return carry + stiffness_at_point(xi, eta, w), None
        
    K_e, _ = jax.lax.scan(body_fun, jnp.zeros((8, 8)), jnp.arange(len(qw)))
    
    return K_e

@partial(jax.jit, static_argnames=['gauss_num'])
def compute_all_stiffness(
    mesh_nodes: jnp.ndarray,
    mesh_elems: jnp.ndarray,
    material_props: jnp.ndarray,
    thickness: float,
    gauss_num: int = 2
) -> jnp.ndarray:
    """
    Vectorized computation of all element matrices.
    Returns (N_elems, 8, 8) array.
    """
    # Gather node coordinates for all elements: (N_elems, 4, 2)
    elem_coords = mesh_nodes[mesh_elems]
    
    # Map over all elements
    vmapped_get_k = jax.vmap(
        lambda coords: get_element_stiffness(coords, material_props, thickness, gauss_num)
    )
    
    return vmapped_get_k(elem_coords)


@partial(jax.jit, static_argnames=['gauss_num'])
def compute_total_strain_energy(
    mesh_nodes: jnp.ndarray,
    mesh_elems: jnp.ndarray,
    u_global: jnp.ndarray,
    material_props: jnp.ndarray,
    thickness: float,
    gauss_num: int = 2,
) -> jnp.ndarray:
    """
    Compute total physical strain energy from element matrices:
    U = 0.5 * sum_e (u_e^T K_e u_e)
    """
    K_elems = compute_all_stiffness(
        mesh_nodes, mesh_elems, material_props, thickness, gauss_num
    )

    def get_u_el(nodes_indices):
        dofs = jnp.column_stack((nodes_indices * 2, nodes_indices * 2 + 1)).flatten()
        return u_global[dofs]

    u_elems = jax.vmap(get_u_el)(mesh_elems)
    elem_energy = 0.5 * jnp.einsum("ei,eij,ej->e", u_elems, K_elems, u_elems)
    return jnp.sum(elem_energy)
