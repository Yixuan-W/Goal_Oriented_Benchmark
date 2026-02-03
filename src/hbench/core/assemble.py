"""Global assembly routines."""
import numpy as np
import jax.numpy as jnp
from scipy import sparse
from .stiffness import compute_all_stiffness

def assemble_global_system(
    mesh_nodes, 
    mesh_elems, 
    material_props, 
    thickness, 
    loads_func,
    bc_fixed_nodes
):
    """
    Build global K matrix and F vector.
    
    Parameters
    ----------
    mesh_nodes : (N, 2) array
    mesh_elems : (M, 4) array
    loads_func : function returning global F vector (N*2,)
    bc_fixed_nodes : list or array of fixed node indices
    
    Returns
    -------
    K_global : scipy.sparse.csc_matrix
    F_global : np.ndarray
    """
    n_nodes = len(mesh_nodes)
    n_dof = n_nodes * 2
    
    # 1. Compute Element Matrices (JAX)
    # Convert inputs to JAX arrays if they aren't already
    j_nodes = jnp.array(mesh_nodes)
    j_elems = jnp.array(mesh_elems)
    j_mat = jnp.array(material_props)
    
    # K_elems shape: (n_elems, 8, 8)
    K_elems = compute_all_stiffness(j_nodes, j_elems, j_mat, thickness)
    K_elems_np = np.array(K_elems) # Pull back to CPU/NumPy
    
    # 2. Sparse Assembly Indices (NumPy)
    # We need to map local 8x8 to global DOF indices
    # DOFs for element e: [2*n1, 2*n1+1, 2*n2, 2*n2+1, ...]
    
    n_elems = len(mesh_elems)
    
    # Create DOF indices array for all elements (n_elems, 8)
    el_dofs = np.zeros((n_elems, 8), dtype=int)
    for i in range(4):
        nodes = mesh_elems[:, i]
        el_dofs[:, 2*i] = 2 * nodes      # x-dof
        el_dofs[:, 2*i+1] = 2 * nodes + 1  # y-dof
        
    # Create row and col indices for COO format
    # We repeat row indices for columns and vice versa to create the grid
    rows = np.repeat(el_dofs, 8, axis=1).flatten()
    cols = np.tile(el_dofs, (1, 8)).flatten()
    data = K_elems_np.flatten()
    
    K_global = sparse.csc_matrix((data, (rows, cols)), shape=(n_dof, n_dof))
    
    # 3. Build Load Vector
    # For now, we assume point loads are handled by the caller or a simple helper
    F_global = loads_func(n_dof, mesh_nodes)
    
    # 4. Apply Boundary Conditions (Penalty or Zero-row method)
    # Using 'Zero-row-col + 1 on diagonal' method for exactness
    
    # Identify fixed DOFs (x and y fixed for now)
    fixed_dofs = []
    for n in bc_fixed_nodes:
        fixed_dofs.extend([2*n, 2*n+1])
        
    if fixed_dofs:
        fixed_dofs = np.array(fixed_dofs)
        
        # Zero out rows and cols
        # Note: This is slow on CSC, LIL is better for structure modification
        # but for benchmarks, masking is easier.
        
        # Masking approach (simpler to implement cleanly)
        # Set K[fixed, :] = 0, K[:, fixed] = 0, K[fixed, fixed] = 1
        # Set F[fixed] = 0
        
        # Create diagonal matrix for identity on fixed DOFs
        I_fix = sparse.dok_matrix((n_dof, n_dof))
        I_fix[fixed_dofs, fixed_dofs] = 1.0
        
        # Mask for free DOFs
        mask = np.ones(n_dof, dtype=bool)
        mask[fixed_dofs] = False
        
        # We can't easily slice sparse matrices with bool masks to zero them in-place
        # efficiently. A common trick:
        # K_constrained = P.T @ K @ P + I_fix
        # where P projects out fixed DOFs.
        
        # Primal approach (direct manipulation)
        # Zero rows
        # Converting to LIL is usually worth it for this operation
        K_lil = K_global.tolil()
        K_lil[fixed_dofs, :] = 0.0
        K_lil[:, fixed_dofs] = 0.0
        K_lil[fixed_dofs, fixed_dofs] = 1.0
        K_global = K_lil.tocsc()
        
        F_global[fixed_dofs] = 0.0
        
    return K_global, F_global