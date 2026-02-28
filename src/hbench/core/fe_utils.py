"""Finite-element post-processing helpers."""
import numpy as np
import jax.numpy as jnp
from .stiffness import compute_all_stiffness


def element_dofs(mesh_elems: np.ndarray) -> np.ndarray:
    """Build the (n_elems, 8) DOF index array for Q4 elements."""
    n_elems = len(mesh_elems)
    el_dofs = np.zeros((n_elems, 8), dtype=np.int64)
    for i in range(4):
        nd = mesh_elems[:, i]
        el_dofs[:, 2 * i] = 2 * nd
        el_dofs[:, 2 * i + 1] = 2 * nd + 1
    return el_dofs


def element_compliance_terms(
    mesh_nodes, mesh_elems, u_global, D, thickness, K0_elems=None
):
    """ce[e] = u_e^T K0_e u_e  (unit-material element stiffness).
    If K0_elems is provided (e.g. from assemble_global_system), it is reused to avoid recomputation."""
    if K0_elems is None:
        K0_elems = np.array(
            compute_all_stiffness(
                jnp.array(mesh_nodes),
                jnp.array(mesh_elems),
                jnp.array(D),
                thickness,
            )
        )
    dofs = element_dofs(np.asarray(mesh_elems, dtype=np.int64))
    u_e = np.asarray(u_global)[dofs]
    return np.einsum("ei,eij,ej->e", u_e, K0_elems, u_e)


def count_free_unknowns(n_dof: int, fixed_dofs, C_proj) -> int:
    """Number of independent unknowns after removing Dirichlet and
    hanging-node slave DOFs.  Matches the paper's #unknowns in Table 2."""
    n_fixed = len(np.unique(np.asarray(fixed_dofs, dtype=int)))
    n_slave = 0
    if C_proj is not None:
        diag = np.abs(np.asarray(C_proj.diagonal()).ravel())
        fixed_set = set(int(d) for d in np.asarray(fixed_dofs, dtype=int))
        n_slave = int(np.sum(diag < 0.5)) - sum(
            1 for d in fixed_set if d < len(diag) and diag[d] < 0.5
        )
        n_slave = max(n_slave, 0)
    return n_dof - n_fixed - n_slave
