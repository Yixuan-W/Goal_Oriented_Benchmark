"""
Main Execution Script for h-Adaptivity Benchmark.
Compares Uniform refinement vs. Adaptive refinement.
"""
import numpy as np
import jax.numpy as jnp
from time import time

# Standard imports (Assumes 'pip install -e .' was run)
from hbench.mesh import (
    generate_uniform_mesh,
    refine_marked_elements,
    get_coarsenable_groups,
    coarsen_marked_groups,
)
from hbench.common import get_constitutive_matrix
from hbench.core import assemble_global_system, solve_linear_system, compute_all_stresses
from hbench.adaptivity import estimate_errors, mark_max_fraction, mark_coarsen_groups
from hbench.problems import CantileverProblem
from hbench.utils import plot_mesh_stress, plot_convergence


def run_adaptive_loop(
    problem,
    max_steps=10,
    target_error=1.0,
    max_dofs=10000,
    refine_fraction=0.15,
    coarsen_fraction=0.1,
    min_elems=None,
):
    """
    Full h-adaptivity: refine high-error elements, coarsen low-error sibling groups.
    """
    print(
        f"\n--- h-Adaptivity (refine top {refine_fraction*100:.0f}%, "
        f"coarsen bottom {coarsen_fraction*100:.0f}%, target err={target_error}%, max DOFs={max_dofs}) ---"
    )

    # 1. Initialize (Denser start to avoid universal refinement)
    mesh = generate_uniform_mesh(problem.L, problem.H, nex=20, ney=8)
    initial_n_elems = mesh.num_elems
    if min_elems is None:
        min_elems = initial_n_elems

    E, nu = problem.get_material_props()
    D = get_constitutive_matrix(E, nu)

    history_dofs = []
    history_error = []

    for step in range(max_steps):
        n_dof = mesh.num_nodes * 2
        print(f"Step {step}: {mesh.num_elems} elements, {n_dof} DOFs")

        if n_dof > max_dofs:
            print(f"  [STOP] Max DOFs limit reached ({max_dofs}).")
            break

        # 2. Solve
        fixed_nodes = problem.get_fixed_nodes(mesh)
        load_fn = lambda nd, nodes: problem.get_loads(nd, nodes)

        t0 = time()
        K, F = assemble_global_system(
            mesh.nodes, mesh.elems, D, problem.t, load_fn, fixed_nodes
        )
        u_sol = solve_linear_system(K, F)
        t_solve = time() - t0

        # 3. Post-Process
        vm_stress = compute_all_stresses(
            jnp.array(mesh.nodes),
            jnp.array(mesh.elems),
            jnp.array(u_sol),
            D
        )

        # 4. Error Estimation
        elem_errors = estimate_errors(
            jnp.array(mesh.nodes),
            jnp.array(mesh.elems),
            jnp.array(u_sol),
            D,
            problem.t
        )

        total_error_est = np.sqrt(np.sum(elem_errors**2))

        # Strain Energy = 0.5 * u.T @ K @ u
        strain_energy = 0.5 * u_sol.T @ (K @ u_sol)
        rel_error = total_error_est / np.sqrt(strain_energy) * 100.0

        history_dofs.append(n_dof)
        history_error.append(rel_error)

        print(f"  Solve Time: {t_solve:.4f}s | Est. Error: {rel_error:.2f}%")

        # Visualization (every 2 steps or last step to reduce file count)
        if step % 2 == 0 or step == max_steps - 1:
            plot_mesh_stress(
                mesh, np.array(vm_stress),
                title=f"Step {step} (N={mesh.num_elems}) - Error: {rel_error:.2f}%",
                file_name=f"results_step_{step}.png"
            )

        if rel_error < target_error:
            print(f"  [SUCCESS] Target error {target_error}% reached!")
            break

        if step >= max_steps - 1:
            break

        # 5. Coarsen first (low-error groups), then refine (high-error elements).
        #    After coarsen we build errors for the new mesh via elem_sources so we can refine.
        elem_errors_arr = np.array(elem_errors)
        mesh_after_coarsen = mesh
        errors_after_coarsen = elem_errors_arr

        if coarsen_fraction > 0 and mesh.num_elems > min_elems:
            coarsenable = get_coarsenable_groups(mesh)
            if coarsenable:
                marked_coarsen = mark_coarsen_groups(
                    elem_errors_arr, coarsenable, fraction=coarsen_fraction
                )
                if marked_coarsen:
                    mesh_after_coarsen, elem_sources = coarsen_marked_groups(
                        mesh, marked_coarsen, return_elem_sources=True
                    )
                    if mesh_after_coarsen.num_elems < mesh.num_elems:
                        # Map errors: new_errors[i] = mean(old_errors[elem_sources[i]])
                        errors_after_coarsen = np.array([
                            np.mean(elem_errors_arr[src]) for src in elem_sources
                        ])
                        mesh = mesh_after_coarsen
                        elem_errors_arr = errors_after_coarsen
                        print(f"  Coarsened -> {mesh.num_elems} elements, {mesh.num_nodes * 2} DOFs")

        # 6. Refine high-error elements (on current mesh, with current errors)
        marked_refine = mark_max_fraction(elem_errors_arr, fraction=refine_fraction)
        if marked_refine:
            mesh = refine_marked_elements(mesh, marked_refine)
            print(f"  Refined -> {mesh.num_elems} elements, {mesh.num_nodes * 2} DOFs")

    return history_dofs, history_error

if __name__ == "__main__":
    problem = CantileverProblem()

    dofs, errors = run_adaptive_loop(
        problem,
        max_steps=10,
        target_error=1.0,
        max_dofs=10000
    )

    plot_convergence(dofs, errors,
                     title="h-Adaptivity Convergence Rate",
                     file_name="results_convergence.png")

    print("\nBenchmark Complete. Results saved.")
