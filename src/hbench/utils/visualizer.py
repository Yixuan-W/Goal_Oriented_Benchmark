"""Plotting utilities."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

def plot_mesh_stress(mesh, stress, title="Von Mises Stress", file_name=None):
    """Plot element-wise stress on the mesh."""
    nodes = mesh.nodes
    elems = mesh.elems

    polys = []
    for el in elems:
        polys.append(nodes[el])

    coll = PolyCollection(polys, array=stress, cmap='viridis', edgecolors='black', linewidths=0.2)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.add_collection(coll)
    ax.autoscale()
    ax.set_aspect('equal')
    plt.colorbar(coll, label="Stress (Pa)")
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")

    if file_name:
        plt.savefig(file_name, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_convergence(dofs_log, error_log, title="Convergence", file_name=None):
    """Plot Error vs DOFs on Log-Log scale."""
    plt.figure(figsize=(6, 5))
    plt.loglog(dofs_log, error_log, '-o', label='h-Adaptive')

    # Reference slope -0.5
    if len(dofs_log) > 1:
        ref_dofs = np.array([dofs_log[0], dofs_log[-1]])
        ref_err = error_log[0] * (ref_dofs/ref_dofs[0])**(-0.5)
        plt.loglog(ref_dofs, ref_err, 'k--', label='O(N^-0.5)')

    plt.xlabel("Degrees of Freedom (DOF)")
    plt.ylabel("Relative Energy Error (%)")
    plt.grid(True, which="both", ls="-")
    plt.legend()
    plt.title(title)

    if file_name:
        plt.savefig(file_name, dpi=150, bbox_inches='tight')
        print(f"Convergence plot saved to {file_name}")
        plt.close()
    else:
        plt.show()
