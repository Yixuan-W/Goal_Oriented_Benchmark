"""Classic MBB beam benchmark (half-domain with symmetry BCs).

Standard half-domain formulation:
  - Domain [0, L] x [-H/2, H/2]  (left half of full beam, L/H ~ 3:1).
  - Left edge:  u_x = 0  (vertical roller — symmetry plane).
  - Bottom-right corner:  u_y = 0  (pin support).
  - Top-left corner:  concentrated downward load.
"""
import numpy as np
from hbench.mesh import find_boundary_nodes, on_left_boundary


class MBBProblem:
    """
    Half-domain MBB beam for compliance-minimisation topology optimisation.
    """
    NAME = "mbb"

    def __init__(self, length=3.0, height=1.0, thickness=1.0):
        self.L = length
        self.H = height
        self.t = thickness

        # Normalised material
        self.E = 1.0
        self.nu = 0.3
        self.P = 1.0

    def get_material_props(self):
        return self.E, self.nu

    # ------------------------------------------------------------------
    # Boundary conditions (DOF-level)
    # ------------------------------------------------------------------

    def get_fixed_dofs(self, mesh):
        """
        Left edge:  u_x = 0 only  (symmetry roller).
        Bottom-right node:  u_y = 0  (pin support).
        """
        # Left-edge nodes — fix x-DOF only
        left_nodes = find_boundary_nodes(mesh, on_left_boundary(self.L, self.H))
        dofs = [2 * int(n) for n in left_nodes]  # u_x DOFs

        # Bottom-right corner node — fix y-DOF only
        nodes = mesh.nodes if hasattr(mesh, "nodes") else mesh
        br_cond = lambda x, y, tol: (np.abs(x - self.L) < tol) & (
            np.abs(y + self.H / 2.0) < tol
        )
        br_nodes = find_boundary_nodes(mesh, br_cond)
        if len(br_nodes) == 0:
            # Fallback: rightmost node on bottom edge
            bot_cond = lambda x, y, tol: np.abs(y + self.H / 2.0) < tol
            bot_nodes = find_boundary_nodes(mesh, bot_cond)
            if len(bot_nodes) > 0:
                xs = nodes[bot_nodes, 0] if hasattr(mesh, "nodes") else nodes[bot_nodes, 0]
                br_nodes = [int(bot_nodes[np.argmax(xs)])]
        for n in br_nodes:
            dofs.append(2 * int(n) + 1)  # u_y DOF

        return np.array(dofs, dtype=int)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def get_loads(self, n_dof, nodes):
        """Concentrated downward load at top-left corner (x=0, y=H/2)."""
        F = np.zeros(n_dof)
        tl_cond = lambda x, y, tol: (np.abs(x) < tol) & (
            np.abs(y - self.H / 2.0) < tol
        )
        tl_nodes = find_boundary_nodes(nodes, tl_cond)
        if len(tl_nodes) == 0:
            # Fallback: leftmost node on top edge
            top_cond = lambda x, y, tol: np.abs(y - self.H / 2.0) < tol
            top_nodes = find_boundary_nodes(nodes, top_cond)
            if len(top_nodes) > 0:
                xs = nodes[top_nodes, 0]
                tl_nodes = [int(top_nodes[np.argmin(xs)])]
        if len(tl_nodes) > 0:
            n_load = int(tl_nodes[0])
            F[2 * n_load + 1] = -self.P
        return F

    # ------------------------------------------------------------------
    # Schematic annotations (for generic BC/load diagram)
    # ------------------------------------------------------------------

    def get_schematic(self):
        """Return problem-specific drawing annotations consumed by
        ``plot_bc_load_schematic``."""
        return {
            "name": "MBB beam (half-domain)",
            "L": self.L,
            "H": self.H,
            "fixed_edges": [
                {"side": "left", "type": "roller", "dof": "ux",
                 "label": "sym.\n(u$_x$=0)"},
            ],
            "pin_supports": [
                {"x": self.L, "y": -self.H / 2.0, "dof": "uy",
                 "label": "u$_y$=0"},
            ],
            "loads": [
                {"x": 0.0, "y": self.H / 2.0, "dx": 0, "dy": -1,
                 "label": "P"},
            ],
        }
