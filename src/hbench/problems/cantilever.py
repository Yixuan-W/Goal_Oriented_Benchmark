"""Cantilever beam benchmark for topology optimization.

Matches Test 1 from Wang, de Sturler & Paulino (2010):
  - 2:1 aspect-ratio domain, fixed left edge, concentrated downward load
    at the bottom-right corner.
  - Default volume fraction: 50%.
"""
import numpy as np
from hbench.mesh import find_boundary_nodes, on_left_boundary, on_right_boundary


class CantileverProblem:
    """
    2D Cantilever beam for compliance-minimisation topology optimisation.

    Geometry
    --------
    Domain [0, L] x [-H/2, H/2]  with  L/H = 2 (paper default).
    Fixed (clamped) at x = 0.
    Concentrated downward unit load at (L, -H/2).
    """
    NAME = "cantilever"

    def __init__(self, length=2.0, height=1.0, thickness=1.0):
        self.L = length
        self.H = height
        self.t = thickness

        # Normalised material properties
        self.E = 1.0
        self.nu = 0.3
        self.P = 1.0  # unit concentrated load

    def get_material_props(self):
        return self.E, self.nu

    # ------------------------------------------------------------------
    # Boundary conditions (return DOF indices, not node indices)
    # ------------------------------------------------------------------

    def get_fixed_dofs(self, mesh):
        """Clamp both u_x and u_y at x = 0."""
        left_nodes = find_boundary_nodes(mesh, on_left_boundary(self.L, self.H))
        dofs = []
        for n in left_nodes:
            dofs.extend([2 * int(n), 2 * int(n) + 1])
        return np.array(dofs, dtype=int)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def get_loads(self, n_dof, nodes):
        """Concentrated downward load at bottom-right corner (x=L, y=-H/2)."""
        F = np.zeros(n_dof)
        right_nodes = find_boundary_nodes(nodes, on_right_boundary(self.L, self.H))
        if len(right_nodes) == 0:
            return F

        # Node closest to (L, -H/2)
        ys = nodes[right_nodes, 1]
        target_y = -0.5 * self.H
        idx = int(np.argmin(np.abs(ys - target_y)))
        n_load = int(right_nodes[idx])
        F[2 * n_load + 1] = -self.P
        return F

    # ------------------------------------------------------------------
    # Schematic annotations (for generic BC/load diagram)
    # ------------------------------------------------------------------

    def get_schematic(self):
        """Return problem-specific drawing annotations consumed by
        ``plot_bc_load_schematic``."""
        return {
            "name": "Cantilever beam",
            "L": self.L,
            "H": self.H,
            "fixed_edges": [
                {"side": "left", "type": "clamp"},
            ],
            "pin_supports": [],
            "loads": [
                {"x": self.L, "y": -0.5 * self.H, "dx": 0, "dy": -1, "label": "P"},
            ],
        }
