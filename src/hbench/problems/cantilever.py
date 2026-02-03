"""Cantilever beam benchmark definition."""
import numpy as np
import jax.numpy as jnp
from hbench.mesh import find_boundary_nodes, on_left_boundary, on_right_boundary

class CantileverProblem:
    """
    Physical parameters and analytical solution for a 2D Cantilever Beam.

    Geometry: Fixed at x=0, Loaded at x=L.
    """
    def __init__(self, length=12.0, height=3.0, thickness=0.1):
        self.L = length
        self.H = height
        self.t = thickness

        # Material (Steel-like)
        self.E = 30e6
        self.nu = 0.25

        # Total force P
        self.P = 150.0 * self.H * self.t
        self.I = (self.t * self.H**3) / 12.0

    def get_material_props(self):
        return self.E, self.nu

    def get_fixed_nodes(self, mesh):
        return find_boundary_nodes(mesh, on_left_boundary(self.L, self.H))

    def get_loads(self, n_dof, nodes):
        """
        Apply Parabolic Shear at x=L (Right end) accounting for IRREGULAR spacing.
        """
        F = np.zeros(n_dof)

        # 1. Find nodes at x=L
        right_indices = find_boundary_nodes(nodes, on_right_boundary(self.L, self.H))
        if len(right_indices) == 0:
            return F

        # 2. Sort nodes by Y-coordinate to calculate tributary lengths
        ys = nodes[right_indices, 1]
        sorted_order = np.argsort(ys)
        sorted_indices = right_indices[sorted_order]
        sorted_ys = ys[sorted_order]

        # 3. Peak shear stress parameter
        # tau(y) = tau_max * (1 - (y / (H/2))^2)
        # Integrated over area = P
        tau_max = 1.5 * self.P / (self.H * self.t)

        def parabolic_tau(y):
            return tau_max * (1.0 - (y / (self.H/2.0))**2)

        # 4. Integrate Load using Trapezoidal Rule on irregular segments
        # Loop through segments between nodes
        for i in range(len(sorted_ys) - 1):
            y_a = sorted_ys[i]
            y_b = sorted_ys[i+1]
            node_a = sorted_indices[i]
            node_b = sorted_indices[i+1]

            # Segment length
            dy = y_b - y_a

            # Midpoint stress approx (or average of ends)
            tau_mid = parabolic_tau((y_a + y_b) / 2.0)

            # Force on this segment
            segment_force = -tau_mid * self.t * dy

            # Distribute half to node_a, half to node_b
            F[2*node_a + 1] += 0.5 * segment_force
            F[2*node_b + 1] += 0.5 * segment_force

        return F

    def u_exact(self, x, y):
        ux = (self.P * y / (self.E * self.I)) * (self.L * x - 0.5 * x**2)
        uy = -(self.P / (self.E * self.I)) * (0.5 * self.L * x**2 - x**3 / 6.0)
        return jnp.array([ux, uy])
