"""Plane-stress constitutive matrix."""

import numpy as np

def get_constitutive_matrix(
    youngs_modulus: float,
    poisson_ratio: float,
) -> np.ndarray:
    """Return the plane-stress constitutive matrix."""
    factor = youngs_modulus / (1 - poisson_ratio**2)
    constitutive_matrix = factor * np.array(
        [
            [1, poisson_ratio, 0],
            [poisson_ratio, 1, 0],
            [0, 0, (1 - poisson_ratio) / 2],
        ]
    )
    return constitutive_matrix
