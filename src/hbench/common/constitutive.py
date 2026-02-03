"""Generate the constitutive relations for the elements."""
import jax.numpy as jnp

def get_constitutive_matrix(
    youngs_modulus: float,
    poisson_ratio: float,
) -> jnp.ndarray:
    """Get the constitutive matrix for the element (Plane Stress)."""
    factor = youngs_modulus / (1 - poisson_ratio**2)
    constitutive_matrix = factor * jnp.array(
        [
            [1, poisson_ratio, 0],
            [poisson_ratio, 1, 0],
            [0, 0, (1 - poisson_ratio) / 2],
        ]
    )
    return constitutive_matrix