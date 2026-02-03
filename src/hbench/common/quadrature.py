"""Generate the integration points and weights for 2D Gauss quadrature."""
import jax.numpy as jnp

def get_integration_points(
    gauss_num: int = 2,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Get integration points and weights for 2D Gauss quadrature.
    
    Returns
    -------
    points : (N_points, 2) array of integration points in reference domain [-1, 1]
    weights : (N_points,) array of integration weights
    """
    if gauss_num == 1:
        w = jnp.array([2.0])
        p = jnp.array([0.0])
    elif gauss_num == 2:
        w = jnp.array([1.0, 1.0])
        p = jnp.array([-0.577350269, 0.577350269])
    elif gauss_num == 3:
        w = jnp.array([0.555555556, 0.888888889, 0.555555556])
        p = jnp.array([-0.774596669, 0.0, 0.774596669])
    elif gauss_num == 4:
        w = jnp.array([0.347854845, 0.652145155, 0.652145155, 0.347854845])
        p = jnp.array([-0.861136312, -0.339981044, 0.339981044, 0.861136312])
    elif gauss_num == 8:
         w = jnp.array([0.101228536, 0.222381034, 0.313706646, 0.362683783, 
                        0.362683783, 0.313706646, 0.222381034, 0.101228536])
         p = jnp.array([-0.960289856, -0.796666477, -0.525532410, -0.183434642,
                        0.183434642, 0.525532410, 0.796666477, 0.960289856])
    else:
        raise ValueError(f"Gauss Num {gauss_num} not implemented.")

    # Tensor product for 2D
    # Points
    xx, yy = jnp.meshgrid(p, p)
    integration_points = jnp.vstack([xx.flatten(), yy.flatten()]).T
    
    # Weights
    wx, wy = jnp.meshgrid(w, w)
    integration_weights = (wx * wy).flatten()
    
    return integration_points, integration_weights