"""Script to generate the linear shape functions for the elements."""
import jax

def get_shape_val_functions() -> tuple[list, list]:
    """Generate the shape functions and gradients for a 4-node quad.
    
    Returns
    -------
    shape_functions : list of callables f(x)
    grad_f : list of callables grad_f(x)
    """
    # 1. Define Bilinear Quads (Standard isoparametric)
    def f1(x): return 0.25 * (1 - x[0]) * (1 - x[1])
    def f2(x): return 0.25 * (1 + x[0]) * (1 - x[1])
    def f3(x): return 0.25 * (1 + x[0]) * (1 + x[1])
    def f4(x): return 0.25 * (1 - x[0]) * (1 + x[1])

    shape_functions = [f1, f2, f3, f4]
    
    # 2. Use JAX to get exact gradients automatically
    grad_f = [jax.grad(shape_func) for shape_func in shape_functions]
    
    return shape_functions, grad_f