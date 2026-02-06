import jax
import jax.numpy as jnp

def get_problem(cfg):
    a = jnp.sqrt(cfg.get("a_sq", 1.0))
    v = cfg.get("v", 3.0)
    sigma = cfg.get("sigma", 1.0)
    d = cfg.get("d", 1)
    T = cfg.get("T", 1.0)
    x_0 = jnp.array(cfg.get("x_0", [float(a)]))
    x_T = jnp.array(cfg.get("x_T", [float(-a)]))

    def double_well_potential(x):
        return (v * (x**2 - a**2)**2).sum()

    def base_drift(x, t):
        return -jax.grad(double_well_potential)(x)

    return {
        "base_drift": base_drift,
        "sigma_fn": sigma,
        "shape": (d,),
        "x_0": x_0,
        "x_T": x_T,
        "T": T,
    }