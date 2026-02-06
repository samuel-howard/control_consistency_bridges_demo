import jax.numpy as jnp

def get_problem(cfg):
    a = cfg.get("a", 0.0)
    b = cfg.get("b", 2.0)
    sigma = cfg.get("sigma", 0.1)
    d = cfg.get("d", 2)
    T = cfg.get("T", 1.0)
    x_0 = jnp.array(cfg.get("x_0", [1.0, 0.0]))
    x_T = jnp.array(cfg.get("x_T", [0.0, 1.0]))

    def base_drift(x, t):
        return a - b * x

    return {
        "base_drift": base_drift,
        "sigma_fn": sigma,
        "shape": (d,),
        "x_0": x_0,
        "x_T": x_T,
        "T": T,
    }