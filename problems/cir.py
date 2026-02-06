import jax.numpy as jnp

def get_problem(cfg):
    a = cfg.get("a", 1.0)
    b = cfg.get("b", 1.0)
    sigma = cfg.get("sigma", 1.0)
    d = cfg.get("d", 1)
    T = cfg.get("T", 1.0)
    x_0 = jnp.array(cfg.get("x_0", [2.0]))
    x_T = jnp.array(cfg.get("x_T", [2.0]))

    def base_drift(x, t):
        return a * (b - x)

    def sigma_fn(x, t):
        return sigma * jnp.sqrt(jnp.maximum(x, 0.0))

    return {
        "base_drift": base_drift,
        "sigma_fn": sigma_fn,
        "shape": (d,),
        "x_0": x_0,
        "x_T": x_T,
        "T": T,
    }