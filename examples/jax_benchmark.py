"""Optional CPU-friendly benchmark of Axiom's JAX lowering.

Run with JAX installed, for example: ``python -m examples.jax_benchmark``.
"""

from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp

import axiom as ax
from examples.mapmaker import P, W, d, m, mapmaker
from examples.numerical_audit import residual_objective


def sync(value):
    return jax.tree_util.tree_map(lambda x: x.block_until_ready(), value)


def measure(name, fn, args, repeats, warmups):
    start = perf_counter()
    result = sync(fn(*args))
    first = perf_counter() - start
    for _ in range(warmups):
        sync(fn(*args))
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        sync(fn(*args))
        samples.append(perf_counter() - start)
    print(f"{name}: compile+first={first:.6f}s median={median(samples):.6f}s")
    return result


def main():
    dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    key = jax.random.PRNGKey(17)
    n, width = 512, 32
    k1, k2, k3 = jax.random.split(key, 3)
    a = jax.random.normal(k1, (n, width), dtype=dtype)
    x = jax.random.normal(k2, (width,), dtype=dtype)
    y = a @ x + jax.random.normal(k3, (n,), dtype=dtype)
    w = jnp.linspace(0.5, 1.5, n, dtype=dtype)

    @jax.jit
    def handwritten_residual(x, y, w, a):
        r = y - a * x
        return jnp.dot(r * w, r)

    residual_args = (a[:, 0], y, w, jnp.asarray(0.7, dtype=dtype))
    ax_residual = ax.jit(residual_objective)
    got = measure("Axiom residual objective", ax_residual, residual_args, 7, 2)
    expected = measure(
        "Handwritten residual objective", handwritten_residual, residual_args, 7, 2
    )

    if not bool(jnp.allclose(got, expected, rtol=1e-4, atol=1e-5)):
        raise AssertionError("residual outputs differ")

    p = a
    weights = jnp.diag(w)
    data = y[:, None]

    @jax.jit
    def handwritten_mapmaker(d, p, weights):
        return jnp.linalg.solve(p.T @ weights @ p, p.T @ weights @ d)

    map_args = (data, p, weights)
    ax_mapmaker = ax.jit(mapmaker, d, P, W, forall=(m,))
    got = measure("Axiom mapmaker", ax_mapmaker, map_args, 7, 2)
    expected = measure("Handwritten mapmaker", handwritten_mapmaker, map_args, 7, 2)
    if not bool(jnp.allclose(got, expected, rtol=1e-4, atol=1e-5)):
        raise AssertionError("mapmaker outputs differ")
    print(f"jax={jax.__version__} device={jax.devices()[0]} dtype={dtype}")


if __name__ == "__main__":
    main()
