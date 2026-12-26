"""Prove a solver for any matrix, then run it with a function that applies one.

Run with: python -m examples.matrix_free
"""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import axiom as ax
import axiom.numpy as anp
from axiom import lax


def true_residual(A, b, steps, result):
    x, r = result
    return r == b - A @ x


@ax.verified(ensures=true_residual)
def conjugate_gradients(
    A: ax.Matrix["n", "n"], b: ax.Vector["n"], steps: ax.Vector["k"]
):
    """The solution after one step per entry of steps, and its residual."""

    def body(i, state):
        x, r, p = state
        q = A @ p
        curvature, old = p @ q, r @ r
        size = anp.where(curvature > 0, old / anp.where(curvature > 0, curvature, 1), 0)
        after = r - size * q
        ratio = anp.where(old > 0, (after @ after) / anp.where(old > 0, old, 1), 0)
        return x + size * p, after, after + ratio * p

    x, r, _ = lax.fori_loop(0, steps.shape[0], body, (anp.zeros_like(b), b, b))
    return x, r


def before_each_step(i, state, A, b, steps):
    x, r, _ = state
    return r == b - A @ x


def neighbors(v):
    """A symmetric matrix that couples neighbors around a circle, never stored."""
    import jax.numpy as jnp

    return 4 * v - jnp.roll(v, 1) - jnp.roll(v, -1)


def main():
    import numpy as np

    kernel = ax.jit(conjugate_gradients, verify=True, invariant=before_each_step)
    print("r = b - A x", kernel.proof.status)

    b = np.random.default_rng(0).standard_normal(1_000_000).astype(np.float32)
    print(ax.check_operator(neighbors, b, symmetric=True, semidefinite=True, rtol=1e-5))
    x, r = kernel(neighbors, b, np.zeros(20, np.float32))
    # Equal in real numbers. Rounding makes r look smaller than the true residual.
    print(f"Unknowns: {len(b)}")
    print(f"Largest entry of r: {np.abs(r).max():.1e}")
    print(f"Largest entry of b - A x: {np.abs(b - neighbors(x)).max():.1e}")


if __name__ == "__main__":
    main()
