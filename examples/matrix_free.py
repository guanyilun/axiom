"""Prove a solver for any matrix, then run it with a function that applies one.

Run with: python -m examples.matrix_free
"""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import axiom as ax
import axiom.numpy as anp
from axiom import lax


def solved(A, b, tol, limit, result):
    """r is the residual, which is small unless the steps ran out."""
    x, r, steps = result
    small = anp.sum((b - A @ x) ** 2) <= tol * anp.sum(b**2)
    return r == b - A @ x, (steps >= limit) | small


@ax.verified(ensures=solved)
def conjugate_gradients(
    A: ax.Matrix["n", "n"], b: ax.Vector["n"], tol: ax.Real, limit: ax.Real
):
    """The solution, its residual and the number of steps."""

    def running(state):
        i, _, r, _ = state
        return (i < limit) & (r @ r > tol * (b @ b))

    def step(state):
        i, x, r, p = state
        q = A @ p
        curvature, old = p @ q, r @ r
        size = anp.where(curvature > 0, old / anp.where(curvature > 0, curvature, 1), 0)
        after = r - size * q
        ratio = anp.where(old > 0, (after @ after) / anp.where(old > 0, old, 1), 0)
        return i + 1, x + size * p, after, after + ratio * p

    i, x, r, _ = lax.while_loop(running, step, (0, anp.zeros_like(b), b, b))
    return x, r, i


def before_each_step(state, A, b, tol, limit):
    _, x, r, _ = state
    return r == b - A @ x


def neighbors(v):
    """A symmetric matrix that couples neighbors around a circle, never stored."""
    import jax.numpy as jnp

    return 4 * v - jnp.roll(v, 1) - jnp.roll(v, -1)


def main():
    import numpy as np

    kernel = ax.jit(conjugate_gradients, verify=True, invariant=before_each_step)
    print("Solved or out of steps:", kernel.proof.status)

    b = np.random.default_rng(0).standard_normal(1_000_000).astype(np.float32)
    print(ax.check_operator(neighbors, b, symmetric=True, semidefinite=True, rtol=1e-5))
    x, r, steps = kernel(neighbors, b, 1e-10, 100.0)
    # Equal in real numbers. Rounding makes r look smaller than the true residual.
    print(f"Unknowns: {len(b)}, steps: {int(steps)}")
    print(f"Largest entry of r: {np.abs(r).max():.1e}")
    print(f"Largest entry of b - A x: {np.abs(b - neighbors(x)).max():.1e}")


if __name__ == "__main__":
    main()
