"""Prove a solver for any matrix, then run it with a function that applies one.

Run with: python -m examples.matrix_free
"""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import axiom as ax
import axiom.numpy as anp
from axiom import lax


@ax.spec
def no_drift(A: ax.Matrix["n", "n"], b: ax.Vector["n"], steps: ax.Vector["k"]):
    return anp.zeros_like(b)


@ax.implements(no_drift)
def conjugate_gradients(A, b, steps):
    """The residual that the steps keep up to date, minus the residual of x."""

    def body(i, state):
        x, r, p = state
        q = A @ p
        curvature, old = p @ q, r @ r
        size = anp.where(curvature > 0, old / anp.where(curvature > 0, curvature, 1), 0)
        after = r - size * q
        ratio = anp.where(old > 0, (after @ after) / anp.where(old > 0, old, 1), 0)
        return x + size * p, after, after + ratio * p

    x, r, _ = lax.fori_loop(0, steps.shape[0], body, (anp.zeros_like(b), b, b))
    return r - (b - A @ x)


def residual(i, state, A, b, steps):
    x, r, _ = state
    return r == b - A @ x


def neighbors(v):
    """A symmetric matrix that couples neighbors around a circle, never stored."""
    import jax.numpy as jnp

    return 4 * v - jnp.roll(v, 1) - jnp.roll(v, -1)


def main():
    import numpy as np

    kernel = ax.jit(conjugate_gradients, verify=True, invariant=residual)
    print("The residual is that of x", kernel.proof.status)

    b = np.random.default_rng(0).standard_normal(1_000_000).astype(np.float32)
    print(ax.check_operator(neighbors, b, symmetric=True, semidefinite=True, rtol=1e-5))
    drift = np.abs(kernel(neighbors, b, np.zeros(20, np.float32))).max()
    print(f"Drift from rounding, for {len(b)} unknowns: {drift:.1e}")


if __name__ == "__main__":
    main()
