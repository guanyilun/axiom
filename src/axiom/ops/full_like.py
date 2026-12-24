"""Constant arrays with the shape of another array, such as zeros_like."""

from . import Composite, register_composite


def _full_like(x, value):
    if hasattr(x, "_axiom_full"):
        return x._axiom_full(value)
    if hasattr(x, "at"):
        # JAX arrays, also while JAX traces them.
        import jax.numpy as jnp

        return jnp.full_like(x, value)
    import numpy as np

    return np.full_like(x, value)


full_like = register_composite(Composite(name="full_like", define=_full_like, arity=2))
zeros_like = register_composite(
    Composite(name="zeros_like", define=lambda x: _full_like(x, 0))
)
ones_like = register_composite(
    Composite(name="ones_like", define=lambda x: _full_like(x, 1))
)
