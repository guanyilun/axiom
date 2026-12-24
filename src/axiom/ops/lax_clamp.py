"""JAX lax.clamp, with bounds preceding the value."""

from . import Composite, register_composite
from .clip import clip

clamp = register_composite(
    Composite(
        name="lax.clamp",
        define=lambda lo, x, hi: clip(x, lo, hi),
        arity=3,
    )
)
