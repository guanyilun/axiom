"""The reciprocal square root exposed by ``jax.lax``."""

from . import Composite, register_composite
from .sqrt import sqrt

rsqrt = register_composite(Composite(name="lax.rsqrt", define=lambda x: 1 / sqrt(x)))
