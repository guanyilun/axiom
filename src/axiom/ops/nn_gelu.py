"""The tanh approximation used by jax.nn.gelu."""

from . import Composite, register_composite
from .arctan import arctan
from .sqrt import sqrt
from .tanh import tanh

gelu = register_composite(
    Composite(
        name="nn.gelu",
        define=lambda x: (
            x / 2 * (1 + tanh(sqrt(2 / (4 * arctan(1))) * (x + 0.044715 * x * x * x)))
        ),
    )
)
