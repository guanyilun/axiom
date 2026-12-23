"""Logarithm of the logistic sigmoid, expressed via softplus."""

from . import Composite, register_composite
from .softplus import softplus

log_sigmoid = register_composite(
    Composite(
        name="nn.log_sigmoid",
        define=lambda x: 0 - softplus(0 - x),
        numpy=None,
    )
)
