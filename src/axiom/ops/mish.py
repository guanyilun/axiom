"""Mish activation: x * tanh(softplus(x))."""

from . import Composite, register_composite
from .softplus import softplus
from .tanh import tanh

mish = register_composite(
    Composite(name="nn.mish", define=lambda x: x * tanh(softplus(x)), numpy=None)
)
