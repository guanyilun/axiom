"""Smooth sigmoid linear unit (SiLU), also known as swish."""

from . import Composite, register_composite
from .sigmoid import sigmoid

silu = register_composite(Composite(name="nn.silu", define=lambda x: x * sigmoid(x)))
