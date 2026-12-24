"""Hard sigmoid activation, formed from ReLU6."""

from . import Composite, register_composite
from .nn_relu6 import relu6

hard_sigmoid = register_composite(
    Composite(name="nn.hard_sigmoid", define=lambda x: relu6(x + 3) / 6)
)
