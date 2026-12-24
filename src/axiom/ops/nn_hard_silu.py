"""Hard SiLU activation, defined from hard sigmoid."""

from . import Composite, register_composite
from .nn_hard_sigmoid import hard_sigmoid

hard_silu = register_composite(
    Composite(name="nn.hard_silu", define=lambda x: x * hard_sigmoid(x))
)
