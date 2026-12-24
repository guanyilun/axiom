"""The total soft-sign function x / (|x| + 1), exposed as axiom.nn.soft_sign."""

from . import Composite, register_composite
from .abs import abs

soft_sign = register_composite(
    Composite(
        name="nn.soft_sign",
        define=lambda x: x / (abs(x) + 1),
        numpy=None,
    )
)
