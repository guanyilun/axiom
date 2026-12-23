"""Squareplus activation, ``(x + sqrt(x*x + b)) / 2`` (default b=4)."""

from . import Composite, register_composite
from .sqrt import sqrt

squareplus = register_composite(
    Composite(
        name="nn.squareplus",
        define=lambda x, b: (x + sqrt(x * x + b)) / 2,
        arity=2,
        defaults=(4,),
    )
)
