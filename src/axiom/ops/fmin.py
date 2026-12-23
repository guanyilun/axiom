"""The smaller of two reals (alias of minimum)."""

from . import Composite, register_composite
from .minimum import minimum

fmin = register_composite(
    Composite(name="fmin", define=lambda x, y: minimum(x, y), numpy="fmin", arity=2)
)
