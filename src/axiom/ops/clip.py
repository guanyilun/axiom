"""Clip a real value to the interval bounded by lo and hi."""

from . import Composite, register_composite
from .maximum import maximum
from .minimum import minimum

clip = register_composite(
    Composite(
        name="clip",
        define=lambda x, lo, hi: minimum(maximum(x, lo), hi),
        numpy="clip",
        arity=3,
    )
)
