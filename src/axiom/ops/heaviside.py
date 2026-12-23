"""heaviside: the Heaviside step, 0 below zero, h at zero, 1 above zero."""

from . import Composite, register_composite
from .where import where

heaviside = register_composite(
    Composite(
        name="heaviside",
        define=lambda x, h: where(x < 0, 0, where(0 < x, 1, h)),
        numpy="heaviside",
        arity=2,
    )
)
