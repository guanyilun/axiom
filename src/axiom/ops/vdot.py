"""The dot product of the conjugate of one vector with another vector."""

from ..array_ops import sum
from . import Composite, register_composite
from .conj import conj

vdot = register_composite(
    Composite(name="vdot", define=lambda x, y: sum(conj(x) * y), numpy="vdot", arity=2)
)
