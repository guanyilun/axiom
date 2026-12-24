"""The dot product of two vectors: the sum of their entrywise products."""

from ..array_ops import sum
from . import Composite, register_composite

dot = register_composite(
    Composite(name="dot", define=lambda x, y: sum(x * y), numpy="dot", arity=2)
)
