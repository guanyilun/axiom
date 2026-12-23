"""The mean of a vector: its sum divided by its length, defined when nonempty."""

from ..array_ops import size, sum
from . import Composite, register_composite

mean = register_composite(
    Composite(name="mean", define=lambda x: sum(x) / size(x), numpy="mean")
)
