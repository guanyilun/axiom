"""The mean of an array or along an axis, defined when there are entries."""

from ..array_ops import size, sum
from . import Composite, register_composite

mean = register_composite(
    Composite(
        name="mean",
        define=lambda x, axis=None: sum(x, axis) / size(x, axis),
        numpy="mean",
        options=("axis",),
    )
)
