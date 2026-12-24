"""How many entries differ from 0."""

from ..array_ops import sum
from . import Composite, register_composite
from .where import where

count_nonzero = register_composite(
    Composite(
        name="count_nonzero",
        define=lambda x, axis=None: sum(where(x != 0, 1, 0), axis),
        numpy="count_nonzero",
        options=("axis",),
    )
)
