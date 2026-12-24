"""Functions available in Axiom source programs, also usable as ordinary Python.

Every function registered in ``axiom.ops`` whose path is in axiom.numpy, with
sum, size and the operations on conditions, such as all and logical_or,
the reductions in ``axiom.reductions`` and the rearrangements of fixed-size
arrays in ``axiom.shapes``.
"""

from .array_ops import (
    all,
    any,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    size,
    sum,
)
from .ops import exports as _exports
from .reductions import REDUCTIONS as _REDUCTIONS
from .shapes import SHAPINGS as _SHAPINGS

globals().update(_exports("numpy"))
globals().update(_SHAPINGS)
globals().update(_REDUCTIONS)

__all__ = [  # noqa: PLE0604  Names from the registry.
    "all",
    "any",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "size",
    "sum",
    *sorted({**_exports("numpy"), **_SHAPINGS, **_REDUCTIONS}),
]
