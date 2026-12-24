"""Functions available in Axiom source programs, also usable as ordinary Python.

Every function registered in ``axiom.ops`` whose path is in axiom.numpy, with
sum, size and the operations on conditions, such as all and logical_or.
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

globals().update(_exports("numpy"))

__all__ = [  # noqa: PLE0604  Names from the registry.
    "all",
    "any",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "size",
    "sum",
    *sorted(_exports("numpy")),
]
