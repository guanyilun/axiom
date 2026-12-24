"""Functions available in Axiom source programs, also usable as ordinary Python.

Every function registered in ``axiom.ops`` whose path is in axiom.numpy, with
sum and size.
"""

from .array_ops import size, sum
from .ops import exports as _exports

globals().update(_exports("numpy"))

__all__ = ["size", "sum", *sorted(_exports("numpy"))]  # noqa: PLE0604  Names from the registry.
