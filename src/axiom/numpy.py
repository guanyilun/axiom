"""Functions available in Axiom source programs, also usable as ordinary Python."""

from .array_ops import size, sum
from .ops import composite_named as _composite
from .ops import get as _get

abs = _get("abs")
cos = _get("cos")
dot = _composite("dot")
exp = _get("exp")
log = _get("log")
maximum = _get("maximum")
mean = _composite("mean")
minimum = _get("minimum")
sin = _get("sin")
sqrt = _get("sqrt")
std = _composite("std")
var = _composite("var")
where = _get("where")

__all__ = [
    "abs",
    "cos",
    "dot",
    "exp",
    "log",
    "maximum",
    "mean",
    "minimum",
    "sin",
    "size",
    "sqrt",
    "std",
    "sum",
    "var",
    "where",
]
