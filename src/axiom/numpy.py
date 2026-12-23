"""Functions available in Axiom source programs, also usable as ordinary Python."""

from .array_ops import size, sum
from .ops import composite_named as _composite
from .ops import get as _get

abs = _get("abs")
cbrt = _get("cbrt")
cos = _get("cos")
dot = _composite("dot")
exp = _get("exp")
expm1 = _composite("expm1")
log = _get("log")
log2 = _get("log2")
log10 = _get("log10")
log1p = _composite("log1p")
maximum = _get("maximum")
mean = _composite("mean")
minimum = _get("minimum")
norm = _composite("norm")
sigmoid = _composite("sigmoid")
sin = _get("sin")
sinh = _get("sinh")
softplus = _composite("softplus")
sqrt = _get("sqrt")
square = _composite("square")
std = _composite("std")
tan = _get("tan")
var = _composite("var")
where = _get("where")

__all__ = [
    "abs",
    "cbrt",
    "cos",
    "dot",
    "exp",
    "expm1",
    "log",
    "log1p",
    "log2",
    "log10",
    "maximum",
    "mean",
    "minimum",
    "norm",
    "sigmoid",
    "sin",
    "sinh",
    "size",
    "softplus",
    "sqrt",
    "square",
    "std",
    "sum",
    "tan",
    "var",
    "where",
]
