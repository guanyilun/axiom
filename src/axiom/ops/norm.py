"""The Euclidean norm of a vector: sqrt(dot(x, x)), total.

NumPy computes it as ``numpy.linalg.norm`` on a vector; the definition is the
square root of the sum of squares, which every layer follows. The empty vector
has norm 0.
"""

from ..array_ops import symbolic
from . import Composite, register_composite
from .dot import dot
from .sqrt import sqrt


def define(x):
    """sqrt(dot(x, x)).

    Ordinary boolean/integer arrays are promoted to floating point first, as
    ``numpy.linalg.norm`` does: otherwise ``x * x`` wraps in the array dtype
    (int8 [12] -> 144 wraps to -112 -> NaN) and booleans collapse (True * True
    = True -> 1 instead of sqrt(2)). Symbolic values are untouched, so the
    traced expression is still ``Real.sqrt (sum i, x i * x i)``.
    """
    dtype = getattr(x, "dtype", None)
    if not symbolic(x) and dtype is not None and dtype.kind in "biu":
        x = x * 1.0
    return sqrt(dot(x, x))


norm = register_composite(Composite(name="norm", define=define, numpy=None))
