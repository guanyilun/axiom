"""Reductions of arrays along an axis, with NumPy's names and meaning.

Over arrays with named sizes a reduction is one ``Reduce`` node. Over arrays of
fixed size it is written out: a sum of rows, or a stack of partial sums.
"""

from collections.abc import Callable
from dataclasses import dataclass

from .array_ops import symbolic
from .shapes import _axis, _stack, flatten, record, take


@dataclass(frozen=True)
class Reduction:
    """prod, max, cumsum and others: entries combined by one operation."""

    name: str
    op: str
    # Two values to one.
    combine: Callable
    running: bool = False

    def __call__(self, x, axis=None):
        if axis is not None and type(axis) is not int:
            raise TypeError(f"{self.name} takes one literal axis")
        if symbolic(x):
            return x._axiom_reduce(self, axis)
        if isinstance(x, tuple | list):
            return self.exact(x, axis)
        import numpy as np

        return getattr(np, self.name)(x, axis=axis)

    def fold(self, items):
        """All items combined, or the results after each one."""
        found = [items[0]]
        for item in items[1:]:
            found.append(self.combine(found[-1], item))
        return tuple(found) if self.running else found[-1]

    def exact(self, x, axis):
        """The value at nested tuples of exact numbers."""
        from .backends.exact import evaluate
        from .core import Matrix, Var, Vector, reduce

        rows = x and isinstance(x[0], tuple | list)
        array = Var("x", Matrix("m", "n") if rows else Vector("n"))
        value = tuple(map(tuple, x)) if rows else tuple(x)
        if self.running and axis is None and rows:
            array, value = Var("x", Vector("n")), flatten(value)
        return evaluate(reduce(self.op, array, axis, self.running), {array: value})

    def written_out(self, x, axis):
        """The definition on a recorded array of fixed size."""
        shape = x._axiom_shape()
        if axis is None and len(shape) > 1:
            x = record(flatten, (x,))
            shape = x._axiom_shape()
        axis = 0 if axis is None else _axis(axis, len(shape))
        if axis:
            rows = [
                record(lambda v, k=k: take(v, (slice(None), k)), (x,))
                for k in range(shape[1])
            ]
        else:
            rows = [x._axiom_entry(k) for k in range(shape[0])]
        result = self.fold(rows)
        if not self.running:
            return result
        return record(lambda *parts: _stack(parts, axis), result)


def _largest(a, b):
    from .ops.maximum import maximum

    return maximum(a, b)


def _smallest(a, b):
    from .ops.minimum import minimum

    return minimum(a, b)


def _add(a, b):
    return a + b


def _multiply(a, b):
    return a * b


SUM = Reduction("sum", "sum", _add)
REDUCTIONS = {
    r.name: r
    for r in (
        Reduction("prod", "prod", _multiply),
        Reduction("max", "max", _largest),
        Reduction("min", "min", _smallest),
        Reduction("cumsum", "sum", _add, running=True),
        Reduction("cumprod", "prod", _multiply, running=True),
    )
}
# NumPy's other names of the same functions.
REDUCTIONS["amax"], REDUCTIONS["amin"] = REDUCTIONS["max"], REDUCTIONS["min"]
