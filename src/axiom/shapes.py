"""Functions that rearrange the entries of fixed-size arrays.

Each function is defined once, on nested tuples, in which it only moves
entries. On ordinary tuples that is its value. While a frontend records, the
tuples hold positions in the operands, and the result is one ``Rearrange``
node that every layer interprets the same way. NumPy arrays use NumPy.
"""

import operator
from collections.abc import Callable
from dataclasses import dataclass
from math import prod

from .array_ops import symbolic


def dims(x) -> tuple[int, ...]:
    """The shape of a rectangular nested tuple. Anything else is an entry."""
    if not isinstance(x, tuple | list):
        return ()
    if not x:
        raise ValueError("arrays must have at least one entry")
    shapes = {dims(row) for row in x}
    if len(shapes) != 1:
        raise ValueError("ragged array")
    return (len(x), *shapes.pop())


def flatten(x) -> tuple:
    """Entries in row-major order."""
    if not isinstance(x, tuple | list):
        return (x,)
    return tuple(v for row in x for v in flatten(row))


def nested(entries, shape: tuple[int, ...]):
    """The array of this shape with these entries in row-major order."""
    if not shape:
        (entry,) = entries
        return entry
    step = len(entries) // shape[0]
    return tuple(
        nested(entries[k * step : (k + 1) * step], shape[1:]) for k in range(shape[0])
    )


def _axis(axis, ndim):
    if type(axis) is not int or not -ndim <= axis < ndim:
        raise ValueError(f"axis {axis} is out of range for {ndim} dimensions")
    return axis % ndim


def _size(shape):
    sizes = shape if isinstance(shape, tuple | list) else (shape,)
    if any(type(s) is not int for s in sizes):
        raise TypeError("expected literal integer sizes")
    return tuple(sizes)


def _reshape(x, shape):
    entries, sizes = flatten(x), _size(shape)
    if sizes.count(-1) == 1:
        known = prod(s for s in sizes if s != -1)
        if known <= 0 or len(entries) % known:
            raise ValueError(f"cannot reshape {len(entries)} entries into {sizes}")
        sizes = tuple(len(entries) // known if s == -1 else s for s in sizes)
    if any(s <= 0 for s in sizes) or prod(sizes) != len(entries):
        raise ValueError(f"cannot reshape {len(entries)} entries into {sizes}")
    return nested(entries, sizes)


def _concatenate(arrays, axis=0):
    shapes = [dims(a) for a in arrays]
    if not shapes or any(len(s) != len(shapes[0]) for s in shapes) or not shapes[0]:
        raise ValueError("concatenate expects arrays of the same dimension")
    axis = _axis(axis, len(shapes[0]))
    if len({s[:axis] + s[axis + 1 :] for s in shapes}) != 1:
        raise ValueError("arrays differ in size off the concatenation axis")
    if axis == 0:
        return tuple(row for a in arrays for row in a)
    return tuple(_concatenate(rows, axis - 1) for rows in zip(*arrays, strict=True))


def _stack(arrays, axis=0):
    shapes = {dims(a) for a in arrays}
    if len(shapes) != 1:
        raise ValueError("stack expects arrays of one shape")
    axis = _axis(axis, len(shapes.pop()) + 1)
    if axis == 0:
        return tuple(arrays)
    return tuple(_stack(rows, axis - 1) for rows in zip(*arrays, strict=True))


def _hstack(arrays):
    arrays = [a if dims(a) else (a,) for a in arrays]
    return _concatenate(arrays, 1 if arrays and len(dims(arrays[0])) > 1 else 0)


def _vstack(arrays):
    rows = [a if len(dims(a)) > 1 else (a if dims(a) else (a,),) for a in arrays]
    return _concatenate(rows)


def _flip(x, axis=None):
    shape = dims(x)
    chosen = range(len(shape)) if axis is None else (_axis(axis, len(shape)),)

    def visit(v, depth):
        if depth == len(shape):
            return v
        rows = tuple(visit(row, depth + 1) for row in v)
        return rows[::-1] if depth in chosen else rows

    return visit(x, 0)


def _roll(x, shift, axis=None):
    if type(shift) is not int:
        raise TypeError("expected a literal integer shift")
    if axis is None:
        entries = flatten(x)
        k = -shift % len(entries)
        return nested(entries[k:] + entries[:k], dims(x))
    if _axis(axis, len(dims(x))):
        return tuple(_roll(row, shift, 0) for row in x)
    k = -shift % len(x)
    return tuple(x[k:]) + tuple(x[:k])


def _diff(x):
    shape = dims(x)
    if not shape or shape[-1] < 2:
        raise ValueError("diff expects at least two entries along the last axis")
    lead = (slice(None),) * (len(shape) - 1)
    return take(x, (*lead, slice(1, None))), take(x, (*lead, slice(None, -1)))


def _outer(a, b):
    left, right = flatten(a), flatten(b)
    return tuple((v,) * len(right) for v in left), (right,) * len(left)


def _chosen(size: int, index) -> list[int]:
    """The positions an integer, slice or tuple of integers names on an axis."""
    if isinstance(index, slice):
        return list(range(size)[index])
    positions = index if isinstance(index, tuple | list) else (index,)
    if any(type(k) is not int or not -size <= k < size for k in positions):
        raise ValueError("expected an in-bounds literal index")
    return [k % size for k in positions]


def _checked(x, index: tuple):
    if not isinstance(x, tuple | list):
        raise TypeError("too many indices")
    if sum(isinstance(k, tuple | list) for k in index) > 1:
        # NumPy pairs them up, which is easily mistaken for a block.
        raise ValueError("expected a list of indices for one axis only")


def take(x, index: tuple):
    """x[index] for integers, slices and one list of integers."""
    if not index:
        return x
    _checked(x, index)
    first, *rest = index
    rows = tuple(take(x[k], tuple(rest)) for k in _chosen(len(x), first))
    return rows[0] if type(first) is int else rows


def put(x, index: tuple, new):
    """x with the entries at an index replaced: by one entry, or an array of
    the shape of x[index]."""
    shape = dims(take(x, index))
    if dims(new) not in ((), shape):
        raise ValueError(f"cannot put shape {dims(new)} in place of {shape}")
    if not dims(new):
        new = nested((new,) * prod(shape), shape)
    return _put(x, index, new)


def _put(x, index, new):
    if not index:
        return new
    first, *rest = index
    positions = _chosen(len(x), first)
    if len(set(positions)) != len(positions):
        raise ValueError("an update takes each index once")
    rows = list(x)
    for k, position in enumerate(positions):
        part = new if type(first) is int else new[k]
        rows[position] = _put(x[position], tuple(rest), part)
    return tuple(rows)


@dataclass(frozen=True)
class Position:
    """An entry of an operand while a frontend records."""

    operand: int
    entry: int


def _shape_of(x) -> tuple[int, ...]:
    return x._axiom_shape() if symbolic(x) else ()


@dataclass(frozen=True)
class Shaping:
    """A function that moves entries, then may combine the resulting arrays."""

    name: str
    define: Callable
    # Leading array parameters: "one", "two" or "many" (a tuple of arrays).
    # The remaining parameters are literals, given by position or by name.
    arrays: str
    literals: tuple[str, ...] = ()
    combine: Callable | None = None

    def split(self, args, keywords):
        """The array arguments and the literal ones, by name."""
        count = 2 if self.arrays == "two" else 1
        extra = args[count:]
        if (
            len(args) < count
            or len(extra) > len(self.literals)
            or not set(keywords) <= set(self.literals[len(extra) :])
        ):
            raise TypeError(f"unexpected arguments of {self.name}")
        arrays = args[0] if self.arrays == "many" else args[:count]
        if not isinstance(arrays, tuple | list):
            raise TypeError(f"{self.name} expects a tuple of arrays")
        return tuple(arrays), {**dict(zip(self.literals, extra)), **keywords}

    def apply(self, arrays, literals):
        if self.arrays == "many":
            return self.define(arrays, **literals)
        return self.define(*arrays, **literals)

    def __call__(self, *args, **keywords):
        arrays, literals = self.split(args, keywords)
        if any(symbolic(a) for a in arrays):
            return record(lambda *xs: self.apply(xs, literals), arrays, self.combine)
        if any(isinstance(a, tuple | list) for a in arrays):
            result = self.apply(arrays, literals)
            return result if self.combine is None else _combined(self.combine, result)
        import numpy as np

        return getattr(np, self.name)(*args, **keywords)


def _combined(combine, parts):
    """Arithmetic on arrays of exact numbers, as nested tuples."""
    import numpy as np

    result = combine(*(np.array(p, dtype=object) for p in parts))

    def frozen(x):
        return tuple(map(frozen, x)) if isinstance(x, list) else x

    return frozen(result.tolist()) if hasattr(result, "tolist") else result


def record(define, arrays, combine=None):
    """Run a definition on positions, and record where each entry comes from."""
    owner = next(a for a in arrays if symbolic(a))
    positions = []
    for k, a in enumerate(arrays):
        shape = _shape_of(a)
        entries = tuple(Position(k, i) for i in range(prod(shape)))
        positions.append(nested(entries, shape))
    result = define(*positions)
    parts = [
        _moved(owner, arrays, part)
        for part in ((result,) if combine is None else result)
    ]
    return parts[0] if combine is None else combine(*parts)


def _moved(owner, arrays, part):
    """One array of entries of the operands and literal numbers, such as 0."""
    numbers = tuple(
        dict.fromkeys(p for p in flatten(part) if not isinstance(p, Position))
    )
    place = {v: Position(len(arrays) + k, 0) for k, v in enumerate(numbers)}
    entries = [p if isinstance(p, Position) else place[p] for p in flatten(part)]
    return owner._axiom_rearrange(
        (*arrays, *numbers), tuple((p.operand, p.entry) for p in entries), dims(part)
    )


reshape = Shaping("reshape", _reshape, "one", ("shape",))
ravel = Shaping("ravel", flatten, "one")
concatenate = Shaping("concatenate", _concatenate, "many", ("axis",))
stack = Shaping("stack", _stack, "many", ("axis",))
hstack = Shaping("hstack", _hstack, "many")
vstack = Shaping("vstack", _vstack, "many")
flip = Shaping("flip", _flip, "one", ("axis",))
roll = Shaping("roll", _roll, "one", ("shift", "axis"))
diff = Shaping("diff", _diff, "one", (), operator.sub)
outer = Shaping("outer", _outer, "two", (), operator.mul)


def register_shaping(function: Shaping) -> Shaping:
    """Add a function defined in a module of ``axiom.ops`` to axiom.numpy."""
    if SHAPINGS.setdefault(function.name, function) is not function:
        raise ValueError(f"function {function.name} is already registered")
    return function


SHAPINGS = {
    f.name: f
    for f in (
        reshape,
        ravel,
        concatenate,
        stack,
        hstack,
        vstack,
        flip,
        roll,
        diff,
        outer,
    )
}
