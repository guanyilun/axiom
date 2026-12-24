"""The values of a jaxpr as the reader sees them, and the arithmetic of positions.

At fixed sizes the positions a kernel reads are numbers, so they are computed here
instead of being described by an expression. The index of a loop is the only other
integer. The rules cover what JAX emits for literal positions, for ``vmap`` and for
entries at a loop's index. An integer must fit int32, also if JAX has
64 bits for it, so none of the arithmetic below can wrap around.
"""

from dataclasses import dataclass, replace

from ..core import Expr, Var

# The types a condition can have. As an integer it is 1 where it holds and 0 elsewhere.
FLAGS = ("bool", "int32", "int64")


class Unsupported(ValueError):
    """The jaxpr contains something the reader has no rule for."""


@dataclass(frozen=True)
class Value:
    """An array of the jaxpr: an expression, and how it fills the array.

    Entry k of ``axes`` is the axis of the expression that axis k of the array
    follows, or None where all entries along axis k are equal. So broadcasting
    and axes of size 1 need no expression of their own.

    The expression is a condition if the type is one of ``FLAGS``. JAX selects a
    branch by such an integer. No other integers are values of this kind.
    """

    expr: Expr
    axes: tuple[int | None, ...]
    shape: tuple[int, ...]
    dtype: str

    @property
    def followed(self) -> tuple[int, ...]:
        return tuple(k for k, a in enumerate(self.axes) if a is not None)


@dataclass(frozen=True, eq=False)
class Integers:
    """An array of known integers, or of known conditions on them."""

    # A NumPy array of int64 or bool.
    entries: object
    dtype: str

    @property
    def shape(self) -> tuple[int, ...]:
        return self.entries.shape


@dataclass(frozen=True)
class Index:
    """An array whose every entry is a loop's index plus an offset."""

    var: Var
    # The index is one of 0, ..., steps - 1.
    steps: int
    shape: tuple[int, ...]
    dtype: str
    offset: int = 0


def parameters(eqn, *known) -> tuple:
    """The values of these parameters. Any other must be absent or None."""
    params = dict(eqn.params)
    values = tuple(params.pop(name) for name in known)
    left = [name for name, value in params.items() if value is not None]
    if left:
        raise Unsupported(f"{eqn.primitive.name} with {', '.join(left)}")
    return values


def integers(entries, dtype) -> Integers:
    """These entries, if they are certain to be what JAX has in this type."""
    if str(dtype) not in ("int32", "int64"):
        raise Unsupported(f"entries of {dtype}")
    if entries.size and not -(2**31) <= entries.min() <= entries.max() < 2**31:
        raise Unsupported(f"an integer that {dtype} may not hold")
    return Integers(entries.astype("int64"), str(dtype))


def evaluate(eqn, args) -> Integers:
    """The result of a primitive whose operands are all known."""
    import numpy as np

    name = eqn.primitive.name
    entries = [arg.entries for arg in args]
    kinds = [arg.dtype for arg in args]
    if name == "iota":
        axis, shape, dtype = parameters(eqn, "dimension", "shape", "dtype")
        along = [size if k == axis else 1 for k, size in enumerate(shape)]
        # Checked here too, because counting to a larger size takes the memory.
        if shape[axis] >= 2**31:
            raise Unsupported("an integer that int32 may not hold")
        counted = np.arange(shape[axis], dtype="int64").reshape(along)
        return integers(np.broadcast_to(counted, shape), dtype)
    if name == "broadcast_in_dim":
        shape, places = parameters(eqn, "shape", "broadcast_dimensions")
        along = [1] * len(shape)
        for size, place in zip(entries[0].shape, places, strict=True):
            along[place] = size
        spread = np.broadcast_to(entries[0].reshape(along), shape)
        return Integers(spread, kinds[0])
    if name == "concatenate":
        (axis,) = parameters(eqn, "dimension")
        if "bool" not in kinds and len(set(kinds)) == 1:
            return Integers(np.concatenate(entries, axis), kinds[0])
    elif name in ("lt", "add", "select_n"):
        parameters(eqn)
        # Scalars apply everywhere. Nothing else is repeated.
        if len({e.shape for e in entries if e.shape}) > 1:
            raise Unsupported(f"{name} of integers of several shapes")
        if name == "select_n" and kinds[0] == "bool" and len(kinds) == 3:
            # The cases are in the order False, True.
            which, no, yes = entries
            if kinds[1] == kinds[2] != "bool":
                return Integers(np.where(which, yes, no), kinds[1])
        elif name != "select_n" and kinds[0] == kinds[1] != "bool":
            if name == "lt":
                return Integers(entries[0] < entries[1], "bool")
            return integers(entries[0] + entries[1], kinds[0])
    raise Unsupported(f"{name} of {' and '.join(kinds)}")


def _range(value) -> tuple[int, int]:
    """The smallest and the largest entry there can be."""
    if isinstance(value, Index):
        return value.offset, value.offset + value.steps - 1
    return int(value.entries.min()), int(value.entries.max())


def follow(eqn, args) -> Index | Integers:
    """The result of a primitive on a loop's index and known integers.

    Conditions must be the same in every step, and entries equal within one.
    """
    import numpy as np

    name = eqn.primitive.name
    kinds = [arg.dtype for arg in args]
    if name == "broadcast_in_dim":
        shape, _ = parameters(eqn, "shape", "broadcast_dimensions")
        return replace(args[0], shape=tuple(shape))
    if name not in ("lt", "add", "select_n"):
        raise Unsupported(f"{name} of a loop's index")
    parameters(eqn)
    if name == "select_n":
        which, *cases = args
        if isinstance(which, Integers) and which.dtype == "bool" and len(cases) == 2:
            low, high = _range(which)
            if low == high and kinds[1] == kinds[2]:
                return cases[low]
    elif kinds[0] == kinds[1]:
        (low, high), (other_low, other_high) = map(_range, args)
        if name == "lt" and (high < other_low or low >= other_high):
            shape = args[0].shape or args[1].shape
            return Integers(np.full(shape, high < other_low), "bool")
        if name == "add":
            index, by = args if isinstance(args[0], Index) else args[::-1]
            # The entries of an index are equal, so what is added must be too. That
            # the index has only one value says nothing about the other entries.
            if isinstance(by, Integers) and _range(by)[0] == _range(by)[1]:
                offset = index.offset + _range(by)[0]
                if -(2**31) <= offset and offset + index.steps <= 2**31:
                    shape = index.shape or by.shape
                    return replace(index, offset=offset, shape=shape)
    raise Unsupported(f"{name} that depends on a loop's index")
