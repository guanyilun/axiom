"""Evaluate the integers of a jaxpr that do not depend on the kernel's inputs.

At fixed sizes the positions a kernel reads are numbers, so they are computed here
instead of being described by an expression. The rules cover what JAX emits for
literal positions and for ``vmap``. An integer must fit int32, also if JAX has
64 bits for it, so none of the arithmetic below can wrap around.
"""

from dataclasses import dataclass


class Unsupported(ValueError):
    """The jaxpr contains something the reader has no rule for."""


@dataclass(frozen=True, eq=False)
class Integers:
    """An array of known integers, or of known conditions on them."""

    # A NumPy array of int64 or bool.
    entries: object
    dtype: str

    @property
    def shape(self) -> tuple[int, ...]:
        return self.entries.shape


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
