"""Reading and replacing entries, with the syntax of NumPy and JAX.

``x[0]``, ``x[-1]``, ``A[:, 0]`` and ``x.at[0].set(v)`` take literal indices.
JAX reads the nearest entry when an index is out of range and leaves out an
update there. Here the index must be in range: for a named size that is a
condition of the program.
"""

import operator


def _largest(a, b):
    from .ops.maximum import maximum

    return maximum(a, b)


def _smallest(a, b):
    from .ops.minimum import minimum

    return minimum(a, b)


# Methods of x.at[index], and how each combines the old value with the new.
UPDATES = {
    "set": None,
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "mul": operator.mul,
    "divide": operator.truediv,
    "max": _largest,
    "min": _smallest,
}


class At:
    """x.at while a frontend records; x.at[index].set(v) is an updated copy."""

    __slots__ = ("array",)

    def __init__(self, array):
        self.array = array

    def __getitem__(self, index):
        return _Place(self.array, index if isinstance(index, tuple) else (index,))


class _Place:
    __slots__ = ("array", "index")

    def __init__(self, array, index):
        self.array, self.index = array, index

    def __getattr__(self, name):
        if name not in UPDATES:
            raise AttributeError(f"x.at[index].{name} is not available")
        return lambda value: self.array._axiom_update(self.index, name, value)


def read(array, index: tuple):
    """array[index] for an array with named sizes: an index or : per axis."""
    if all(whole(k) for k in index):
        _known(array, index)
        return array
    _known(array, index)
    first, *rest = index
    if whole(first):
        return read(array.T, tuple(rest))
    row = array._axiom_get(first)
    return read(row, tuple(rest)) if rest else row


def update(array, index: tuple, name: str, value):
    """array.at[index].name(value) for an array with named sizes."""
    combine = UPDATES[name]
    _known(array, index)
    if all(whole(k) for k in index):
        raise TypeError("an update takes the index of an entry, a row or a column")
    first, *rest = index
    if whole(first):
        return update(array.T, tuple(rest), name, value).T
    if not all(whole(k) for k in rest):
        value = update(array._axiom_get(first), tuple(rest), name, value)
    elif combine is not None:
        value = combine(array._axiom_get(first), value)
    return array._axiom_put(first, value)


def whole(k) -> bool:
    """Whether an index is `:`. Its parts can be symbols, which == would record."""
    return isinstance(k, slice) and (
        k.start is None and k.stop is None and k.step is None
    )


def _known(array, index):
    if len(index) > array._axiom_axes():
        raise TypeError("too many indices")
    if any(isinstance(k, slice) and not whole(k) for k in index):
        raise TypeError(
            "part of an array with a named size has no name for its size;"
            " only : is available"
        )
