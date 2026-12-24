"""More functions of fixed-size arrays that move entries or fill in zeros.

Each has NumPy's name and meaning for vectors and matrices. Some then combine
the arrays they arranged: kron multiplies two of them, trace adds up one.
"""

from ..array_ops import sum
from ..shapes import (
    Shaping,
    _axis,
    _concatenate,
    _flip,
    _size,
    dims,
    flatten,
    nested,
    register_shaping,
)


def _shape(x, *counts):
    """The shape of x, which must have one of these numbers of axes."""
    shape = dims(x)
    if len(shape) not in counts:
        raise ValueError(f"expected {' or '.join(map(str, counts))} dimensions")
    return shape


def _whole(k):
    if type(k) is not int:
        raise TypeError("expected a literal integer")
    return k


def _transposed(x):
    return tuple(zip(*x, strict=True))


def _build(shape, entry):
    """The matrix with entry(i, j) at row i and column j."""
    rows, columns = shape
    return tuple(tuple(entry(i, j) for j in range(columns)) for i in range(rows))


def _repeat(x, repeats, axis=None):
    if _whole(repeats) < 1:
        raise ValueError("expected one or more repeats")
    if axis is None:
        x, axis = flatten(x), 0
    if _axis(axis, len(dims(x))):
        return tuple(_repeat(row, repeats, 0) for row in x)
    return tuple(row for row in x for _ in range(repeats))


def _tile(x, reps):
    counts = _size(reps)
    if any(k < 1 for k in counts):
        raise ValueError("expected one or more repeats")
    shape = dims(x)
    axes = max(len(shape), len(counts))
    if axes not in (1, 2):
        raise ValueError("expected a vector or matrix")
    x = nested(flatten(x), (1,) * (axes - len(shape)) + shape)
    counts = (1,) * (axes - len(counts)) + counts
    for axis, k in enumerate(counts):
        x = _concatenate((x,) * k, axis)
    return x


def _diagonal(x, offset=0):
    rows, columns = _shape(x, 2)
    k = _whole(offset)
    found = tuple(x[i][i + k] for i in range(rows) if 0 <= i + k < columns)
    if not found:
        raise ValueError("the diagonal has no entries")
    return found


def _diag(x, k=0):
    shape = _shape(x, 1, 2)
    if len(shape) == 2:
        return _diagonal(x, k)
    side = shape[0] + abs(_whole(k))
    first = max(-k, 0)
    return _build((side, side), lambda i, j: x[i - first] if j - i == k else 0)


def _tril(x, k=0):
    shape = _shape(x, 2)
    return _build(shape, lambda i, j: x[i][j] if j - i <= _whole(k) else 0)


def _triu(x, k=0):
    shape = _shape(x, 2)
    return _build(shape, lambda i, j: x[i][j] if j - i >= _whole(k) else 0)


def _pad(x, pad_width):
    """Zeros around x: one width, (before, after), or one such pair per axis."""
    shape = _shape(x, 1, 2)
    widths = pad_width
    if type(widths) is int:
        widths = ((widths, widths),)
    elif isinstance(widths, tuple | list) and all(type(w) is int for w in widths):
        widths = (tuple(widths) if len(widths) == 2 else tuple(widths) * 2,)
    if len(widths) == 1:
        widths = tuple(widths) * len(shape)
    if len(widths) != len(shape) or any(
        len(w) != 2 or any(_whole(k) < 0 for k in w) for w in widths
    ):
        raise ValueError("expected nonnegative widths before and after each axis")

    def along(rows, zero, width):
        before, after = width
        return (zero,) * before + tuple(rows) + (zero,) * after

    if len(shape) == 1:
        return along(x, 0, widths[0])
    rows = [along(row, 0, widths[1]) for row in x]
    return along(rows, (0,) * len(rows[0]), widths[0])


def _fliplr(x):
    _shape(x, 2)
    return _flip(x, 1)


def _rot90(x, k=1):
    _shape(x, 2)
    for _ in range(_whole(k) % 4):
        x = _transposed(x)[::-1]
    return x


def _swapaxes(x, axis1, axis2):
    axes = len(_shape(x, 1, 2))
    same = _axis(axis1, axes) == _axis(axis2, axes)
    return tuple(x) if same else _transposed(x)


def _moveaxis(x, source, destination):
    # With two axes, moving one is swapping them.
    return _swapaxes(x, source, destination)


def _expand_dims(x, axis):
    # An entry becomes a vector, and a vector a matrix.
    axes = len(_shape(x, 0, 1)) + 1
    if _axis(axis, axes) == 0:
        return (x,)
    return tuple((v,) for v in x)


def _squeeze(x, axis=None):
    shape = _shape(x, 1, 2)
    chosen = range(len(shape)) if axis is None else (_axis(axis, len(shape)),)
    if axis is not None and shape[chosen[0]] != 1:
        raise ValueError("only an axis of size 1 can be removed")
    kept = tuple(d for k, d in enumerate(shape) if d != 1 or k not in chosen)
    return nested(flatten(x), kept)


def _ediff1d(x):
    entries = flatten(x)
    if len(entries) < 2:
        raise ValueError("expected at least two entries")
    return entries[1:], entries[:-1]


def _neighbors(x):
    """Each entry with the next one."""
    _shape(x, 1)
    return _ediff1d(x)


def _kron(a, b):
    left, right = dims(a), dims(b)
    if len(left) != len(right) or len(left) not in (1, 2):
        raise ValueError("kron expects two vectors or two matrices")
    if len(left) == 1:
        return tuple(v for v in a for _ in b), tuple(b) * len(a)
    (m, n), (p, q) = left, right
    shape = (m * p, n * q)
    return (
        _build(shape, lambda i, j: a[i // p][j // q]),
        _build(shape, lambda i, j: b[i % p][j % q]),
    )


def _convolve(a, v):
    """The matrix whose product with v is the convolution."""
    (m,), (n,) = _shape(a, 1), _shape(v, 1)
    shape = (m + n - 1, n)
    return _build(shape, lambda i, j: a[i - j] if 0 <= i - j < m else 0), tuple(v)


def _correlate(a, v):
    """Sums of a[k + j] * v[j] where v lies inside a, NumPy's mode "valid"."""
    (m,), (n,) = _shape(a, 1), _shape(v, 1)
    if n > m:
        raise ValueError("expected the second vector to be the shorter one")
    return _build((m - n + 1, n), lambda i, j: a[i + j]), tuple(v)


def _times(a, b):
    return a * b


def _apply(matrix, vector):
    return matrix @ vector


def _minus(a, b):
    return a - b


def _trapezoids(a, b):
    return sum((a + b) / 2)


for _function in (
    Shaping("repeat", _repeat, "one", ("repeats", "axis")),
    Shaping("tile", _tile, "one", ("reps",)),
    Shaping("diagonal", _diagonal, "one", ("offset",)),
    Shaping("diag", _diag, "one", ("k",)),
    Shaping("tril", _tril, "one", ("k",)),
    Shaping("triu", _triu, "one", ("k",)),
    Shaping("pad", _pad, "one", ("pad_width",)),
    Shaping("fliplr", _fliplr, "one"),
    Shaping("flipud", lambda x: _flip(x, 0), "one"),
    Shaping("rot90", _rot90, "one", ("k",)),
    Shaping("swapaxes", _swapaxes, "one", ("axis1", "axis2")),
    Shaping("moveaxis", _moveaxis, "one", ("source", "destination")),
    Shaping("expand_dims", _expand_dims, "one", ("axis",)),
    Shaping("squeeze", _squeeze, "one", ("axis",)),
    Shaping("ediff1d", _ediff1d, "one", (), _minus),
    Shaping("trapezoid", _neighbors, "one", (), _trapezoids),
    Shaping("trace", lambda x: (_diagonal(x),), "one", (), sum),
    Shaping("kron", _kron, "two", (), _times),
    Shaping("convolve", _convolve, "two", (), _apply),
    Shaping("correlate", _correlate, "two", (), _apply),
):
    register_shaping(_function)
