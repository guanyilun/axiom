"""Indexing, transposes, calls and tuples of source programs."""

from dataclasses import dataclass, field
from math import prod
from typing import Literal

from .expressions import Expr, Unary
from .types import (
    COMPLEX,
    ONE_MATRIX,
    REAL,
    Linear,
    Matrix,
    Product,
    Sort,
    Stack,
    Vector,
    array_of,
    entry_of,
    named,
    shape_of,
)

_INDEX = "expected an in-bounds, nonnegative literal index"


@dataclass(frozen=True)
class Index(Expr):
    """A literal subscript. A matrix row is a vector; an entry is a number."""

    arg: Expr
    index: int | tuple[int, ...]
    sort: Sort = field(init=False)

    @property
    def children(self):
        return (self.arg,)

    def __post_init__(self):
        self._inherit_space(self.arg)
        positions = self.index if isinstance(self.index, tuple) else (self.index,)
        sort = self.arg.sort
        if not positions:
            raise ValueError(_INDEX)
        for i in positions:
            if type(i) is not int or i < 0:
                raise ValueError(_INDEX)
            if isinstance(sort, Matrix) and not named(sort) and i < sort.rows:
                sort = Vector(sort.cols, sort.entry)
            elif isinstance(sort, Vector) and not named(sort) and i < sort.length:
                sort = sort.entry
            else:
                raise ValueError(_INDEX)
        object.__setattr__(self, "sort", sort)


@dataclass(frozen=True)
class Rearrange(Expr):
    """An array whose entries are entries of the operands.

    ``entries`` lists, in row-major order, the operand and the row-major
    position within it that each entry of the result comes from.
    """

    args: tuple[Expr, ...]
    entries: tuple[tuple[int, int], ...]
    shape: tuple[int, ...]
    sort: Sort = field(init=False)

    @property
    def children(self):
        return self.args

    def __post_init__(self):
        self._inherit_space(*self.args)
        sizes = []
        for arg in self.args:
            shape = shape_of(arg.sort)
            if (
                entry_of(arg.sort) is None
                or entry_of(arg.sort) is not entry_of(self.args[0].sort)
                or any(isinstance(d, str) for d in shape)
            ):
                raise TypeError(f"expected arrays of fixed size, not {arg.sort}")
            sizes.append(prod(shape))
        for operand, entry in self.entries:
            if not 0 <= operand < len(sizes) or not 0 <= entry < sizes[operand]:
                raise ValueError("rearrangement refers to a missing entry")
        if prod(self.shape) != len(self.entries) or len(self.shape) not in (1, 2):
            raise ValueError("expected a vector or matrix with one source per entry")
        entry = entry_of(self.args[0].sort) if self.args else REAL
        sort = array_of(self.shape, entry)
        object.__setattr__(self, "sort", sort)


@dataclass(frozen=True)
class Reduce(Expr):
    """Entries of an array with named sizes combined along an axis.

    ``axis=None`` combines all entries. With ``running=True`` entry i of the
    result combines the entries up to and including i, as numpy.cumsum. The
    largest or smallest of no entries is undefined.
    """

    op: Literal["sum", "prod", "max", "min"]
    arg: Expr
    axis: int | None = None
    running: bool = False
    sort: Sort = field(init=False)

    @property
    def children(self):
        return (self.arg,)

    @property
    def reduced(self) -> tuple[int, ...]:
        """The axes whose entries are combined."""
        axes = len(shape_of(self.arg.sort))
        return tuple(range(axes)) if self.axis is None else (self.axis,)

    def __post_init__(self):
        self._inherit_space(self.arg)
        a = self.arg.sort
        if self.op not in ("sum", "prod", "max", "min"):
            raise TypeError(f"unknown reduction {self.op}")
        if not isinstance(a, Vector | Matrix) or not named(a):
            raise TypeError(f"expected an array with named sizes, not {a}")
        if self.op in ("max", "min") and a.entry is not REAL:
            raise TypeError("complex numbers have no order")
        shape = shape_of(a)
        if self.axis is not None and (
            type(self.axis) is not int or not 0 <= self.axis < len(shape)
        ):
            raise ValueError(f"axis {self.axis} is out of range")
        if self.running:
            if self.op not in ("sum", "prod") or self.axis is None:
                raise TypeError("expected a running sum or product along an axis")
            sort = array_of(shape, a.entry)
        elif self.axis is None or len(shape) == 1:
            sort = a.entry
        else:
            sort = Vector(shape[1 - self.axis], a.entry)
        object.__setattr__(self, "sort", sort)


def reduce(op: str, arg: Expr, axis: int | None = None, running: bool = False) -> Expr:
    """A reduction with NumPy's axis, which counts from the end if negative."""
    axes = len(shape_of(arg.sort))
    if axis is not None:
        if type(axis) is not int or not -axes <= axis < axes:
            raise ValueError(f"axis {axis} is out of range for {axes} dimensions")
        axis %= axes
    if axes == 1:
        axis = 0 if running else None
    if op == "sum" and axis is None and not running:
        return Unary("sum", arg)
    return Reduce(op, arg, axis, running)


@dataclass(frozen=True)
class Get(Expr):
    """The entry of a vector or row of a matrix with named sizes at a literal
    index, which counts from the end if negative and must be in range."""

    arg: Expr
    index: int
    sort: Sort = field(init=False)

    @property
    def children(self):
        return (self.arg,)

    def __post_init__(self):
        self._inherit_space(self.arg)
        object.__setattr__(self, "sort", _row(self.arg.sort, self.index))


@dataclass(frozen=True)
class Put(Expr):
    """The array with the entry or row at a literal index replaced. A number
    fills a whole row."""

    arg: Expr
    index: int
    value: Expr
    sort: Sort = field(init=False)

    @property
    def children(self):
        return self.arg, self.value

    def __post_init__(self):
        self._inherit_space(self.arg, self.value)
        row = _row(self.arg.sort, self.index)
        if self.arg.sort.entry is REAL and entry_of(self.value.sort) is COMPLEX:
            raise TypeError("an array of real numbers cannot hold a complex one")
        if self.value.sort not in (self.arg.sort.entry, row):
            raise TypeError(f"expected {row} or a number, not {self.value.sort}")
        object.__setattr__(self, "sort", self.arg.sort)


@dataclass(frozen=True)
class Full(Expr):
    """The array with named sizes whose every entry is one number."""

    value: Expr
    sort: Sort

    @property
    def children(self):
        return (self.value,)

    def __post_init__(self):
        self._inherit_space(self.value)
        if not named(self.sort) or self.value.sort is not self.sort.entry:
            raise TypeError(
                "expected a number and the sort of an array with named sizes"
            )


def _row(sort: Sort, index) -> Sort:
    if isinstance(sort, Stack):
        raise TypeError(ONE_MATRIX)
    if not isinstance(sort, Vector | Matrix) or not named(sort):
        raise TypeError(f"expected an array with named sizes, not {sort}")
    if type(index) is not int:
        raise TypeError("expected a literal integer index")
    return array_of(shape_of(sort)[1:], sort.entry)


@dataclass(frozen=True)
class Length(Expr):
    """The size of an axis as a real: n for a vector of length n."""

    arg: Expr
    axis: int = 0
    sort: Sort = field(init=False, default=REAL)

    @property
    def children(self):
        return (self.arg,)

    def __post_init__(self):
        self._inherit_space(self.arg)
        if not isinstance(self.arg.sort, Vector | Matrix | Stack):
            raise TypeError("length expects an array")
        if type(self.axis) is not int or not 0 <= self.axis < len(self.shape):
            raise TypeError("an array has no such axis")

    @property
    def shape(self):
        return shape_of(self.arg.sort)

    @property
    def size(self) -> int | str:
        """The size itself, which may be a name."""
        return self.shape[self.axis]


@dataclass(frozen=True)
class Eye(Expr):
    """The identity matrix with as many rows and columns as a named size."""

    length: Length
    sort: Sort = field(init=False)

    @property
    def children(self):
        return (self.length,)

    def __post_init__(self):
        if not isinstance(self.length, Length) or not isinstance(self.length.size, str):
            raise TypeError("an identity matrix takes the length of a named axis")
        self._inherit_space(self.length)
        object.__setattr__(self, "sort", Matrix(self.length.size, self.length.size))


@dataclass(frozen=True)
class Transpose(Expr):
    """Swap the axes of a matrix or operator. A vector is its own transpose."""

    arg: Expr
    sort: Sort = field(init=False)

    @property
    def children(self):
        return (self.arg,)

    def __post_init__(self):
        self._inherit_space(self.arg)
        a = self.arg.sort
        if isinstance(a, Matrix):
            sort = Matrix(a.cols, a.rows, a.symmetric, a.entry)
        elif isinstance(a, Vector):
            sort = a
        elif isinstance(a, Linear):
            sort = Linear(a.domain, a.codomain)
        elif isinstance(a, Stack):
            raise TypeError(ONE_MATRIX)
        else:
            raise TypeError("transpose expects an array")
        object.__setattr__(self, "sort", sort)


@dataclass(frozen=True)
class Fourier(Expr):
    """A discrete Fourier transform of a vector or of each row, named as in NumPy.

    Entry k of fft is the sum over j of x[j] * exp(-2 pi i j k / n). The inverse,
    ifft, has the other sign and divides by n. For a real x, rfft has the entries of
    fft up to k = n // 2. Its inverse, irfft, needs the length of the result: it is
    the real part of ifft with the entries after n // 2 given by the conjugates of
    those before.
    """

    arg: Expr
    kind: str
    length: str | None = None
    sort: Sort = field(init=False)

    @property
    def children(self):
        return (self.arg,)

    @property
    def size(self) -> str:
        """The number n of entries that the whole transform has."""
        return self.length or shape_of(self.arg.sort)[-1]

    def __post_init__(self):
        self._inherit_space(self.arg)
        a, kind = self.arg.sort, self.kind
        if type(kind) is not str or kind not in ("fft", "ifft", "rfft", "irfft"):
            raise TypeError("expected the name of a Fourier transform")
        if not isinstance(a, Vector | Matrix) or not named(a):
            raise TypeError("a Fourier transform expects an array with named sizes")
        if entry_of(a) is not (REAL if kind == "rfft" else COMPLEX):
            wanted = "real" if kind == "rfft" else "complex"
            raise TypeError(f"{kind} expects {wanted} numbers")
        if (self.length is None) != (kind != "irfft"):
            raise TypeError("irfft, and no other transform, takes a length")
        if kind in ("fft", "ifft"):
            object.__setattr__(self, "sort", a)
            return
        *rows, last = shape_of(a)
        if not self.size.isidentifier():
            raise ValueError(f"{kind} needs a size that is a name, not {self.size}")
        half = f"{self.size} // 2 + 1"
        if kind == "irfft" and last != half:
            raise ValueError(
                f"irfft to the length {self.size} takes {half} entries, not {last}"
            )
        last, entry = (self.size, REAL) if kind == "irfft" else (half, COMPLEX)
        object.__setattr__(self, "sort", array_of((*rows, last), entry))


@dataclass(frozen=True)
class Apply(Expr):
    """A call to a Python function, interpreted by the verifier that resolves it.

    The result sort is that of the value the call produced when the program
    was first lowered.
    """

    function: object
    args: tuple[Expr, ...]
    sort: Sort

    @property
    def children(self):
        return self.args

    def __post_init__(self):
        self._inherit_space(*self.args)
        if not callable(self.function):
            raise TypeError("expected a callable")


@dataclass(frozen=True)
class Tuple(Expr):
    items: tuple[Expr, ...]

    @property
    def children(self):
        return self.items

    @property
    def sort(self):
        return Product(tuple(item.sort for item in self.items))

    def __post_init__(self):
        self._inherit_space(*self.items)
