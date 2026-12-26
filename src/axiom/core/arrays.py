"""Indexing, transposes, calls and tuples of source programs."""

from dataclasses import dataclass, field
from math import prod
from typing import Literal

from .expressions import Expr, Unary
from .types import REAL, Linear, Matrix, Product, Sort, Vector, named, shape_of

_INDEX = "expected an in-bounds, nonnegative literal index"


@dataclass(frozen=True)
class Index(Expr):
    """A literal subscript. A matrix row is a vector; an entry is real."""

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
                sort = Vector(sort.cols)
            elif isinstance(sort, Vector) and not named(sort) and i < sort.length:
                sort = REAL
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
                arg.sort is not REAL
                and not isinstance(arg.sort, Vector | Matrix)
                or any(isinstance(d, str) for d in shape)
            ):
                raise TypeError(f"expected arrays of fixed size, not {arg.sort}")
            sizes.append(prod(shape))
        for operand, entry in self.entries:
            if not 0 <= operand < len(sizes) or not 0 <= entry < sizes[operand]:
                raise ValueError("rearrangement refers to a missing entry")
        if prod(self.shape) != len(self.entries) or len(self.shape) not in (1, 2):
            raise ValueError("expected a vector or matrix with one source per entry")
        sort = Vector(*self.shape) if len(self.shape) == 1 else Matrix(*self.shape)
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
        shape = shape_of(a)
        if self.axis is not None and (
            type(self.axis) is not int or not 0 <= self.axis < len(shape)
        ):
            raise ValueError(f"axis {self.axis} is out of range")
        if self.running:
            if self.op not in ("sum", "prod") or self.axis is None:
                raise TypeError("expected a running sum or product along an axis")
            sort = a if isinstance(a, Vector) else Matrix(*shape)
        elif self.axis is None or len(shape) == 1:
            sort = REAL
        else:
            sort = Vector(shape[1 - self.axis])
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
    """The array with the entry or row at a literal index replaced. A real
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
        if self.value.sort not in (REAL, row):
            raise TypeError(f"expected {row} or a real, not {self.value.sort}")
        object.__setattr__(self, "sort", self.arg.sort)


@dataclass(frozen=True)
class Full(Expr):
    """The array with named sizes whose every entry is one real."""

    value: Expr
    sort: Sort

    @property
    def children(self):
        return (self.value,)

    def __post_init__(self):
        self._inherit_space(self.value)
        if self.value.sort is not REAL or not named(self.sort):
            raise TypeError("expected a real and the sort of an array with named sizes")


def _row(sort: Sort, index) -> Sort:
    if not isinstance(sort, Vector | Matrix) or not named(sort):
        raise TypeError(f"expected an array with named sizes, not {sort}")
    if type(index) is not int:
        raise TypeError("expected a literal integer index")
    return Vector(sort.cols) if isinstance(sort, Matrix) else REAL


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
        if not isinstance(self.arg.sort, Vector | Matrix):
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
            sort = Matrix(a.cols, a.rows, a.symmetric)
        elif isinstance(a, Vector):
            sort = a
        elif isinstance(a, Linear):
            sort = Linear(a.domain, a.codomain)
        else:
            raise TypeError("transpose expects an array")
        object.__setattr__(self, "sort", sort)


@dataclass(frozen=True)
class Hartley(Expr):
    """The orthonormal discrete Hartley transform of a vector or of each row.

    Entry k is the sum over j of x[j] * (cos(t) + sin(t)) / sqrt(n) for
    t = 2 pi j k / n: the real part of the Fourier transform minus the imaginary
    one. The transform is its own inverse.
    """

    arg: Expr
    sort: Sort = field(init=False)

    @property
    def children(self):
        return (self.arg,)

    @property
    def size(self) -> int | str:
        return shape_of(self.arg.sort)[-1]

    def __post_init__(self):
        self._inherit_space(self.arg)
        a = self.arg.sort
        if not isinstance(a, Vector | Matrix) or not named(a):
            raise TypeError(f"hartley expects an array with named sizes, not {a}")
        sort = a if isinstance(a, Vector) else Matrix(a.rows, a.cols)
        object.__setattr__(self, "sort", sort)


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
