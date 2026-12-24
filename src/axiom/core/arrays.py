"""Indexing, transposes, calls and tuples of source programs."""

from dataclasses import dataclass, field
from math import prod

from .expressions import Expr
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
