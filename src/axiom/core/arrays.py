"""Indexing, transposes, calls and tuples of source programs."""

from dataclasses import dataclass, field

from .expressions import Expr
from .types import REAL, Linear, Matrix, Product, Sort, Vector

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
            if isinstance(sort, Matrix) and i < sort.rows:
                sort = Vector(sort.cols)
            elif isinstance(sort, Vector) and sort.length != "n" and i < sort.length:
                sort = REAL
            else:
                raise ValueError(_INDEX)
        object.__setattr__(self, "sort", sort)


@dataclass(frozen=True)
class Length(Expr):
    """The number of entries of a vector, as a real: n for a vector of length n."""

    arg: Expr
    sort: Sort = field(init=False, default=REAL)

    @property
    def children(self):
        return (self.arg,)

    def __post_init__(self):
        self._inherit_space(self.arg)
        if not isinstance(self.arg.sort, Vector):
            raise TypeError("length expects a vector")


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
