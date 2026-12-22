"""Indexing, transposes, calls, tuples and moment statements of source programs."""

from dataclasses import dataclass, field

from .expressions import Expr
from .types import BOOL, REAL, Linear, Matrix, Product, Sort, Vector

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


RELATIONS = ("eq", "ne", "lt", "le", "gt", "ge")


@dataclass(frozen=True)
class Moment(Expr):
    """``expect(term) relation rhs`` on the shared outcome of a theorem.

    A premise is an assumption about an input's mean. The arguments of a
    direct call to the reference specification follow ``term`` and ``rhs``.
    """

    relation: str
    premise: bool
    term: Expr
    rhs: Expr
    actuals: tuple[Expr, ...] = ()
    sort = BOOL

    @property
    def children(self):
        return (self.term, self.rhs, *self.actuals)

    def __post_init__(self):
        if self.relation not in RELATIONS:
            raise ValueError("unsupported comparison")
        self._inherit_space(*self.children)


@dataclass(frozen=True)
class Assume(Expr):
    """A hypothesis of a theorem, evaluated in statement order."""

    condition: Expr
    sort = BOOL

    @property
    def children(self):
        return (self.condition,)

    def __post_init__(self):
        self._inherit_space(self.condition)
        if self.condition.sort is not BOOL:
            raise TypeError("expected a predicate")
