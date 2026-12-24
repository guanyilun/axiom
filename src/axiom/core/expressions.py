"""Immutable nodes. Constructors infer result sorts from validated inputs."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from typing import Literal

from .elementwise import function
from .types import (
    BOOL,
    INT,
    REAL,
    Matrix,
    ProbabilitySpace,
    Random,
    Scalar,
    Sort,
    Vector,
    arithmetic,
    matmul,
)


class Expr(ABC):
    """A symbolic expression. Equality is structural, never a mathematical claim."""

    sort: Sort
    space: ProbabilitySpace | None = None

    def _inherit_space(self, *operands: "Expr") -> None:
        """Keep the sampling context even when a result is a scalar or predicate."""
        space = None
        for child in operands:
            if not isinstance(child, Expr):
                raise TypeError("expected expression operands")
            if child.space is not None:
                if space is not None and child.space is not space:
                    raise TypeError("expressions need a shared probability space")
                space = child.space
        object.__setattr__(self, "space", space)

    @property
    @abstractmethod
    def children(self) -> tuple["Expr", ...]: ...

    @cached_property
    def free_variables(self) -> frozenset["Var"]:
        """Immutable subtrees share their variable analysis across traversals."""
        return frozenset().union(*(child.free_variables for child in self.children))

    def __bool__(self):
        raise TypeError("symbolic expressions have no Python truth value")


class Leaf(Expr):
    @property
    def children(self) -> tuple[Expr, ...]:
        return ()


@dataclass(frozen=True, eq=False)
class Var(Leaf):
    """The instance is its binding identity. Names are only display hints."""

    name: str
    sort: Sort

    @property
    def free_variables(self) -> frozenset["Var"]:
        return frozenset([self])

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not self.name
            or not isinstance(self.sort, Sort)
        ):
            raise TypeError("expected a named, sorted variable")
        if isinstance(self.sort, Random):
            object.__setattr__(self, "space", self.sort.space)


@dataclass(frozen=True)
class Constant(Leaf):
    value: Fraction | float | bool
    sort: Scalar = REAL

    def __post_init__(self):
        if self.sort is REAL and type(self.value) in (int, float, Fraction):
            object.__setattr__(self, "value", Fraction(self.value))
        elif (
            self.sort is INT
            and type(self.value) is int
            or self.sort is BOOL
            and type(self.value) is bool
        ):
            return
        else:
            raise TypeError("literal and sort disagree")


@dataclass(frozen=True)
class Binary(Expr):
    op: Literal[
        "add",
        "sub",
        "mul",
        "div",
        "matmul",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "and",
        "or",
        "implies",
    ]
    left: Expr
    right: Expr
    sort: Sort = field(init=False)

    @property
    def children(self):
        return self.left, self.right

    def __post_init__(self):
        self._inherit_space(*self.children)
        a, b = self.left.sort, self.right.sort
        if self.op in ("add", "sub", "mul"):
            result = arithmetic(a, b)
        elif self.op == "div" and (
            b is REAL
            and (a is REAL or isinstance(a, Random) and a.value is REAL)
            or _fixed(a)
            and (b is REAL or _fixed(b))
            or a is REAL
            and _fixed(b)
            or a == Vector("n")
            and b is REAL
        ):
            # Fixed-size arrays divide entrywise, and a vector of any length
            # divides by a scalar. Denominators are never random.
            result = arithmetic(a, b)
        elif self.op == "matmul":
            result = matmul(a, b)
        elif a == b and self._predicate_accepts(a):
            result = BOOL
        else:
            raise TypeError(f"invalid {self.op} operands: {a}, {b}")
        object.__setattr__(self, "sort", result)

    def _predicate_accepts(self, sort: Sort) -> bool:
        if self.op in ("eq", "ne"):
            return True
        if self.op in ("lt", "le", "gt", "ge"):
            return sort in (REAL, INT)
        return self.op in ("and", "or", "implies") and sort is BOOL


def _total(fn) -> bool:
    """Whether a registered function is defined at every argument."""
    return fn.domain(*(Var(f"t{k}", p) for k, p in enumerate(fn.params))) is None


def _fixed(sort: Sort) -> bool:
    return isinstance(sort, Matrix) or isinstance(sort, Vector) and sort.length != "n"


@dataclass(frozen=True)
class Unary(Expr):
    op: Literal["sum", "expect", "integrable", "neg", "not"]
    arg: Expr
    sort: Sort = field(init=False)

    @property
    def children(self):
        return (self.arg,)

    def __post_init__(self):
        self._inherit_space(self.arg)
        a = self.arg.sort
        if self.op == "sum" and isinstance(a, Vector | Matrix):
            result = REAL
        elif self.op == "sum" and isinstance(a, Random) and isinstance(a.value, Vector):
            result = Random(REAL, a.space)
        elif self.op == "expect" and isinstance(a, Random):
            result = a.value
        elif self.op == "integrable" and isinstance(a, Random):
            result = BOOL
        elif self.op == "neg" and a is not BOOL:
            result = a
        elif self.op == "not" and a is BOOL:
            result = BOOL
        else:
            raise TypeError(f"invalid {self.op} operand: {a}")
        object.__setattr__(self, "sort", result)


@dataclass(frozen=True)
class Pointwise(Expr):
    """A registered function, such as sqrt or where, applied entrywise.

    Each argument has its parameter's scalar sort, or for a real parameter a
    fixed-size array. Array arguments share one shape, which is the result's;
    scalar arguments apply to every entry.
    """

    name: str
    args: tuple[Expr, ...]
    sort: Sort = field(init=False)

    @property
    def children(self):
        return self.args

    def __post_init__(self):
        self._inherit_space(*self.args)
        fn = function(self.name)
        if fn is None:
            raise TypeError(f"unknown function {self.name}")
        if not isinstance(self.args, tuple) or len(self.args) != len(fn.params):
            raise TypeError(f"{self.name} expects {len(fn.params)} arguments")
        shapes = set()
        for arg, param in zip(self.args, fn.params, strict=True):
            if arg.sort is param:
                continue
            if param is REAL and _fixed(arg.sort):
                shapes.add(arg.sort)
                continue
            if param is REAL and arg.sort == Vector("n"):
                # A condition at each of n entries is not expressible yet, so
                # only total functions apply to vectors of symbolic length.
                if _total(fn):
                    shapes.add(arg.sort)
                    continue
                raise TypeError(
                    f"{self.name} of a vector of length n needs a total function"
                )
            raise TypeError(f"invalid {self.name} operand: {arg.sort}")
        if len(shapes) > 1:
            raise TypeError(f"{self.name} operands have different shapes")
        object.__setattr__(self, "sort", shapes.pop() if shapes else REAL)


@dataclass(frozen=True)
class Power(Expr):
    """Evaluate the base once even when the exponent is zero."""

    base: Expr
    exponent: int

    def __post_init__(self):
        self._inherit_space(self.base)
        if (
            not (self.base.sort is REAL or isinstance(self.base.sort, Vector | Matrix))
            or type(self.exponent) is not int
            or self.exponent < 0
        ):
            raise TypeError("expected a real or array base and a natural exponent")

    @property
    def sort(self):
        """Powers of arrays are entrywise."""
        return self.base.sort

    @property
    def children(self):
        return (self.base,)


@dataclass(frozen=True)
class Require(Expr):
    """Evaluation requires the condition even if the return value is constant."""

    condition: Expr
    value: Expr

    def __post_init__(self):
        self._inherit_space(*self.children)
        if self.condition.sort is not BOOL:
            raise TypeError("expected a predicate")

    @property
    def sort(self):
        return self.value.sort

    @property
    def children(self):
        return self.condition, self.value
