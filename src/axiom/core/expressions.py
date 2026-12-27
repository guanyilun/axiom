"""Immutable nodes. Constructors infer result sorts from validated inputs."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from typing import Literal

from .elementwise import function
from .types import (
    BOOL,
    COMPLEX,
    INT,
    ONE_MATRIX,
    REAL,
    Below,
    Mask,
    Matrix,
    ProbabilitySpace,
    Random,
    Scalar,
    Sort,
    Stack,
    Vector,
    arithmetic,
    array_of,
    entry_of,
    matmul,
    shape_of,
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
    """A literal. A complex one keeps its exact real and imaginary parts."""

    value: Fraction | float | complex | bool | tuple[Fraction, Fraction]
    sort: Scalar = REAL

    def __post_init__(self):
        if type(self.value) is complex and self.sort in (REAL, COMPLEX):
            object.__setattr__(self, "value", (self.value.real, self.value.imag))
            object.__setattr__(self, "sort", COMPLEX)
        if self.sort is COMPLEX:
            if (
                not isinstance(self.value, tuple)
                or len(self.value) != 2
                or any(type(part) not in (int, float, Fraction) for part in self.value)
            ):
                raise TypeError("literal and sort disagree")
            object.__setattr__(self, "value", tuple(map(Fraction, self.value)))
        elif self.sort is REAL and type(self.value) in (int, float, Fraction):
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
            and isinstance(a, Random)
            and a.value is REAL
            or all(entry_of(s) is not None for s in (a, b))
        ):
            # Arrays divide entrywise. Denominators are never random.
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
            if sort is COMPLEX:
                raise TypeError("complex numbers have no order")
            return sort in (REAL, INT)
        return self.op in ("and", "or", "implies") and sort is BOOL


@dataclass(frozen=True)
class Entrywise(Expr):
    """A comparison, or a connective of conditions, at each entry of arrays.

    The result is a Mask. Scalar operands apply to every entry. ``Binary``
    compares whole values instead: its "eq" of two vectors is one predicate.
    """

    op: Literal["eq", "ne", "lt", "le", "and", "or"]
    left: Expr
    right: Expr
    sort: Sort = field(init=False)

    @property
    def children(self):
        return self.left, self.right

    def __post_init__(self):
        self._inherit_space(*self.children)
        sorts = (self.left.sort, self.right.sort)
        if self.op in ("eq", "ne", "lt", "le"):
            scalar, array = entry_of(sorts[0]), Vector | Matrix
            if scalar is COMPLEX and self.op in ("lt", "le"):
                raise TypeError("complex numbers have no order")
            if scalar is not entry_of(sorts[1]):
                raise TypeError(f"invalid entrywise {self.op} operands: {sorts}")
        elif self.op in ("and", "or"):
            scalar, array = BOOL, Mask
        else:
            raise TypeError(f"unknown entrywise operation {self.op}")
        shapes = {shape_of(s) for s in sorts if isinstance(s, array)}
        if len(shapes) != 1 or any(
            s is not scalar and not isinstance(s, array) for s in sorts
        ):
            raise TypeError(f"invalid entrywise {self.op} operands: {sorts}")
        object.__setattr__(self, "sort", Mask(*shapes.pop()))


def complex_of(expr: Expr) -> Expr:
    """The expression as a complex number, or as an array of them."""
    if entry_of(expr.sort) is not REAL:
        return expr
    if isinstance(expr, Constant):
        return Constant((expr.value, 0), COMPLEX)
    return Unary("complex", expr)


def alike(*exprs: Expr) -> tuple[Expr, ...]:
    """The operands of one operation: every number is complex if one of them is,
    as in NumPy."""
    if any(entry_of(e.sort) is COMPLEX for e in exprs):
        return tuple(map(complex_of, exprs))
    return exprs


def part_of(op: str, arg: Expr) -> Expr:
    """The conjugate, real_part or imag_part of a real or complex value."""
    if entry_of(arg.sort) is not REAL:
        return Unary(op, arg)
    # What evaluates a real value must still be defined.
    return Binary("mul", Constant(0), arg) if op == "imag_part" else arg


def condition(op: str, left: Expr, right: Expr) -> Expr:
    """Compare or connect as NumPy does: per entry when an operand is an array."""
    left, right = alike(left, right)
    if op in ("gt", "ge"):
        op, left, right = {"gt": "lt", "ge": "le"}[op], right, left
    if any(isinstance(e.sort, Stack) for e in (left, right)):
        raise TypeError(ONE_MATRIX)
    if any(isinstance(e.sort, Vector | Matrix | Mask) for e in (left, right)):
        return Entrywise(op, left, right)
    return Binary(op, left, right)


@dataclass(frozen=True)
class Cond(Expr):
    """The value of one branch. Only the selected branch is evaluated.

    ``Pointwise("where", ...)`` evaluates both values instead, so both must be
    defined there.
    """

    condition: Expr
    then: Expr
    orelse: Expr

    def __post_init__(self):
        self._inherit_space(*self.children)
        if self.condition.sort is not BOOL:
            raise TypeError("a branch is selected by one truth value")
        if self.then.sort != self.orelse.sort:
            raise TypeError(
                f"branches have different sorts: {self.then.sort}, {self.orelse.sort}"
            )

    @property
    def sort(self):
        return self.then.sort

    @property
    def children(self):
        return self.condition, self.then, self.orelse


@dataclass(frozen=True)
class Unary(Expr):
    op: Literal[
        "sum",
        "expect",
        "integrable",
        "neg",
        "not",
        "all",
        "any",
        "real",
        "complex",
        "conj",
        "real_part",
        "imag_part",
    ]
    arg: Expr
    sort: Sort = field(init=False)

    @property
    def children(self):
        return (self.arg,)

    def __post_init__(self):
        self._inherit_space(self.arg)
        a = self.arg.sort
        if isinstance(a, Stack):
            raise TypeError(ONE_MATRIX)
        if self.op == "sum" and isinstance(a, Vector | Matrix):
            result = a.entry
        elif self.op == "sum" and isinstance(a, Random) and isinstance(a.value, Vector):
            result = Random(REAL, a.space)
        elif self.op == "expect" and isinstance(a, Random):
            result = a.value
        elif self.op == "integrable" and isinstance(a, Random):
            result = BOOL
        elif self.op in ("neg", "not") and (
            (a is BOOL or isinstance(a, Mask)) == (self.op == "not")
        ):
            result = a
        elif self.op in ("all", "any") and isinstance(a, Mask):
            # Over no entries, all holds and any does not.
            result = BOOL
        elif self.op == "real" and isinstance(a, Below):
            # A loop index in arithmetic.
            result = REAL
        elif self.op == "complex" and entry_of(a) is REAL:
            result = array_of(shape_of(a), COMPLEX)
        elif self.op == "conj" and entry_of(a) is COMPLEX:
            result = a
        elif self.op in ("real_part", "imag_part") and entry_of(a) is COMPLEX:
            result = array_of(shape_of(a))
        else:
            raise TypeError(f"invalid {self.op} operand: {a}")
        object.__setattr__(self, "sort", result)


@dataclass(frozen=True)
class Pointwise(Expr):
    """A registered function, such as sqrt or where, applied entrywise.

    Each argument has its parameter's scalar sort, or is an array of that
    sort: a real vector or fixed-size matrix, or a mask for a condition. Array
    arguments share one shape, which is the result's; scalar arguments apply
    to every entry. A function that also accepts complex numbers, such as
    where, takes them in place of all of its real parameters.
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
        number = REAL
        if fn.complex and any(entry_of(a.sort) is COMPLEX for a in self.args):
            number = COMPLEX
        for arg, param in zip(self.args, fn.params, strict=True):
            if param is REAL and arg.sort is number or param is arg.sort is BOOL:
                continue
            if param is REAL and entry_of(arg.sort) is number:
                shapes.add(array_of(shape_of(arg.sort)))
                continue
            if param is BOOL and isinstance(arg.sort, Mask):
                shapes.add(array_of(shape_of(arg.sort)))
                continue
            if param is REAL and entry_of(arg.sort) is COMPLEX:
                raise TypeError(f"{self.name} takes real numbers, not complex ones")
            raise TypeError(f"invalid {self.name} operand: {arg.sort}")
        if len(shapes) > 1:
            raise TypeError(f"{self.name} operands have different shapes")
        shape = shape_of(shapes.pop()) if shapes else ()
        object.__setattr__(self, "sort", array_of(shape, number))


@dataclass(frozen=True)
class Power(Expr):
    """Evaluate the base once even when the exponent is zero."""

    base: Expr
    exponent: int

    def __post_init__(self):
        self._inherit_space(self.base)
        if (
            entry_of(self.base.sort) is None
            or type(self.exponent) is not int
            or self.exponent < 0
        ):
            raise TypeError("expected a number or array base and a natural exponent")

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
