"""Linear operators on symbolic spaces, and the real entry of a 1 × 1 operator.

Operator symbols are free constants: two symbols with the same name, domain
and codomain denote the same operator. Bound program inputs use ``Var``,
whose identity is the instance.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction

from .expressions import Expr
from .predicates import Predicate
from .types import ONE, REAL, DirectSum, Linear, Space

_OPS = frozenset(
    {
        "var",
        "id",
        "zero",
        "inv",
        "mul",
        "add",
        "sub",
        "transpose",
        "columns",
        "solve",
        "diagonal",
        "scale_rows",
        "scale_cols",
        "number",
        "scale",
    }
)


@dataclass(frozen=True)
class Operator(Expr):
    op: str
    args: tuple[Operator, ...]
    domain: Space
    codomain: Space
    name: str | None = None

    def __post_init__(self):
        if self.op not in _OPS:
            raise ValueError(f"unknown expression operation: {self.op}")
        if self.op == "number" and (
            self.args
            or (self.domain, self.codomain) != (ONE, ONE)
            or type(self.name) is not str
            or self.name != str(Fraction(self.name))
        ):
            raise ValueError("expected an exact number in lowest terms")

    @property
    def sort(self) -> Linear:
        return Linear(self.codomain, self.domain)

    @property
    def children(self) -> tuple[Operator, ...]:
        return self.args

    def __matmul__(self, other):
        if not isinstance(other, Operator):
            return NotImplemented
        if self.domain != other.codomain:
            raise TypeError(
                f"cannot compose {self} with {other}: {other.codomain} != {self.domain}"
            )
        return Operator("mul", (self, other), other.domain, self.codomain)

    def __add__(self, other):
        return _sum("add", self, other)

    def __sub__(self, other):
        return _sum("sub", self, other)

    def __mul__(self, other):
        """This operator times a scalar."""
        if isinstance(other, Entry):
            weight = other.args[0]
        elif type(other) is int or isinstance(other, Fraction):
            weight = _number(other)
        elif isinstance(other, float):
            raise TypeError("use an integer or a Fraction as an exact scalar")
        else:
            return NotImplemented
        return Operator("scale", (weight, self), self.domain, self.codomain)

    __rmul__ = __mul__

    @property
    def T(self):
        return Operator("transpose", (self,), self.codomain, self.domain)

    def obligations(self):
        found = []

        def visit(e):
            for a in e.args:
                visit(a)
            if e.op in ("inv", "solve") and e.args[0] not in found:
                found.append(e.args[0])

        visit(self)
        return tuple(found)

    def __str__(self):
        if self.op == "var":
            return self.name or "?"
        if self.op == "number":
            return self.name
        if self.op == "scale":
            return f"({self.args[0]} * {self.args[1]})"
        if self.op == "id":
            return f"I[{self.domain.name}]"
        if self.op == "zero":
            return f"0[{self.codomain.name}<-{self.domain.name}]"
        if self.op == "inv":
            return f"({self.args[0]})⁻¹"
        if self.op in ("solve", "scale_rows", "scale_cols", "diagonal"):
            return f"{self.op}({', '.join(map(str, self.args))})"
        if self.op == "transpose":
            return f"({self.args[0]})ᵀ"
        symbols = {"columns": " | ", "mul": " @ ", "add": " + ", "sub": " - "}
        return "(" + symbols[self.op].join(map(str, self.args)) + ")"


def _number(value) -> Operator:
    return Operator("number", (), ONE, ONE, str(Fraction(value)))


def LinearOperator(name: str, domain: Space, codomain: Space) -> Operator:
    if not isinstance(name, str) or not name:
        raise ValueError("operator name must be a non-empty string")
    return Operator("var", (), domain, codomain, name)


def identity(space):
    return Operator("id", (), space, space)


def zero(domain, codomain):
    return Operator("zero", (), domain, codomain)


_partial_operations = ContextVar("partial_operations", default=None)


def _require_inverse(expr):
    pending = _partial_operations.get()
    if pending is not None:
        # Callers have checked that the operator is square.
        pending.append(Predicate("unit", (expr,)))


def inv(expr):
    if not isinstance(expr, Operator):
        raise TypeError("inv expects an Expr")
    if expr.domain != expr.codomain:
        raise TypeError("only endomorphisms can be inverted")
    _require_inverse(expr)
    return Operator("inv", (expr,), expr.codomain, expr.domain)


def solve(A, B):
    if not isinstance(A, Operator) or not isinstance(B, Operator):
        raise TypeError("solve expects operators")
    if A.domain != A.codomain or A.codomain != B.codomain:
        raise TypeError("solve requires a square operator matching the right hand side")
    _require_inverse(A)
    return Operator("solve", (A, B), B.domain, A.codomain)


def _sum(op, left, right):
    if not isinstance(right, Operator):
        return NotImplemented
    if (left.domain, left.codomain) != (right.domain, right.codomain):
        raise TypeError("addition/subtraction requires matching domain and codomain")
    return Operator(op, (left, right), left.domain, left.codomain)


def trace(fn: Callable, *inputs: Operator) -> Operator | Entry:
    if not callable(fn):
        raise TypeError("trace expects a callable")
    result = fn(*inputs)
    if not isinstance(result, (Operator, Entry)):
        raise TypeError("traced function must return an Expr or Scalar")
    return result


def columns(a: Operator, b: Operator) -> Operator:
    """Horizontal concatenation on the ordered direct sum of the input spaces."""
    if a.codomain != b.codomain:
        raise TypeError("column blocks require a common output space")
    return Operator(
        "columns",
        (a, b),
        DirectSum(f"({a.domain.name} ⊕ {b.domain.name})", a.domain, b.domain),
        a.codomain,
    )


def vector(name: str, space: Space) -> Operator:
    """A column vector in a symbolic finite-dimensional real space."""
    return LinearOperator(name, ONE, space)


@dataclass(frozen=True)
class Entry(Expr):
    """The unique real entry of a 1 × 1 operator."""

    args: tuple[Operator]
    op = "scalar"
    sort = REAL

    def __post_init__(self):
        (value,) = self.args
        # An operator expression or a bound operator input of sort 1 × 1.
        if not isinstance(value, Expr) or value.sort != Linear(ONE, ONE):
            raise TypeError("scalar expects a 1 × 1 expression")

    @property
    def children(self) -> tuple[Operator]:
        return self.args

    def __bool__(self):
        raise TypeError("symbolic scalars cannot be used as booleans")

    def __le__(self, other):
        return _ordered("≤", self, other)

    def __lt__(self, other):
        return _ordered("<", self, other)

    def __ge__(self, other):
        return _ordered("≤", other, self)

    def __gt__(self, other):
        return _ordered("<", other, self)


def _ordered(op, *sides):
    sides = tuple(
        Entry((_number(x),)) if type(x) is int or isinstance(x, Fraction) else x
        for x in sides
    )
    if not all(isinstance(x, Entry) for x in sides):
        return NotImplemented
    return Predicate(op, sides)


def scalar(value: Operator) -> Entry:
    return Entry((value,))


def diagonal(weights: Operator) -> Operator:
    """A square diagonal operator represented by its column of entries."""
    if not isinstance(weights, Operator) or weights.domain != ONE:
        raise TypeError("diagonal expects a column vector")
    return Operator("diagonal", (weights,), weights.codomain, weights.codomain)
