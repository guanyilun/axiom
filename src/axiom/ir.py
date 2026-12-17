"""A small immutable, typed intermediate representation for linear algebra."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass

from .terms import Sort, Term


@dataclass(frozen=True)
class Space:
    name: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("space name must be a non-empty string")


@dataclass(frozen=True)
class DirectSum(Space):
    left: Space
    right: Space


@dataclass(frozen=True)
class Expr(Term):
    @property
    def sort(self):
        return Sort("operator", (self.codomain, self.domain))

    op: str
    args: tuple[Expr, ...]
    domain: Space
    codomain: Space
    name: str | None = None

    def __post_init__(self):
        if self.op not in {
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
        }:
            raise ValueError(f"unknown expression operation: {self.op}")

    def __bool__(self):
        raise TypeError("symbolic expressions cannot be used as booleans")

    def __matmul__(self, other):
        if not isinstance(other, Expr):
            return NotImplemented
        if self.domain != other.codomain:
            raise TypeError(
                f"cannot compose {self} with {other}: {other.codomain} != {self.domain}"
            )
        return Expr("mul", (self, other), other.domain, self.codomain)

    def __add__(self, other):
        return _sum("add", self, other)

    def __sub__(self, other):
        return _sum("sub", self, other)

    @property
    def T(self):
        return Expr("transpose", (self,), self.codomain, self.domain)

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


def LinearOperator(name: str, domain: Space, codomain: Space) -> Expr:
    if not isinstance(name, str) or not name:
        raise ValueError("operator name must be a non-empty string")
    return Expr("var", (), domain, codomain, name)


def identity(space):
    return Expr("id", (), space, space)


def zero(domain, codomain):
    return Expr("zero", (), domain, codomain)


_partial_operations = ContextVar("partial_operations", default=None)


def _require_inverse(expr):
    pending = _partial_operations.get()
    if pending is not None:
        from .contracts import invertible

        pending.append(invertible(expr))


def inv(expr):
    if not isinstance(expr, Expr):
        raise TypeError("inv expects an Expr")
    if expr.domain != expr.codomain:
        raise TypeError("only endomorphisms can be inverted")
    _require_inverse(expr)
    return Expr("inv", (expr,), expr.codomain, expr.domain)


def solve(A, B):
    if not isinstance(A, Expr) or not isinstance(B, Expr):
        raise TypeError("solve expects operators")
    if A.domain != A.codomain or A.codomain != B.codomain:
        raise TypeError("solve requires a square operator matching the right hand side")
    _require_inverse(A)
    return Expr("solve", (A, B), B.domain, A.codomain)


def _sum(op, left, right):
    if not isinstance(right, Expr):
        return NotImplemented
    if (left.domain, left.codomain) != (right.domain, right.codomain):
        raise TypeError("addition/subtraction requires matching domain and codomain")
    return Expr(op, (left, right), left.domain, left.codomain)


def trace(fn: Callable, *inputs: Expr) -> Expr | Scalar:
    if not callable(fn):
        raise TypeError("trace expects a callable")
    result = fn(*inputs)
    if not isinstance(result, (Expr, Scalar)):
        raise TypeError("traced function must return an Expr or Scalar")
    return result


def columns(a: Expr, b: Expr) -> Expr:
    """Horizontal concatenation on the ordered direct sum of the input spaces."""
    if a.codomain != b.codomain:
        raise TypeError("column blocks require a common output space")
    return Expr(
        "columns",
        (a, b),
        DirectSum(f"({a.domain.name} ⊕ {b.domain.name})", a.domain, b.domain),
        a.codomain,
    )


@dataclass(frozen=True)
class _Singleton(Space):
    """A fixed one-dimensional space, distinct from any named symbolic space."""


ONE = _Singleton("1")


def vector(name: str, space: Space) -> Expr:
    """A column vector in a symbolic finite-dimensional real space."""
    return LinearOperator(name, ONE, space)


@dataclass(frozen=True)
class Scalar(Term):
    """The unique real entry of a 1 × 1 expression."""

    args: tuple[Expr]
    op = "scalar"
    sort = Sort("real")

    def __post_init__(self):
        (value,) = self.args
        if not isinstance(value, Expr) or value.domain != ONE or value.codomain != ONE:
            raise TypeError("scalar expects a 1 × 1 expression")

    def __bool__(self):
        raise TypeError("symbolic scalars cannot be used as booleans")

    def __le__(self, other):
        from .contracts import Predicate

        if not isinstance(other, Scalar):
            return NotImplemented
        return Predicate("≤", (self, other))

    def __lt__(self, other):
        from .contracts import Predicate

        if not isinstance(other, Scalar):
            return NotImplemented
        return Predicate("<", (self, other))


def scalar(value: Expr) -> Scalar:
    return Scalar((value,))


def diagonal(weights: Expr) -> Expr:
    """A square diagonal operator represented by its column of entries."""
    if not isinstance(weights, Expr) or weights.domain != ONE:
        raise TypeError("diagonal expects a column vector")
    return Expr("diagonal", (weights,), weights.codomain, weights.codomain)
