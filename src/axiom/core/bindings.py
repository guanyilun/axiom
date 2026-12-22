"""Strict lets and quantifiers. A binder scopes its body only."""

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Literal

from .expressions import Binary, Expr, Leaf, Power, Require, Unary, Var
from .types import BOOL


@dataclass(frozen=True)
class Let(Expr):
    var: Var
    value: Expr
    body: Expr

    def __post_init__(self):
        if (
            not isinstance(self.var, Var)
            or not isinstance(self.value, Expr)
            or not isinstance(self.body, Expr)
        ):
            raise TypeError("invalid let operands")
        self._inherit_space(self.var, *self.children)
        if self.var.sort != self.value.sort or self.var in free_vars(self.value):
            raise TypeError("let requires a nonrecursive value of the binder sort")

    @property
    def children(self):
        return self.value, self.body

    @cached_property
    def free_variables(self) -> frozenset[Var]:
        return free_vars(self.value) | (free_vars(self.body) - {self.var})

    @property
    def sort(self):
        return self.body.sort


@dataclass(frozen=True)
class Quantifier(Expr):
    kind: Literal["forall", "exists"]
    var: Var
    body: Expr
    sort = BOOL

    def __post_init__(self):
        if self.kind not in ("forall", "exists") or not isinstance(self.var, Var):
            raise TypeError("invalid quantifier")
        if not isinstance(self.body, Expr) or self.body.sort is not BOOL:
            raise TypeError("expected a predicate body")
        self._inherit_space(self.var, self.body)

    @property
    def children(self):
        return (self.body,)

    @cached_property
    def free_variables(self) -> frozenset[Var]:
        return free_vars(self.body) - {self.var}


def free_vars(expr: Expr) -> frozenset[Var]:
    """Find variables in values and conditions, respecting lexical scope."""
    return expr.free_variables


def rebuild(expr: Expr, children: tuple[Expr, ...]) -> Expr:
    """Revalidate transformed operands through the original node constructor."""
    if len(expr.children) == len(children) and all(
        a is b for a, b in zip(expr.children, children, strict=True)
    ):
        return expr
    match expr, children:
        case Binary(), (a, b):
            return replace(expr, left=a, right=b)
        case Power(), (a,):
            return replace(expr, base=a)
        case Unary(), (a,):
            return replace(expr, arg=a)
        case Require(), (a, b):
            return Require(a, b)
        case Let(), (a, b):
            return Let(expr.var, a, b)
        case Quantifier(), (a,):
            return replace(expr, body=a)
        case _:
            raise TypeError("unsupported reconstruction")


def substitute(expr: Expr, target: Var, value: Expr) -> Expr:
    """Replace free occurrences only. Reject a replacement that would be captured."""
    if (
        not isinstance(target, Var)
        or not isinstance(value, Expr)
        or target.sort != value.sort
    ):
        raise TypeError("substitution must preserve the variable sort")
    incoming = free_vars(value)

    results: dict[int, Expr] = {}

    def visit(node: Expr) -> Expr:
        if target not in free_vars(node):
            return node
        if id(node) not in results:
            results[id(node)] = rewrite(node)
        return results[id(node)]

    def rewrite(node: Expr) -> Expr:
        if isinstance(node, Leaf):
            return value if node is target else node
        if isinstance(node, Let | Quantifier):
            body = node.body
            if node.var is not target and target in free_vars(body):
                if node.var in incoming:
                    raise ValueError("replacement would capture a free variable")
                body = visit(body)
            if isinstance(node, Let):
                return Let(node.var, visit(node.value), body)
            return replace(node, body=body)
        return rebuild(node, tuple(map(visit, node.children)))

    return visit(expr)
