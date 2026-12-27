"""Strict lets and quantifiers. A binder scopes its body only."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Literal

from .arrays import (
    Eye,
    Fourier,
    Full,
    Get,
    Index,
    Length,
    Put,
    Reduce,
    Transpose,
    Tuple,
)
from .expressions import (
    Binary,
    Cond,
    Entrywise,
    Expr,
    Power,
    Require,
    Unary,
    Var,
)
from .loops import At, Loop, PutAt, While
from .traversal import sort_of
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
        case Binary() | Entrywise(), (a, b):
            return replace(expr, left=a, right=b)
        case Power(), (a,):
            return replace(expr, base=a)
        case Unary(), (a,):
            return replace(expr, arg=a)
        case Require(), (a, b):
            return Require(a, b)
        case Cond(), (a, b, c):
            return Cond(a, b, c)
        case Let(), (a, b):
            return Let(expr.var, a, b)
        case Quantifier(), (a,):
            return replace(expr, body=a)
        case At(), (a, b):
            return At(a, b)
        case PutAt(), (a, b, c):
            return PutAt(a, b, c)
        case Eye(), (a,):
            return Eye(a)
        case Full(), (a,):
            return replace(expr, value=a)
        case While(), (condition, *init, step, output):
            return replace(
                expr, condition=condition, init=tuple(init), step=step, output=output
            )
        case Loop(), (stop, *init, step, output):
            return replace(expr, stop=stop, init=tuple(init), step=step, output=output)
        case Put(), (a, b):
            return replace(expr, arg=a, value=b)
        case Fourier() | Get() | Index() | Length() | Reduce() | Transpose(), (a,):
            return replace(expr, arg=a)
        case Tuple(), _:
            return Tuple(tuple(children))
        case _ if "args" in getattr(expr, "__dataclass_fields__", ()):
            # Integer literals among the operands stay in place.
            fresh = iter(children)
            args = tuple(next(fresh) if isinstance(a, Expr) else a for a in expr.args)
            return replace(expr, args=args)
        case _:
            raise TypeError("unsupported reconstruction")


def substitute(expr, mapping: Mapping) -> Expr:
    """Replace free occurrences simultaneously, preserving each sort.

    Keys are variables, which match by identity, or closed terms such as
    operator symbols and integers, which match structurally. A matched
    occurrence is replaced whole. Binders shadow their variable, and a
    replacement that a binder would capture is rejected.
    """
    for target, value in mapping.items():
        if sort_of(target) != sort_of(value):
            raise TypeError("substitution changes the mathematical sort")
    return _substitute(expr, dict(mapping))


def _substitute(expr, mapping: dict):
    if not mapping:
        return expr
    only_vars = all(isinstance(k, Var) for k in mapping)
    targets = frozenset(mapping) if only_vars else None
    results: dict[int, object] = {}

    def visit(node):
        if only_vars:
            if not isinstance(node, Expr) or not targets & free_vars(node):
                return node
        elif node in mapping:
            return mapping[node]
        if not isinstance(node, Expr):
            return node
        if id(node) not in results:
            results[id(node)] = (node, rewrite(node))
        return results[id(node)][1]

    def under(body, bound):
        """Replace in the scope of these variables."""
        inner = {k: v for k, v in mapping.items() if k not in bound}
        result = _substitute(body, inner)
        # Only replacements that occur in the body can be captured.
        incoming = frozenset().union(
            *(
                free_vars(v)
                for k, v in inner.items()
                if isinstance(v, Expr)
                and (not isinstance(k, Var) or k in free_vars(body))
            )
        )
        if result is not body and incoming.intersection(bound):
            raise ValueError("replacement would capture a free variable")
        return result

    def rewrite(node):
        if isinstance(node, Var):
            return mapping.get(node, node)
        if isinstance(node, Let | Quantifier):
            body = under(node.body, (node.var,))
            if isinstance(node, Let):
                return Let(node.var, visit(node.value), body)
            return replace(node, body=body)
        if isinstance(node, While):
            return replace(
                node,
                condition=under(node.condition, node.states),
                init=tuple(map(visit, node.init)),
                step=under(node.step, node.states),
                output=under(node.output, node.states),
            )
        if isinstance(node, Loop):
            bound = (node.index, *node.states)
            return replace(
                node,
                stop=visit(node.stop),
                init=tuple(map(visit, node.init)),
                step=under(node.step, bound),
                output=under(node.output, bound),
            )
        if "args" in getattr(node, "__dataclass_fields__", ()):
            args = tuple(map(visit, node.args))
            if all(a is b for a, b in zip(args, node.args, strict=True)):
                return node
            return replace(node, args=args)
        return rebuild(node, tuple(map(visit, node.children)))

    return visit(expr)


def replace_operand(expr, i: int, value):
    """Replace one ordered operand, revalidating the node."""
    if "args" in getattr(expr, "__dataclass_fields__", ()):
        return replace(expr, args=(*expr.args[:i], value, *expr.args[i + 1 :]))
    children = list(expr.children)
    children[i] = value
    return rebuild(expr, tuple(children))
