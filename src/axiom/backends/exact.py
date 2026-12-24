"""Strict exact evaluation of real scalar and vector expressions and predicates."""

import operator
from collections.abc import Mapping
from fractions import Fraction

from .. import ops
from ..core import (
    BOOL,
    INT,
    REAL,
    At,
    Binary,
    Cond,
    Constant,
    Entrywise,
    Expr,
    Length,
    Let,
    Loop,
    Mask,
    Pointwise,
    Power,
    Product,
    Require,
    Tuple,
    Unary,
    Var,
    Vector,
)
from ..helpers import Call

_BINARY = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "and": operator.and_,
    "or": operator.or_,
    "implies": lambda a, b: not a or b,
}


class DomainError(ValueError):
    """A required mathematical operation was undefined at the supplied point."""


Rational = Fraction | int


def _rational(value):
    if type(value) not in (int, Fraction):
        raise TypeError("expected exact rational input")
    return Fraction(value)


def evaluate(
    expr: Expr, values: Mapping[Var, Rational | tuple[Rational, ...]]
) -> Fraction | tuple[Fraction, ...] | bool:
    """Use exact inputs and enforce a shared length for all vector bindings."""
    vector = Vector("n")
    env = {}
    n = None
    for var, value in values.items():
        if not isinstance(var, Var):
            raise TypeError("expected input variables")
        if var.sort is REAL:
            env[var] = _rational(value)
        elif var.sort == vector and isinstance(value, tuple):
            if n is not None and n != len(value):
                raise ValueError("vector lengths differ")
            n = len(value)
            env[var] = tuple(map(_rational, value))
        else:
            raise TypeError("expected scalar or tuple of exact rationals")

    def visit(node, scope):
        if node.sort not in (REAL, INT, BOOL, vector, Mask("n")) and not isinstance(
            node.sort, Product
        ):
            raise TypeError("unsupported exact sort")
        match node:
            case Constant():
                return node.value
            case Var():
                if node not in scope:
                    raise ValueError(f"missing value for {node.name}")
                return scope[node]
            case Call():
                return visit(node.expanded(), scope)
            case Let():
                value = visit(node.value, scope)
                return visit(node.body, {**scope, node.var: value})
            case Cond():
                chosen = visit(node.condition, scope)
                return visit(node.then if chosen else node.orelse, scope)
            case Require():
                if not visit(node.condition, scope):
                    raise DomainError("unsatisfied requirement")
                return visit(node.value, scope)
            case Power():
                base = visit(node.base, scope)
                if isinstance(base, tuple):
                    return tuple(b**node.exponent for b in base)
                return base**node.exponent
            case Length():
                return Fraction(len(visit(node.arg, scope)))
            case At():
                return visit(node.arg, scope)[visit(node.index, scope)]
            case Tuple():
                return tuple(visit(item, scope) for item in node.items)
            case Loop():
                return loop(node, scope)
            case Unary(op="real"):
                return Fraction(visit(node.arg, scope))
            case Unary(op="sum"):
                return sum(visit(node.arg, scope), Fraction(0))
            case Unary(op="neg") if node.sort == vector:
                return tuple(-x for x in visit(node.arg, scope))
            case Unary(op="neg"):
                return -visit(node.arg, scope)
            case Unary(op="all" | "any"):
                test = all if node.op == "all" else any
                return test(visit(node.arg, scope))
            case Unary(op="not") if node.sort == Mask("n"):
                return tuple(not x for x in visit(node.arg, scope))
            case Unary(op="not"):
                return not visit(node.arg, scope)
            case Pointwise():
                args = [visit(a, scope) for a in node.args]
                try:
                    return ops.get(node.name).evaluate(*args)
                except ops.OutsideDomain as exc:
                    raise DomainError(str(exc)) from exc
            case Binary() | Entrywise():
                a, b = visit(node.left, scope), visit(node.right, scope)
                if node.op == "div" and (0 in b if isinstance(b, tuple) else b == 0):
                    raise DomainError("division by zero")
                op = _BINARY[node.op]
                if node.sort in (vector, Mask("n")):
                    left = a if isinstance(a, tuple) else (a,) * len(b)
                    right = b if isinstance(b, tuple) else (b,) * len(a)
                    return tuple(op(x, y) for x, y in zip(left, right, strict=True))
                return op(a, b)
            case _:
                raise TypeError(f"unsupported exact expression: {type(node).__name__}")

    def loop(node, scope):
        stop = visit(node.stop, scope)
        states = tuple(visit(e, scope) for e in node.init)
        found = []
        for k in range(len(stop) if isinstance(stop, tuple) else stop):
            inner = {**scope, node.index: k}
            inner.update(zip(node.states, states, strict=True))
            if node.each:
                found.append(visit(node.output, inner))
            result = visit(node.step, inner)
            states = result if isinstance(result, tuple) else (result,)
        if node.each:
            return all(found) if node.sort is BOOL else tuple(found)
        final = dict(zip(node.states, states, strict=True))
        return visit(node.output, {**scope, **final})

    return visit(expr, env)
