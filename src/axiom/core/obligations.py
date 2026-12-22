"""Definedness is computed from the tree, including strict evaluation and scope."""

from .arrays import Index
from .bindings import Let, Quantifier
from .elementwise import function
from .expressions import Binary, Constant, Expr, Power, Require, Unary, Var
from .traversal import fold
from .types import REAL, Matrix, Vector


def obligations(expr: Expr) -> tuple[Expr, ...]:
    """Return ordered conditions. Quantified bodies must be total over their domain."""
    return fold(expr, _collect)


def _collect(expr: Expr, children: tuple[tuple[Expr, ...], ...]) -> tuple[Expr, ...]:
    if isinstance(expr, Var | Constant):
        return ()
    if isinstance(expr, Let):
        value, body = children
        return value + tuple(Let(expr.var, expr.value, condition) for condition in body)
    if isinstance(expr, Quantifier):
        # Never discharge a partial existential with a different witness.
        return tuple(
            Quantifier("forall", expr.var, condition) for condition in children[0]
        )
    if isinstance(expr, Require):
        return (*children[0], expr.condition, *children[1])
    if isinstance(expr, Binary):
        checks = children[0] + children[1]
        if expr.op == "div":
            return (*checks, Binary("ne", expr.right, Constant(0)))
        return checks
    if isinstance(expr, Power):
        return children[0]
    if isinstance(expr, Unary):
        if expr.op == "expect":
            return (*children[0], Unary("integrable", expr.arg))
        fn = function(expr.op)
        if fn is not None:
            return (*children[0], *_entrywise(fn.domain, expr.arg))
        return children[0]
    raise TypeError("no definedness rule for this expression")


def _entrywise(domain, arg: Expr) -> tuple[Expr, ...]:
    """A function's condition on a real argument, or on each entry of an array."""
    if arg.sort is REAL:
        entries = (arg,)
    elif isinstance(arg.sort, Vector) and arg.sort.length != "n":
        entries = tuple(Index(arg, i) for i in range(arg.sort.length))
    elif isinstance(arg.sort, Matrix):
        entries = tuple(
            Index(arg, (i, j))
            for i in range(arg.sort.rows)
            for j in range(arg.sort.cols)
        )
    else:
        raise TypeError("no definedness rule for this expression")
    return tuple(c for c in map(domain, entries) if c is not None)
