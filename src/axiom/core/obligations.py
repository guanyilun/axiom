"""Definedness is computed from the tree, including strict evaluation and scope."""

from .arrays import Index, Length
from .bindings import Let, Quantifier
from .elementwise import function
from .expressions import Binary, Constant, Expr, Pointwise, Power, Require, Unary, Var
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
    if isinstance(expr, Power | Length):
        return children[0]
    if isinstance(expr, Unary):
        if expr.op == "expect":
            return (*children[0], Unary("integrable", expr.arg))
        return children[0]
    if isinstance(expr, Pointwise):
        # Both branches of where are evaluated, as in NumPy, so every
        # argument must be defined whichever entry is selected.
        checks = tuple(c for child in children for c in child)
        return (*checks, *_entrywise(function(expr.name).domain, expr))
    raise TypeError("no definedness rule for this expression")


def _entrywise(domain, expr: Pointwise) -> tuple[Expr, ...]:
    """A function's condition on scalar arguments, or at each array entry."""
    sort = expr.sort
    if sort is REAL:
        indices = (None,)
    elif sort == Vector("n"):
        return ()  # only total functions apply to vectors of length n
    elif isinstance(sort, Vector):
        indices = tuple(range(sort.length))
    elif isinstance(sort, Matrix):
        indices = tuple((i, j) for i in range(sort.rows) for j in range(sort.cols))
    else:
        raise TypeError("no definedness rule for this expression")
    conditions = (
        domain(
            *(Index(a, i) if i is not None and a.sort == sort else a for a in expr.args)
        )
        for i in indices
    )
    return tuple(c for c in conditions if c is not None)
