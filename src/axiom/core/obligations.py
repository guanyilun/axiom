"""Definedness is computed from the tree, including strict evaluation and scope."""

from dataclasses import replace

from .arrays import (
    Eye,
    Fourier,
    Full,
    Get,
    Index,
    Length,
    Put,
    Rearrange,
    Reduce,
    Transpose,
    Tuple,
)
from .bindings import Let, Quantifier, rebuild
from .elementwise import function
from .expressions import (
    Binary,
    Cond,
    Constant,
    Entrywise,
    Expr,
    Pointwise,
    Power,
    Require,
    Unary,
    Var,
    condition,
)
from .loops import At, Loop, PutAt, While
from .traversal import fold
from .types import BOOL, NUMBERS, Mask, Matrix, Vector, named, size_parts


def obligations(expr: Expr) -> tuple[Expr, ...]:
    """Return ordered conditions. Quantified bodies must be total over their domain."""
    return fold(expr, _collect)


def _collect(expr: Expr, children: tuple[tuple[Expr, ...], ...]) -> tuple[Expr, ...]:
    if isinstance(expr, Var | Constant):
        return ()
    if isinstance(expr, Let):
        value, body = children
        return value + tuple(Let(expr.var, expr.value, condition) for condition in body)
    if isinstance(expr, Cond):
        # A branch must be defined only where it is selected.
        chosen, then, orelse = children
        other = Unary("not", expr.condition)
        return (
            *chosen,
            *(Binary("implies", expr.condition, check) for check in then),
            *(Binary("implies", other, check) for check in orelse),
        )
    if isinstance(expr, Quantifier):
        # Never discharge a partial existential with a different witness.
        return tuple(
            Quantifier("forall", expr.var, condition) for condition in children[0]
        )
    if isinstance(expr, Loop):
        # Every step must be defined at the states it starts from, and the
        # output where it is computed.
        *outside, step, output = children
        return (
            *(check for checks in outside for check in checks),
            *(replace(expr, output=check, each=True) for check in step),
            *(_everywhere(replace(expr, output=check)) for check in output),
        )
    if isinstance(expr, While):
        test, *init, step, output = children

        def always(check):
            return replace(expr, output=check, kind="always")

        return (
            *(check for checks in init for check in checks),
            *map(always, test),
            # A step runs only where the condition holds.
            *(always(Binary("implies", expr.condition, check)) for check in step),
            replace(expr, output=Constant(True, BOOL), kind="stops"),
            *(replace(expr, output=check) for check in output),
        )
    if isinstance(expr, At | PutAt | Eye | Full | Tuple):
        # A loop's index stays below the length of every vector.
        return tuple(check for checks in children for check in checks)
    if isinstance(expr, Require):
        return (*children[0], expr.condition, *children[1])
    if isinstance(expr, Binary):
        checks = children[0] + children[1]
        if expr.op == "div":
            nonzero = condition("ne", expr.right, Constant(0))
            return (*checks, _everywhere(nonzero))
        return checks
    if isinstance(expr, Entrywise):
        return children[0] + children[1]
    if isinstance(expr, Rearrange):
        return tuple(c for child in children for c in child)
    if isinstance(expr, Get | Put):
        k, size = expr.index, Length(expr.arg)
        if isinstance(size.size, str) and size_parts(size.size)[2] >= (
            -k if k < 0 else k + 1
        ):
            # A size n // 2 + 1 is at least 1.
            return tuple(c for child in children for c in child)
        inside = (
            Binary("le", Constant(-k), size)
            if k < 0
            else Binary("lt", Constant(k), size)
        )
        return tuple(c for child in children for c in child) + (inside,)
    if isinstance(expr, Reduce):
        if expr.op in ("sum", "prod"):
            return children[0]
        lengths = (Length(expr.arg, k) for k in expr.reduced)
        return (*children[0], *(Binary("lt", Constant(0), n) for n in lengths))
    if isinstance(expr, Power | Length | Transpose | Fourier):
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


def _everywhere(predicate: Expr) -> Expr:
    """One predicate from a condition per entry."""
    return Unary("all", predicate) if isinstance(predicate.sort, Mask) else predicate


def _lift(expr: Expr, arrays: dict) -> Expr:
    """Put arrays in place of scalar variables, so conditions hold per entry."""

    def step(node, children):
        if isinstance(node, Var):
            return arrays.get(node, node)
        if isinstance(node, Binary) and node.sort is BOOL:
            return condition(node.op, *children)
        return rebuild(node, children)

    return fold(expr, step)


def _entrywise(domain, expr: Pointwise) -> tuple[Expr, ...]:
    """A function's condition on scalar arguments, or at each array entry."""
    sort = expr.sort
    if sort in NUMBERS:
        indices = (None,)
    elif named(sort):
        # State the condition on scalars, then at every entry at once.
        entries = tuple(
            Var(f"t{k}", BOOL if isinstance(a.sort, Mask) else a.sort.entry)
            if a.sort is not BOOL and a.sort not in NUMBERS
            else a
            for k, a in enumerate(expr.args)
        )
        scalar = domain(*entries)
        if scalar is None:
            return ()
        arrays = {t: a for t, a in zip(entries, expr.args, strict=True) if t is not a}
        return (_everywhere(_lift(scalar, arrays)),)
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
