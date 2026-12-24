"""Conservative local rewrites. Never erase an evaluation with a partial domain."""

from ..core import REAL, Binary, Constant, Expr, Require, fold, obligations, rebuild


def simplify(expr: Expr) -> Expr:
    """Apply exact real identities. A rewrite is a proposal until checked."""
    return fold(expr, _rewrite)


def _rewrite(expr: Expr, children: tuple[Expr, ...]) -> Expr:
    node = rebuild(expr, children)
    if not isinstance(node, Binary) or node.sort is not REAL:
        return node
    a, b = node.children
    zero, one = Constant(0), Constant(1)
    if node.op == "div" and a == b and not obligations(a):
        return Require(Binary("ne", b, zero), one)
    if node.op == "add":
        if a == zero:
            return b
        if b == zero:
            return a
    if node.op == "mul":
        if a == one:
            return b
        if b == one:
            return a
    return node
