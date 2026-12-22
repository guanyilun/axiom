"""Per-pass graph traversal. Identity is local to this walk and never serialized."""

from collections.abc import Callable, Iterable, Iterator
from typing import TypeVar

from .expressions import Expr
from .types import INT

T = TypeVar("T")


def operands(node) -> tuple:
    """Ordered edges of a node. Operator and contract nodes may hold integer literals."""
    args = getattr(node, "args", None)
    if isinstance(args, tuple):
        return args
    return node.children if isinstance(node, Expr) else ()


def sort_of(term):
    if type(term) is int:
        return INT
    if isinstance(term, Expr):
        return term.sort
    raise TypeError("expected a mathematical term")


def walk(term) -> Iterator:
    """Every occurrence in source order, including repeated shared nodes."""
    yield term
    for arg in operands(term):
        yield from walk(arg)


def fold(
    root,
    step: Callable[[object, tuple[T, ...]], T],
    *,
    statements: Iterable = (),
) -> T:
    """Compute each shared node once, passing one result per edge in source order.

    Earlier statements include computations whose results might be unused
    but whose definedness must still be checked.
    """
    results: dict[int, tuple[object, T]] = {}

    def visit(node) -> T:
        key = id(node)
        if key not in results:
            # Retain the node so its identity stays unique during the pass.
            results[key] = (node, step(node, tuple(map(visit, operands(node)))))
        return results[key][1]

    for statement in statements:
        visit(statement)
    return visit(root)
