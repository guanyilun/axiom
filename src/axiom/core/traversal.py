"""Per-pass graph traversal. Identity is local to this walk and never serialized."""

from collections.abc import Callable
from typing import TypeVar

from .expressions import Expr

T = TypeVar("T")


def fold(root: Expr, step: Callable[[Expr, tuple[T, ...]], T]) -> T:
    """Compute each shared node once, passing one result per edge in source order."""
    results: dict[int, T] = {}

    def visit(node: Expr) -> T:
        key = id(node)
        if key not in results:
            results[key] = step(node, tuple(visit(c) for c in node.children))
        return results[key]

    return visit(root)
