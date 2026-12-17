"""Shared structural operations for immutable mathematical terms."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Sort:
    kind: str
    shape: tuple = ()


class Term:
    args: tuple
    sort: Sort


def sort_of(term):
    if type(term) is int:
        return Sort("integer")
    if isinstance(term, Term):
        return term.sort
    raise TypeError("expected a mathematical term")


def walk(term):
    yield term
    for arg in getattr(term, "args", ()):
        yield from walk(arg)


def substitute(term, bindings):
    """Simultaneous, sort-preserving substitution including literal integers."""
    if term in bindings:
        value = bindings[term]
        if sort_of(term) != sort_of(value):
            raise TypeError("substitution changes the mathematical sort")
        return value
    if not getattr(term, "args", ()):
        return term
    return replace(term, args=tuple(substitute(x, bindings) for x in term.args))
