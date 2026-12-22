"""Registered elementwise real functions: names, sorts and definedness.

The core records only what an expression needs: a function's name and the
condition its argument must satisfy. Each function's Lean, exact, numerical
and rounding meanings live with its definition in ``axiom.ops``.
"""

from collections.abc import Callable
from dataclasses import dataclass

# Given an argument expression, the predicate it must satisfy, or None.
Domain = Callable[[object], object]


@dataclass(frozen=True)
class Function:
    name: str
    domain: Domain


_FUNCTIONS: dict[str, Function] = {}


def register(name: str, domain: Domain) -> Function:
    if not name.isidentifier():
        raise ValueError("function names are identifiers")
    if name in _FUNCTIONS and _FUNCTIONS[name].domain is not domain:
        raise ValueError(f"function {name} is already registered")
    _FUNCTIONS[name] = Function(name, domain)
    return _FUNCTIONS[name]


def function(name: str) -> Function | None:
    return _FUNCTIONS.get(name)
