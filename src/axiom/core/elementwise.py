"""Registered elementwise functions: names, parameter sorts and definedness.

The core records only what an expression needs: a function's name, the sort
of each scalar parameter and the condition its arguments must satisfy. Each
function's Lean, exact, numerical and rounding meanings live with its
definition in ``axiom.ops``.
"""

from collections.abc import Callable
from dataclasses import dataclass

# Given one scalar expression per parameter, the predicate they must satisfy,
# or None for a total function.
Domain = Callable[..., object]


@dataclass(frozen=True)
class Function:
    name: str
    # Scalar sorts of the parameters, e.g. (BOOL, REAL, REAL) for where.
    params: tuple
    domain: Domain
    # Whether complex numbers can take the place of all real parameters.
    complex: bool = False


_FUNCTIONS: dict[str, Function] = {}


def register(
    name: str, params: tuple, domain: Domain, complex: bool = False
) -> Function:
    if not name.isidentifier():
        raise ValueError("function names are identifiers")
    if not params:
        raise ValueError("functions take at least one argument")
    entry = Function(name, tuple(params), domain, complex)
    if name in _FUNCTIONS and _FUNCTIONS[name] != entry:
        raise ValueError(f"function {name} is already registered")
    _FUNCTIONS[name] = entry
    return entry


def function(name: str) -> Function | None:
    return _FUNCTIONS.get(name)
