"""Elementwise real functions available in ``axiom.numpy``.

Each function is defined once here, with every meaning Axiom needs: its
definedness condition, its Lean function and the facts proof search may use,
exact evaluation, NumPy and JAX implementations, a runtime validity check and,
where one is known, a rounding rule. Each layer reads these definitions, so a
new function is one module in this package.
"""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from ..core import Expr, register_function


class OutsideDomain(ArithmeticError):
    """Exact evaluation reached an argument outside a function's domain."""


@dataclass(frozen=True)
class Elementwise:
    """A real function of one real argument, applied entrywise to arrays."""

    name: str
    # Lean: the function applied to a real term, the modules that define it
    # and its lemmas, and facts proof search may use.
    lean: str
    imports: tuple[str, ...]
    lemmas: tuple[str, ...]
    # The condition the argument must satisfy, as a core predicate and as Lean
    # text on a rendered term. Both are None for a total function.
    domain: Callable[[Expr], Expr | None]
    domain_text: Callable[[str], str | None]
    # Exact value at an exact real (a Fraction or a SymPy number), and whether
    # that real is in the domain.
    exact: Callable
    defined: Callable
    # Names of the floating-point implementations in NumPy and in jax.numpy,
    # and the check of represented arguments that the validity flag adds.
    numpy: str
    jax: str
    valid: Callable | None = None

    def evaluate(self, value):
        """Exact value, entrywise for nested tuples."""
        if isinstance(value, tuple):
            return tuple(map(self.evaluate, value))
        if not self.defined(value):
            raise OutsideDomain(f"{self.name} is undefined at {value}")
        result = self.exact(value)
        return Fraction(int(result.p), int(result.q)) if result.is_Rational else result

    def __call__(self, x):
        """Run as ordinary Python, or record the call while tracing."""
        from ..frontends.tracing import _Proxy

        if isinstance(x, _Proxy):
            return x._axiom_apply(self.name)
        if isinstance(x, Fraction) or hasattr(x, "is_Rational"):
            return self.evaluate(x)
        import numpy as np

        return getattr(np, self.numpy)(x)


_REGISTRY: dict[str, Elementwise] = {}


def register(op: Elementwise) -> Elementwise:
    register_function(op.name, op.domain)
    _REGISTRY[op.name] = op
    return op


def get(name: str) -> Elementwise | None:
    return _REGISTRY.get(name)


def of(fn) -> Elementwise | None:
    """The definition a function object in ``axiom.numpy`` stands for."""
    return fn if isinstance(fn, Elementwise) and _REGISTRY.get(fn.name) is fn else None


def names() -> tuple[str, ...]:
    return tuple(_REGISTRY)


def imports_for(text: str) -> tuple[str, ...]:
    """Lean imports needed by the registered functions a source mentions."""
    found = []
    for op in _REGISTRY.values():
        if op.lean + " " in text:
            found.extend(op.imports)
    return tuple(dict.fromkeys(found))


def lemmas_for(text: str) -> tuple[str, ...]:
    found = []
    for op in _REGISTRY.values():
        if op.lean + " " in text:
            found.extend(op.lemmas)
    return tuple(dict.fromkeys(found))


# Register the built-in functions.
from . import abs, cos, exp, log, sin, sqrt  # noqa: F401
