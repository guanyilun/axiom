"""Elementwise functions available in ``axiom.numpy``.

Each function is defined once here, with every meaning Axiom needs: its
definedness condition, its Lean function and the facts proof search may use,
exact evaluation, NumPy and JAX implementations, a runtime validity check and,
where one is known, a rounding rule. Each layer reads these definitions, so a
new function is one module in this package.
"""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from ..core import REAL, Expr, register_function


class OutsideDomain(ArithmeticError):
    """Exact evaluation reached an argument outside a function's domain."""


@dataclass(frozen=True)
class Elementwise:
    """A real function of scalar arguments, applied entrywise to arrays."""

    name: str
    # Lean: the function's name, the modules that define it and facts proof
    # search may use. The name also marks the function in rendered goals.
    lean: str
    imports: tuple[str, ...]
    lemmas: tuple[str, ...]
    # The condition the arguments must satisfy, as a core predicate and as
    # Lean text on rendered terms. Both return None for a total function.
    domain: Callable[..., Expr | None]
    domain_text: Callable[..., str | None]
    # Exact value at exact arguments (Fractions, SymPy numbers or booleans),
    # and whether those arguments are in the domain.
    exact: Callable
    defined: Callable
    # Names of the floating-point implementations in NumPy and in jax.numpy,
    # and the check of represented arguments that the validity flag adds.
    numpy: str
    jax: str
    valid: Callable | None = None
    # Scalar sort of each parameter; real parameters also accept arrays.
    params: tuple = (REAL,)
    # Lean text from argument texts, when prefix application does not fit,
    # and a tactic proof search tries on goals that mention the function.
    render: Callable[..., str] | None = None
    tactic: str | None = None

    def lean_text(self, *args: str) -> str:
        if self.render is not None:
            return self.render(*args)
        return f"({self.lean} {' '.join(args)})"

    def evaluate(self, *values):
        """Exact value, entrywise when any argument is a nested tuple."""
        if any(isinstance(v, tuple) for v in values):
            length = next(len(v) for v in values if isinstance(v, tuple))
            return tuple(
                self.evaluate(*(v[k] if isinstance(v, tuple) else v for v in values))
                for k in range(length)
            )
        if not self.defined(*values):
            shown = ", ".join(map(str, values))
            raise OutsideDomain(f"{self.name} is undefined at {shown}")
        result = self.exact(*values)
        if isinstance(result, Fraction | int):
            return Fraction(result)
        return Fraction(int(result.p), int(result.q)) if result.is_Rational else result

    def __call__(self, *args):
        """Run as ordinary Python, or record the call while tracing."""
        from ..frontends.tracing import _Proxy

        if len(args) != len(self.params):
            raise TypeError(f"{self.name} expects {len(self.params)} arguments")
        for arg in args:
            if isinstance(arg, _Proxy):
                return arg._axiom_apply(self.name, args)
        if any(isinstance(x, Fraction) or hasattr(x, "is_Rational") for x in args):
            return self.evaluate(*args)
        import numpy as np

        return getattr(np, self.numpy)(*args)


_REGISTRY: dict[str, Elementwise] = {}


def register(op: Elementwise) -> Elementwise:
    register_function(op.name, op.params, op.domain)
    _REGISTRY[op.name] = op
    return op


def get(name: str) -> Elementwise | None:
    return _REGISTRY.get(name)


def of(fn) -> Elementwise | None:
    """The definition a function object in ``axiom.numpy`` stands for."""
    return fn if isinstance(fn, Elementwise) and _REGISTRY.get(fn.name) is fn else None


def names() -> tuple[str, ...]:
    return tuple(_REGISTRY)


def all_imports() -> tuple[str, ...]:
    """Every Mathlib module the registered functions need, for setup scripts."""
    return tuple(dict.fromkeys(m for op in _REGISTRY.values() for m in op.imports))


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


def tactics_for(text: str) -> tuple[str, ...]:
    """Extra proof tactics of the registered functions a goal mentions."""
    found = (op.tactic for op in _REGISTRY.values() if op.lean + " " in text)
    return tuple(dict.fromkeys(t for t in found if t is not None))


# Register the built-in functions.
from . import abs, cos, exp, log, maximum, minimum, sin, sqrt, where  # noqa: F401
