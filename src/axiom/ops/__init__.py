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

from ..array_ops import symbolic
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
        if len(args) != len(self.params):
            raise TypeError(f"{self.name} expects {len(self.params)} arguments")
        for arg in args:
            if symbolic(arg):
                return arg._axiom_apply(self.name, args)
        if any(exact_value(x) for x in args):
            return self.evaluate(*(_tuples(x) for x in args))
        import numpy as np

        return getattr(np, self.numpy)(*args)


def exact_value(x) -> bool:
    """Whether x is an exact real (a Fraction or SymPy number) or a sequence of them."""
    if isinstance(x, tuple | list):
        return any(exact_value(v) for v in x)
    return isinstance(x, Fraction) or hasattr(x, "is_Rational")


def _tuples(x):
    return tuple(_tuples(v) for v in x) if isinstance(x, tuple | list) else x


@dataclass(frozen=True)
class Composite:
    """A function defined from Axiom's primitives, such as mean = sum / size.

    ``define`` uses only ``axiom.numpy`` functions and arithmetic, so each
    frontend records it as the primitives it is made of and every layer
    follows. Ordinary arrays run NumPy's function of the same meaning; exact
    values (tuples of Fractions) follow the definition.
    """

    name: str
    define: Callable
    # NumPy's function of the same meaning, or None to run the definition on
    # arrays (for functions NumPy lacks, such as SciPy's logsumexp).
    numpy: str | None = None
    arity: int = 1

    def __call__(self, *args):
        if len(args) != self.arity:
            raise TypeError(f"{self.name} expects {self.arity} arguments")
        if any(symbolic(a) for a in args):
            return self.define(*args)
        if any(isinstance(a, tuple | list) or exact_value(a) for a in args):
            return self.evaluate(*args)
        if self.numpy is None:
            return self.define(*args)
        import numpy as np

        return getattr(np, self.numpy)(*args)

    def evaluate(self, *args):
        """Exact value at tuples of exact reals and exact scalars."""
        from ..backends.exact import evaluate
        from ..core import Var, Vector
        from ..frontends.tracing import capture

        inputs = tuple(
            Var(f"a{k}", Vector("n") if isinstance(a, tuple | list) else REAL)
            for k, a in enumerate(args)
        )
        program = capture(self.define, inputs)
        values = (tuple(a) if isinstance(a, tuple | list) else a for a in args)
        return evaluate(program.body, dict(zip(inputs, values, strict=True)))


_COMPOSITES: dict[str, Composite] = {}


def register_composite(op: Composite) -> Composite:
    if op.name in _COMPOSITES and _COMPOSITES[op.name] is not op:
        raise ValueError(f"function {op.name} is already registered")
    _COMPOSITES[op.name] = op
    return op


def composite(fn) -> Composite | None:
    """The composite a function object in ``axiom.numpy`` stands for."""
    if isinstance(fn, Composite) and _COMPOSITES.get(fn.name) is fn:
        return fn
    return None


def composite_named(name: str) -> Composite | None:
    return _COMPOSITES.get(name)


def composite_names() -> tuple[str, ...]:
    return tuple(_COMPOSITES)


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


# Register the built-in functions: elementwise ones, then composites, whose
# definitions use them.
from . import (  # noqa: F401
    abs,
    cos,
    dot,
    exp,
    expm1,
    log,
    log2,
    maximum,
    mean,
    minimum,
    sigmoid,
    sin,
    sinh,
    softplus,
    sqrt,
    square,
    std,
    tan,
    var,
    where,
)
