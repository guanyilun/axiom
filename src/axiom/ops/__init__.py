"""Elementwise functions available in ``axiom.numpy``.

Each function is defined once here, with every meaning Axiom needs: its
definedness condition, its Lean function and the facts proof search may use,
exact evaluation, NumPy and JAX implementations, a runtime validity check and,
where one is known, a rounding rule. Each layer reads these definitions, so a
new function is one module in this package.
"""

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from types import ModuleType

from ..array_ops import symbolic
from ..core import (
    COMPLEX,
    REAL,
    Expr,
    Pointwise,
    alike,
    entry_of,
    register_function,
)
from ..recording import capturing, record_constant_call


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
    # The floating-point implementations: a NumPy function's name, or for
    # functions NumPy lacks a formula numpy(np, *args); a name in jax.numpy,
    # or a dotted name under jax such as "scipy.special.entr". Then the check
    # of represented arguments that the validity flag adds.
    numpy: str | Callable
    jax: str
    valid: Callable | None = None
    # Scalar sort of each parameter; real parameters also accept arrays.
    params: tuple = (REAL,)
    # Lean text from argument texts, when prefix application does not fit,
    # and a tactic proof search tries on goals that mention the function.
    render: Callable[..., str] | None = None
    tactic: str | None = None
    # Where users find it under axiom, such as "scipy.special.entr"; by
    # default axiom.numpy.<name>.
    path: str | None = None
    # A Lean file in axiom/ops/lean/ with Axiom's own definitions and proved
    # facts, for functions Mathlib lacks (namespace AxiomFn, no imports: the
    # modules it needs are in imports). Proofs that mention the function
    # include it.
    library: str | None = None
    # Definitional expansions (sinh x = (exp x - exp (-x)) / 2), which proofs
    # try only after the facts in `lemmas` alone fail: expanding first would
    # hide identities such as cosh x ^ 2 - sinh x ^ 2 = 1.
    expansions: tuple[str, ...] = ()
    # Text that marks the function in rendered goals, when a render does not
    # show `lean` (x ^ y for Real.rpow); by default `lean` and a space.
    mark: str | None = None
    # For functions of complex numbers too: True if the same definition holds
    # with complex numbers for all real parameters, as for where, or what the
    # function is for them in terms of others.
    complex: bool | Callable[..., Expr] = False

    def mentioned(self, text: str) -> bool:
        return (self.mark or self.lean + " ") in text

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
        recorded = record_constant_call(self.name, args)
        if recorded is not None:
            return recorded
        if any(exact_value(x) for x in args):
            return self.evaluate(*(_tuples(x) for x in args))
        import numpy as np

        if callable(self.numpy):
            return self.numpy(np, *args)
        return getattr(np, self.numpy)(*args)


def jax_function(name: str):
    """JAX's implementation: name in jax.numpy, or a dotted name under jax."""
    path = f"jax.{name}" if "." in name else f"jax.numpy.{name}"
    module, _, attribute = path.rpartition(".")
    return getattr(importlib.import_module(module), attribute)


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
    # Values of the trailing parameters when a call leaves them out, as
    # scipy.stats.norm.logpdf(x) means loc = 0 and scale = 1.
    defaults: tuple = ()
    # Positions of parameters that are Python ints fixed when the program is
    # written, as jax.lax.integer_pow's exponent: every frontend passes the
    # literal through to the definition, which may use it as x ** n.
    static: tuple = ()
    # Names of literal keyword arguments, such as axis, which every frontend
    # passes to the definition.
    options: tuple = ()
    # Where users find it under axiom, if neither the name nor numpy.<name>.
    path: str | None = None
    # The name of the last operand, if a call may give it by name: irfft(y, n=n).
    last: str | None = None

    def __call__(self, *args, **options):
        if self.last in options and len(args) == self.arity - 1:
            args = (*args, options.pop(self.last))
        extra = args[self.arity :]
        if len(extra) <= len(self.options):
            args = args[: self.arity]
            options = {**dict(zip(self.options, extra, strict=False)), **options}
        if not set(options) <= set(self.options):
            raise TypeError(f"unexpected arguments of {self.name}")
        missing = self.arity - len(args)
        if 0 < missing <= len(self.defaults):
            args = (*args, *self.defaults[len(self.defaults) - missing :])
        if len(args) != self.arity:
            raise TypeError(f"{self.name} expects {self.arity} arguments")
        # During a capture, constants follow the definition so the program
        # records terms such as log(2) instead of floats.
        if any(symbolic(a) for a in args) or capturing():
            return self.define(*args, **options)
        if any(isinstance(a, tuple | list) or exact_value(a) for a in args):
            return self.evaluate(*args, **options)
        if self.numpy is None:
            return self.define(*args, **options)
        import numpy as np

        return getattr(np, self.numpy)(*args, **options)

    def evaluate(self, *args, **options):
        """Exact value at tuples of exact reals and exact scalars."""
        from ..backends.exact import evaluate
        from ..core import Var, array_of
        from ..frontends.tracing import capture

        dynamic = [k for k in range(len(args)) if k not in self.static]

        def sort(value):
            axes, entries = 0, [value]
            while entries and isinstance(entries[0], tuple | list):
                axes, entries = axes + 1, [x for part in entries for x in part]
            real = all(getattr(x, "is_real", True) is not False for x in entries)
            shape = ("m", "n")[2 - axes :] if axes else ()
            return array_of(shape, REAL if real else COMPLEX)

        inputs = tuple(Var(f"a{k}", sort(args[k])) for k in dynamic)

        def run(*values):
            full = list(args)
            for k, v in zip(dynamic, values, strict=True):
                full[k] = v
            return self.define(*full, **options)

        program = capture(run, inputs)

        def frozen(value):
            if isinstance(value, tuple | list):
                return tuple(map(frozen, value))
            return value

        values = (frozen(args[k]) for k in dynamic)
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

# Modules users call registered functions from. A function is at its path
# under axiom: an elementwise function's path, a composite's dotted name (such
# as "nn.relu" or "scipy.stats.norm.logpdf"), or else numpy.<name>.
PUBLIC_MODULES = (
    "axiom",
    "axiom.numpy",
    "axiom.nn",
    "axiom.scipy",
    "axiom.scipy.special",
    "axiom.scipy.stats",
    "axiom.lax",
)


class Namespace:
    """A group of functions under one name, such as scipy.stats.norm."""

    def __init__(self, name: str, **members):
        self._name = name
        vars(self).update(members)

    def __repr__(self):
        return f"<axiom {self._name}>"


def public_namespace(obj) -> bool:
    """Whether source programs may look up functions as attributes of obj."""
    if isinstance(obj, Namespace):
        return True
    return isinstance(obj, ModuleType) and obj.__name__ in PUBLIC_MODULES


def path(name: str) -> str | None:
    """Where users find a registered function, relative to axiom."""
    op = _REGISTRY.get(name) or _COMPOSITES.get(name)
    if op is None:
        return None
    if getattr(op, "path", None):
        return op.path
    return name if "." in name else f"numpy.{name}"


def public(name: str):
    """The object users call for a registered function, or None."""
    if path(name) is None:
        return None
    parts = path(name).split(".")
    for k in range(len(parts) - 1, 0, -1):
        module = "axiom." + ".".join(parts[:k])
        if module not in PUBLIC_MODULES:
            continue
        obj = importlib.import_module(module)
        for part in parts[k:]:
            obj = vars(obj).get(part) if public_namespace(obj) else None
        return obj
    return None


# Further paths of registered functions: one definition, with its facts and
# proofs, exported wherever the libraries Axiom mirrors name it (jax.lax.exp is
# jax.numpy.exp; jax.nn.sigmoid and scipy.special.expit are jax.numpy's sigmoid).
# A function's own module never needs to change for another library to export it.
_ALIASES: dict[str, list[str]] = {}


def alias(name: str, *paths: str) -> None:
    """Export the registered function name also at each of paths (relative to
    axiom, such as "lax.exp")."""
    _ALIASES.setdefault(name, []).extend(paths)


def paths(name: str) -> tuple[str, ...]:
    """Every path a registered function is exported at: its own, then aliases.
    Aliases of functions not registered here are ignored."""
    own = path(name)
    return () if own is None else (own, *_ALIASES.get(name, ()))


def public_parts() -> frozenset[str]:
    """Every attribute name on a path to a registered function."""
    found = (p for n in (*names(), *composite_names()) for p in paths(n))
    return frozenset(part for p in found for part in p.split("."))


def register(op: Elementwise) -> Elementwise:
    register_function(op.name, op.params, op.domain, op.complex is True)
    _REGISTRY[op.name] = op
    return op


def get(name: str) -> Elementwise | None:
    return _REGISTRY.get(name)


def of(fn) -> Elementwise | None:
    """The definition a function object in ``axiom.numpy`` stands for."""
    return fn if isinstance(fn, Elementwise) and _REGISTRY.get(fn.name) is fn else None


def pointwise(name: str, args: tuple[Expr, ...]) -> Expr:
    """A registered function of these arguments, which may be complex if the
    function has a meaning for them."""
    numbers = [a for a in args if entry_of(a.sort) is not None]
    if any(entry_of(a.sort) is COMPLEX for a in numbers):
        meaning = _REGISTRY[name].complex
        if callable(meaning):
            return meaning(*alike(*args))
        if meaning:
            args = tuple(alike(*args))
    return Pointwise(name, tuple(args))


def names() -> tuple[str, ...]:
    return tuple(_REGISTRY)


def all_imports() -> tuple[str, ...]:
    """Every Mathlib module the registered functions need, for setup scripts."""
    return tuple(dict.fromkeys(m for op in _REGISTRY.values() for m in op.imports))


def imports_for(text: str) -> tuple[str, ...]:
    """Lean imports needed by the registered functions a source mentions."""
    found = []
    for op in _REGISTRY.values():
        if op.mentioned(text):
            found.extend(op.imports)
    return tuple(dict.fromkeys(found))


def library_source(op: Elementwise) -> str:
    from importlib.resources import files

    return files("axiom.ops").joinpath("lean", op.library).read_text(encoding="utf-8")


def libraries_for(text: str) -> str:
    """Lean declarations of the registered functions a source mentions."""
    found = dict.fromkeys(
        op.library for op in _REGISTRY.values() if op.library and op.mentioned(text)
    )
    ops = {op.library: op for op in _REGISTRY.values() if op.library}
    return "".join(library_source(ops[name]) + "\n" for name in found)


def lemmas_for(text: str) -> tuple[str, ...]:
    found = []
    for op in _REGISTRY.values():
        if op.mentioned(text):
            found.extend(op.lemmas)
    return tuple(dict.fromkeys(found))


def expansions_for(text: str) -> tuple[str, ...]:
    """Definitional expansions of the registered functions a goal mentions."""
    found = []
    for op in _REGISTRY.values():
        if op.mentioned(text):
            found.extend(op.expansions)
    return tuple(dict.fromkeys(found))


def tactics_for(text: str) -> tuple[str, ...]:
    """Extra proof tactics of the registered functions a goal mentions."""
    found = (op.tactic for op in _REGISTRY.values() if op.mentioned(text))
    return tuple(dict.fromkeys(t for t in found if t is not None))


def exports(module: str) -> dict:
    """What a public module (relative to axiom, such as "numpy" or "scipy.stats")
    exports: its registered functions by attribute name, and for paths one
    level deeper (scipy.stats.norm.logpdf) a Namespace per group."""
    found: dict = {}
    depth = module.count(".") + 1
    for name, where in (
        (n, p) for n in (*names(), *composite_names()) for p in paths(n)
    ):
        parts = where.split(".")
        if ".".join(parts[:depth]) != module:
            continue
        op = _REGISTRY.get(name) or _COMPOSITES.get(name)
        rest = parts[depth:]
        if len(rest) == 1:
            found[rest[0]] = op
        elif len(rest) == 2:
            group = found.setdefault(rest[0], Namespace(f"{module}.{rest[0]}"))
            setattr(group, rest[1], op)
    return found


def _register_all():
    """Import every module of this package, each registering its function: a new
    function is one file. Modules import what they build on themselves."""
    import pkgutil

    for module in sorted(m.name for m in pkgutil.iter_modules(__path__)):
        importlib.import_module(f"{__name__}.{module}")


_register_all()
