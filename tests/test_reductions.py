"""Every composite reduction behaves the same in every layer.

REDUCTIONS is the reference for each composite in ``axiom.numpy``: exact
values on small vectors, whether the empty vector is outside its domain, and
Lean claims over vectors of every length n with expected outcomes. The checks
below are generic, so a new composite needs only its entry here.
"""

import linecache
import os
import unittest
from fractions import Fraction
from importlib.util import find_spec

import sympy as sp

import axiom as ax
import axiom.numpy as anp
from axiom import ops
from axiom.backends.exact import DomainError
from axiom.backends.exact import evaluate as exact_evaluate
from axiom.core import REAL, Var, Vector
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture

F = Fraction

# name -> the call as source text over a vector x and reals c, d, e, points
# (x, scalars, exact value), whether the empty vector is undefined, points
# outside the domain (x, scalars), and claims. "scalars" is how many of c, d, e
# the entry uses (default 1); the scalars of a point are c or a tuple (c, d,
# ...). A claim is (reference body, implementation body, guard or None,
# expected status set). The reference is read from source, the implementation
# and the guard are traced, and Lean checks them for every vector length n.
REDUCTIONS = {
    "mean": {
        "call": "anp.mean(x)",
        "points": [
            ((F(1), F(2), F(6)), F(0), F(3)),
            ((F(1, 2), F(1, 3)), F(0), F(5, 12)),
            ((F(-4),), F(0), F(-4)),
        ],
        "empty_undefined": True,
        "claims": [
            ("anp.mean(x) + c", "anp.sum(x + c) / anp.size(x)", "nonempty", {"PROVED"}),
            ("c * anp.mean(x)", "anp.mean(c * x)", "nonempty", {"PROVED"}),
            (
                "anp.mean(x) / c",
                "anp.sum(x) / (anp.size(x) * c)",
                "nonempty_positive",
                {"PROVED"},
            ),
            # c may be zero.
            (
                "anp.mean(x) / c",
                "anp.sum(x) / (anp.size(x) * c)",
                "nonempty",
                {"UNKNOWN"},
            ),
            ("anp.mean(x)", "anp.sum(x) / (anp.size(x) + 1)", "nonempty", {"UNKNOWN"}),
            # Proves only if the empty vector were allowed.
            ("anp.mean(x) + c", "anp.sum(x + c) / anp.size(x)", None, {"UNKNOWN"}),
        ],
    },
    "sigmoid": {
        "call": "anp.sigmoid(c)",
        "points": [
            ((), F(0), F(1, 2)),
            ((), F(1), 1 / (1 + sp.exp(-1))),
            ((), F(-2), 1 / (1 + sp.exp(2))),
        ],
        "empty_undefined": False,
        "claims": [
            ("1", "anp.sigmoid(c) + anp.sigmoid(0 - c)", None, {"PROVED"}),
            ("anp.sigmoid(c)", "1 / (1 + anp.exp(0 - c))", None, {"PROVED"}),
            ("anp.sigmoid(c)", "anp.exp(c) / (1 + anp.exp(c))", None, {"PROVED"}),
            ("anp.sigmoid(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "softplus": {
        "call": "anp.softplus(c)",
        "points": [
            ((), F(0), sp.log(2)),
            ((), F(1), sp.log(1 + sp.E)),
            ((), F(-1), sp.log(1 + sp.exp(-1))),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.softplus(c)", "anp.log(1 + anp.exp(c))", None, {"PROVED"}),
            ("anp.softplus(c)", "anp.log(anp.exp(c) + 1)", None, {"PROVED"}),
            ("anp.softplus(c)", "anp.exp(c)", None, {"UNKNOWN"}),
        ],
    },
    "log1p": {
        "call": "anp.log1p(c)",
        "points": [
            ((), F(0), F(0)),
            ((), F(1), sp.log(2)),
            ((), F(-1, 2), -sp.log(2)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.log1p(c)", "anp.log(1 + c)", "above_minus_one", {"PROVED"}),
            ("anp.log1p(c)", "c", "above_minus_one", {"UNKNOWN"}),
            # Proves only if log's domain were dropped.
            ("anp.log1p(c)", "anp.log1p(c) + 0", None, {"UNKNOWN"}),
        ],
    },
    "expm1": {
        "call": "anp.expm1(c)",
        "points": [
            ((), F(0), F(0)),
            ((), F(1), sp.E - 1),
            ((), F(-1), sp.exp(-1) - 1),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.exp(c)", "anp.expm1(c) + 1", None, {"PROVED"}),
            ("anp.expm1(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "square": {
        "call": "anp.square(c)",
        "points": [((), F(3), F(9)), ((), F(-1, 2), F(1, 4))],
        "empty_undefined": False,
        "claims": [
            ("c * c", "anp.square(c)", None, {"PROVED"}),
            ("anp.square(c)", "anp.square(0 - c)", None, {"PROVED"}),
            ("anp.square(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "norm": {
        "call": "anp.norm(x)",
        "points": [
            ((F(3), F(4)), F(0), F(5)),
            ((F(1), F(1)), F(0), sp.sqrt(2)),
            ((), F(0), F(0)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.dot(x, x)", "anp.norm(x) * anp.norm(x)", None, {"PROVED"}),
            ("anp.norm(x)", "anp.sqrt(anp.sum(x * x))", None, {"PROVED"}),
            ("anp.norm(x)", "anp.sum(x)", None, {"UNKNOWN"}),
        ],
    },
    "logsumexp": {
        "call": "anp.logsumexp(x)",
        "points": [
            ((F(0),), F(0), F(0)),
            ((F(0), F(0)), F(0), sp.log(2)),
            ((F(1), F(2)), F(0), sp.log(sp.E + sp.E**2)),
        ],
        "empty_undefined": True,
        "claims": [
            (
                "anp.logsumexp(x)",
                "anp.log(anp.sum(anp.exp(x)))",
                "nonempty",
                {"PROVED"},
            ),
            ("anp.logsumexp(x)", "anp.sum(x)", "nonempty", {"UNKNOWN"}),
            # The sum is 0 for the empty vector, where log is undefined.
            ("anp.logsumexp(x)", "anp.logsumexp(x) + 0", None, {"UNKNOWN"}),
        ],
    },
    "exp2": {
        "call": "anp.exp2(c)",
        "points": [
            ((), F(0), F(1)),
            ((), F(3), F(8)),
            ((), F(-1), F(1, 2)),
            ((), F(1, 2), sp.sqrt(2)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.exp2(c)", "anp.exp(c * anp.log(2))", None, {"PROVED"}),
            ("anp.log(anp.exp2(c))", "c * anp.log(2)", None, {"PROVED"}),
            ("anp.exp2(c) * anp.exp2(c)", "anp.exp2(2 * c)", None, {"PROVED"}),
            ("anp.exp2(c)", "2 * c", None, {"UNKNOWN"}),
        ],
    },
    "logaddexp": {
        "call": "anp.logaddexp(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(0), F(0)), sp.log(2)),
            ((), (F(1), F(2)), sp.log(sp.E + sp.E**2)),
            ((), (F(-1), F(3)), sp.log(sp.exp(-1) + sp.exp(3))),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.logaddexp(c, d)", "anp.logaddexp(d, c)", None, {"PROVED"}),
            (
                "anp.exp(anp.logaddexp(c, d))",
                "anp.exp(c) + anp.exp(d)",
                None,
                {"PROVED"},
            ),
            ("anp.logaddexp(c, c)", "c + anp.log(2)", None, {"PROVED"}),
            ("anp.logaddexp(c, d)", "anp.maximum(c, d)", None, {"UNKNOWN"}),
        ],
    },
    "logaddexp2": {
        "call": "anp.logaddexp2(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(0), F(0)), F(1)),
            ((), (F(3), F(3)), F(4)),
            ((), (F(1), F(2)), sp.log(6) / sp.log(2)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.logaddexp2(c, d)", "anp.logaddexp2(d, c)", None, {"PROVED"}),
            ("anp.logaddexp2(c, c)", "c + 1", None, {"PROVED"}),
            (
                "anp.exp2(anp.logaddexp2(c, d))",
                "anp.exp2(c) + anp.exp2(d)",
                None,
                {"PROVED"},
            ),
            ("anp.logaddexp2(c, d)", "anp.maximum(c, d)", None, {"UNKNOWN"}),
        ],
    },
    "hypot": {
        "call": "anp.hypot(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(3), F(4)), F(5)),
            ((), (F(1), F(1)), sp.sqrt(2)),
            ((), (F(0), F(-2)), F(2)),
            ((), (F(5, 2), F(6)), F(13, 2)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.hypot(c, d) * anp.hypot(c, d)", "c * c + d * d", None, {"PROVED"}),
            ("anp.hypot(c, d)", "anp.hypot(d, c)", None, {"PROVED"}),
            ("anp.abs(c)", "anp.hypot(c, 0)", None, {"PROVED"}),
            ("anp.hypot(c, d)", "c + d", None, {"UNKNOWN"}),
        ],
    },
    "reciprocal": {
        "call": "anp.reciprocal(c)",
        "points": [((), F(2), F(1, 2)), ((), F(-1, 3), F(-3))],
        "empty_undefined": False,
        "outside": [((), F(0))],
        "claims": [
            ("1", "anp.reciprocal(c) * c", "c_nonzero", {"PROVED"}),
            ("c", "anp.reciprocal(anp.reciprocal(c))", "c_nonzero", {"PROVED"}),
            ("anp.reciprocal(c)", "anp.reciprocal(c) + 0", None, {"UNKNOWN"}),
        ],
    },
    "negative": {
        "call": "anp.negative(c)",
        "points": [((), F(2), F(-2)), ((), F(-1, 3), F(1, 3))],
        "empty_undefined": False,
        "claims": [
            ("0 - c", "anp.negative(c)", None, {"PROVED"}),
            ("c", "anp.negative(anp.negative(c))", None, {"PROVED"}),
            ("0 - anp.sum(x)", "anp.sum(anp.negative(x))", None, {"PROVED"}),
            ("anp.negative(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "positive": {
        "call": "anp.positive(c)",
        "points": [((), F(2), F(2)), ((), F(-1, 3), F(-1, 3))],
        "empty_undefined": False,
        "claims": [
            ("c", "anp.positive(c)", None, {"PROVED"}),
            ("anp.sum(x)", "anp.sum(anp.positive(x))", None, {"PROVED"}),
            ("anp.positive(c)", "0 - c", None, {"UNKNOWN"}),
        ],
    },
    "heaviside": {
        "call": "anp.heaviside(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(-1), F(1, 2)), F(0)),
            ((), (F(0), F(1, 2)), F(1, 2)),
            ((), (F(2), F(1, 2)), F(1)),
            ((), (F(0), F(1)), F(1)),
        ],
        "empty_undefined": False,
        "claims": [
            (
                "1",
                "anp.heaviside(c, d) + anp.heaviside(0 - c, d)",
                "c_nonzero",
                {"PROVED"},
            ),
            ("anp.heaviside(c, d)", "d", None, {"UNKNOWN"}),
        ],
    },
    # On reals -0 = 0, so the sign of a zero second argument is +.
    "copysign": {
        "call": "anp.copysign(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(3), F(-1)), F(-3)),
            ((), (F(-3), F(2)), F(3)),
            ((), (F(-2), F(0)), F(2)),
            ((), (F(1, 2), F(-1, 2)), F(-1, 2)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.abs(c)", "anp.abs(anp.copysign(c, d))", None, {"PROVED"}),
            ("c", "anp.copysign(c, c)", None, {"PROVED"}),
            ("anp.copysign(c, d)", "c", None, {"UNKNOWN"}),
        ],
    },
    "fmax": {
        "call": "anp.fmax(c, d)",
        "scalars": 2,
        "points": [((), (F(1, 2), F(3, 2)), F(3, 2)), ((), (F(-1), F(-2)), F(-1))],
        "empty_undefined": False,
        "claims": [
            ("anp.maximum(c, d)", "anp.fmax(c, d)", None, {"PROVED"}),
            ("anp.fmax(c, d)", "c", None, {"UNKNOWN"}),
        ],
    },
    "fmin": {
        "call": "anp.fmin(c, d)",
        "scalars": 2,
        "points": [((), (F(1, 2), F(3, 2)), F(1, 2)), ((), (F(-1), F(-2)), F(-2))],
        "empty_undefined": False,
        "claims": [
            ("anp.minimum(c, d)", "anp.fmin(c, d)", None, {"PROVED"}),
            ("anp.fmin(c, d)", "c", None, {"UNKNOWN"}),
        ],
    },
    # As in NumPy, a lower bound above the upper bound gives the upper bound.
    "clip": {
        "call": "anp.clip(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(5), F(0), F(1)), F(1)),
            ((), (F(-1), F(0), F(1)), F(0)),
            ((), (F(1, 2), F(0), F(1)), F(1, 2)),
            ((), (F(1), F(2), F(0)), F(0)),
        ],
        "empty_undefined": False,
        "claims": [
            ("c", "anp.clip(c, d, e)", "between", {"PROVED"}),
            (
                "anp.maximum(d, anp.minimum(c, e))",
                "anp.clip(c, d, e)",
                "ordered",
                {"PROVED"},
            ),
            ("anp.clip(c, d, e)", "c", None, {"UNKNOWN"}),
        ],
    },
    "trunc": {
        "call": "anp.trunc(c)",
        "points": [
            ((), F(3, 2), F(1)),
            ((), F(-3, 2), F(-1)),
            ((), F(2), F(2)),
            ((), F(-1, 2), F(0)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.floor(c)", "anp.trunc(c)", "nonnegative", {"PROVED"}),
            ("anp.ceil(c)", "anp.trunc(c)", "negative", {"PROVED"}),
            ("anp.trunc(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    # Floored remainder, with the sign of the divisor.
    "mod": {
        "call": "anp.mod(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(7), F(3)), F(1)),
            ((), (F(-7), F(3)), F(2)),
            ((), (F(7), F(-3)), F(-2)),
            ((), (F(5, 2), F(1)), F(1, 2)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(1), F(0)))],
        "claims": [
            ("anp.mod(c, d)", "anp.mod(c + d, d)", "d_nonzero", {"PROVED"}),
            ("anp.mod(c, d)", "c", "d_nonzero", {"UNKNOWN"}),
            ("anp.mod(c, d)", "anp.mod(c, d) + 0", None, {"UNKNOWN"}),
        ],
    },
    # Truncated remainder, with the sign of the dividend.
    "fmod": {
        "call": "anp.fmod(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(7), F(3)), F(1)),
            ((), (F(-7), F(3)), F(-1)),
            ((), (F(7), F(-3)), F(1)),
            ((), (F(5, 2), F(1)), F(1, 2)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(1), F(0)))],
        "claims": [
            ("anp.fmod(c, d)", "c - anp.trunc(c / d) * d", "d_nonzero", {"PROVED"}),
            ("anp.fmod(c, d)", "anp.mod(c, d)", "d_nonzero", {"UNKNOWN"}),
            ("anp.fmod(c, d)", "anp.fmod(c, d) + 0", None, {"UNKNOWN"}),
        ],
    },
    "dot": {
        "call": "anp.dot(x, x)",
        "points": [
            ((F(1), F(2), F(6)), F(0), F(41)),
            ((F(1, 2), F(1, 3)), F(0), F(13, 36)),
            ((), F(0), F(0)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.sum(x * x)", "anp.dot(x, x)", None, {"PROVED"}),
            ("c * anp.dot(x, x)", "anp.dot(x, c * x)", None, {"PROVED"}),
            ("anp.dot(x, x)", "anp.sum(x)", None, {"UNKNOWN"}),
        ],
    },
    "var": {
        "call": "anp.var(x)",
        "points": [
            ((F(1), F(2), F(6)), F(0), F(14, 3)),
            ((F(1, 2), F(1, 3)), F(0), F(1, 144)),
            ((F(-4),), F(0), F(0)),
        ],
        "empty_undefined": True,
        "claims": [
            ("anp.var(x)", "anp.var(x + c)", "nonempty", {"PROVED"}),
            (
                "anp.var(x)",
                "anp.mean(x * x) - anp.mean(x) * anp.mean(x)",
                "nonempty",
                {"PROVED"},
            ),
            ("anp.var(x)", "anp.mean(x * x)", "nonempty", {"UNKNOWN"}),
            ("anp.var(x)", "anp.var(x + c)", None, {"UNKNOWN"}),
        ],
    },
    "std": {
        "call": "anp.std(x)",
        "points": [
            ((F(1), F(2), F(6)), F(0), sp.sqrt(sp.Rational(14, 3))),
            ((F(1, 2), F(1, 3)), F(0), sp.Rational(1, 12)),
            ((F(-4),), F(0), 0),
        ],
        "empty_undefined": True,
        "claims": [
            ("anp.std(x)", "anp.sqrt(anp.var(x))", "nonempty", {"PROVED"}),
            ("anp.std(x)", "anp.std(x + c)", "nonempty", {"PROVED"}),
            ("anp.std(x)", "anp.var(x)", "nonempty", {"UNKNOWN"}),
        ],
    },
}

GUARDS = {
    "nonempty": "anp.size(x) > 0",
    "nonempty_positive": "(anp.size(x) > 0) & (c > 0)",
    "above_minus_one": "c > -1",
    "at_least_one": "c >= 1",
    "inside_unit": "(c > -1) & (c < 1)",
    "nonnegative": "c >= 0",
    "negative": "c < 0",
    "c_nonzero": "c != 0",
    "d_nonzero": "d != 0",
    "ordered": "d <= e",
    "between": "(d <= c) & (c <= e)",
}
INPUTS = (Var("x", Vector("n")), Var("c", REAL))
SCALARS = (Var("c", REAL), Var("d", REAL), Var("e", REAL))


def _inputs(spec):
    return INPUTS[:1] + SCALARS[: spec.get("scalars", 1)]


def _scalars(spec, value):
    values = value if isinstance(value, tuple) else (value,)
    count = spec.get("scalars", 1)
    return values + (F(0),) * (count - len(values))


# AXIOM_OPS=a,b restricts the checks to those functions (the build queue's judge).
REQUESTED = {n for n in os.getenv("AXIOM_OPS", "").split(",") if n}


def _registered(name):
    return ops.composite_named(name) or ops.get(name)


def _active():
    """Reference entries whose function is written, restricted to AXIOM_OPS if set."""
    return [
        n
        for n in REDUCTIONS
        if _registered(n) is not None and (not REQUESTED or n in REQUESTED)
    ]


def _function(name, body, inputs=INPUTS):
    """A Python function of the inputs with this body, with readable source."""
    source = f"def {name}({', '.join(v.name for v in inputs)}):\n    return {body}\n"
    path = f"<axiom-reduction-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    scope = {"ax": ax, "anp": anp}
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope[name]


def _implementation(name, body, inputs=INPUTS):
    """An @ax.implements function of the inputs with this body, and its spec."""
    names = [v.name for v in inputs]
    typed = ", ".join(['x: ax.Vector["n"]'] + [f"{n}: ax.Real" for n in names[1:]])
    source = f"""
@ax.spec
def {name}_spec({typed}):
    return {body}

@ax.implements({name}_spec)
def {name}({", ".join(names)}):
    return {body}
"""
    path = f"<axiom-reduction-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    scope = {"ax": ax, "anp": anp}
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope[name]


class Registry(unittest.TestCase):
    def test_setup_fetches_vector_proof_modules(self):
        # LIBRARY.md's setup command must fetch what vector proofs import.
        from pathlib import Path

        from axiom.backends.lean import imports_for

        text = (Path(__file__).parents[1] / "LIBRARY.md").read_text(encoding="utf-8")
        command = text[text.index("lake exe cache get") :].split("```")[0].split()
        for line in imports_for(INPUTS).splitlines():
            module = line.removeprefix("import ")
            if module.startswith("Mathlib.") and module != "Mathlib.Basic.Real.Basic":
                self.assertIn(module, command)

    def test_every_composite_has_a_reference(self):
        self.assertLessEqual(set(ops.composite_names()), set(REDUCTIONS))
        for name in ops.composite_names():
            self.assertIs(getattr(anp, name), ops.composite_named(name))

    def test_requested_functions_are_checked(self):
        # A requested entry is never skipped: its function must exist.
        for name in REQUESTED & set(REDUCTIONS):
            self.assertIsNotNone(_registered(name), f"{name} is not registered")


class Layers(unittest.TestCase):
    def test_exact_values(self):
        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            inputs = _inputs(spec)
            f = _function(f"{name}_exact", spec["call"], inputs)
            traced = capture(f, inputs)
            read = from_source(f, inputs)
            for vector, scalar, value in spec["points"]:
                args = (vector, *_scalars(spec, scalar))
                self.assertEqual(sp.simplify(f(*args) - value), 0)
                for program in (traced, read):
                    got = exact_evaluate(program.body, dict(zip(inputs, args)))
                    self.assertEqual(sp.simplify(got - value), 0)
            outside = [(vector, s) for vector, s in spec.get("outside", [])]
            if spec["empty_undefined"]:
                outside.append(((), F(0)))
            for vector, scalar in outside:
                args = (vector, *_scalars(spec, scalar))
                for program in (traced, read):
                    with self.assertRaises(DomainError, msg=(name, args)):
                        exact_evaluate(program.body, dict(zip(inputs, args)))

    def test_numpy_agrees(self):
        import numpy as np

        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            f = _function(f"{name}_numpy", spec["call"], _inputs(spec))
            for vector, scalar, value in spec["points"]:
                scalars = (float(v) for v in _scalars(spec, scalar))
                got = f(np.array([float(v) for v in vector]), *scalars)
                self.assertAlmostEqual(float(got), float(sp.N(value, 30)), places=12)


@unittest.skipUnless(find_spec("jax") and find_spec("numpy"), "requires JAX")
class Execution(unittest.TestCase):
    def test_kernels_and_validity(self):
        import numpy as np

        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            kernel = ax.jit(_implementation(f"{name}_jit", spec["call"], _inputs(spec)))
            for vector, scalar, value in spec["points"]:
                scalars = (np.float64(v) for v in _scalars(spec, scalar))
                args = (np.array([float(v) for v in vector]), *scalars)
                expected = float(sp.N(value, 30))
                self.assertAlmostEqual(float(kernel(*args)), expected, places=5)
                valid, got = kernel.checked(*args)
                self.assertTrue(bool(valid))
                self.assertAlmostEqual(float(got), expected, places=5)
            outside = spec.get("checked_outside", spec.get("outside", []))
            if spec["empty_undefined"]:
                outside = [*outside, ((), F(0))]
            for vector, scalar in outside:
                scalars = (np.float64(v) for v in _scalars(spec, scalar))
                args = (np.array([float(v) for v in vector]), *scalars)
                valid, _ = kernel.checked(*args)
                self.assertFalse(bool(valid), (name, vector, scalar))


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_claims(self):
        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            inputs = _inputs(spec)
            for k, (reference, implementation, guard, expected) in enumerate(
                spec["claims"]
            ):
                ref = from_source(
                    _function(f"{name}{k}_ref", reference, inputs), inputs
                )
                imp = capture(
                    _function(f"{name}{k}_imp", implementation, inputs), inputs
                )
                requires = (
                    None
                    if guard is None
                    else capture(
                        _function(f"{name}{k}_guard", GUARDS[guard], inputs), inputs
                    )
                )
                report = ax.verify(imp, against=ref, requires=requires)
                self.assertIn(report.status, expected, (name, k, report.diagnostics))


def _total_on_vectors(x, c):
    return anp.sum(anp.exp(x + c))


def _factored(x, c):
    return anp.exp(c) * anp.sum(anp.exp(x))


def _partial_on_vectors(x, c):
    return anp.sum(anp.log(x))


class SymbolicVectors(unittest.TestCase):
    """Total functions apply entrywise to vectors of any length n."""

    def test_layers(self):
        x, c = INPUTS
        point = {x: (F(0), F(1)), c: F(0)}
        for program in (
            capture(_total_on_vectors, INPUTS),
            from_source(_total_on_vectors, INPUTS),
        ):
            got = exact_evaluate(program.body, point)
            self.assertEqual(sp.simplify(got - (1 + sp.E)), 0)
        # A condition at each of n entries is not expressible yet.
        for read in (capture, from_source):
            with self.assertRaises(TypeError):
                read(_partial_on_vectors, INPUTS)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_proof(self):
        report = ax.verify(
            capture(_total_on_vectors, INPUTS), against=from_source(_factored, INPUTS)
        )
        self.assertEqual(report.status, "PROVED", report.diagnostics)
