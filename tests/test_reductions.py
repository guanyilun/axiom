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

# name -> the call as source text over a vector x and a real c, points
# (x, c, exact value), whether the empty vector is undefined, and claims. A
# claim is (reference body, implementation body, guard or None, expected
# status set). The reference is read from source, the implementation and the
# guard are traced, and Lean checks them for every vector length n.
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
}
INPUTS = (Var("x", Vector("n")), Var("c", REAL))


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


def _function(name, body):
    """A Python function of x and c with this body, with readable source."""
    source = f"def {name}(x, c):\n    return {body}\n"
    path = f"<axiom-reduction-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    scope = {"ax": ax, "anp": anp}
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope[name]


def _implementation(name, body):
    """An @ax.implements function of x and c with this body, and its spec."""
    source = f"""
@ax.spec
def {name}_spec(x: ax.Vector["n"], c: ax.Real):
    return {body}

@ax.implements({name}_spec)
def {name}(x, c):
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
        x, c = INPUTS
        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            f = _function(f"{name}_exact", spec["call"])
            traced = capture(f, INPUTS)
            read = from_source(f, INPUTS)
            for vector, scalar, value in spec["points"]:
                self.assertEqual(sp.simplify(f(vector, scalar) - value), 0)
                for program in (traced, read):
                    got = exact_evaluate(program.body, {x: vector, c: scalar})
                    self.assertEqual(sp.simplify(got - value), 0)
            if spec["empty_undefined"]:
                for program in (traced, read):
                    with self.assertRaises(DomainError):
                        exact_evaluate(program.body, {x: (), c: F(0)})

    def test_numpy_agrees(self):
        import numpy as np

        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            f = _function(f"{name}_numpy", spec["call"])
            for vector, scalar, value in spec["points"]:
                got = f(np.array([float(v) for v in vector]), float(scalar))
                self.assertAlmostEqual(float(got), float(sp.N(value, 30)), places=12)


@unittest.skipUnless(find_spec("jax") and find_spec("numpy"), "requires JAX")
class Execution(unittest.TestCase):
    def test_kernels_and_validity(self):
        import numpy as np

        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            kernel = ax.jit(_implementation(f"{name}_jit", spec["call"]))
            for vector, scalar, value in spec["points"]:
                args = (np.array([float(v) for v in vector]), np.float64(scalar))
                expected = float(sp.N(value, 30))
                self.assertAlmostEqual(float(kernel(*args)), expected, places=5)
                valid, got = kernel.checked(*args)
                self.assertTrue(bool(valid))
                self.assertAlmostEqual(float(got), expected, places=5)
            if spec["empty_undefined"]:
                valid, _ = kernel.checked(np.zeros(0), np.float64(0))
                self.assertFalse(bool(valid))


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_claims(self):
        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            for k, (reference, implementation, guard, expected) in enumerate(
                spec["claims"]
            ):
                ref = from_source(_function(f"{name}{k}_ref", reference), INPUTS)
                imp = capture(_function(f"{name}{k}_imp", implementation), INPUTS)
                requires = (
                    None
                    if guard is None
                    else capture(_function(f"{name}{k}_guard", GUARDS[guard]), INPUTS)
                )
                report = ax.verify(imp, against=ref, requires=requires)
                self.assertIn(report.status, expected, (name, k, report.diagnostics))
