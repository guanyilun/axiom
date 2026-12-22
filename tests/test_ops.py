"""Every registered elementwise function behaves the same in every layer.

SPECS is the reference for each function: points inside and outside its
domain with exact values, and Lean claims with their expected outcomes. The
checks below are generic, so a new function needs only its entry here.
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
from axiom.core import REAL, Index, Matrix, Unary, Var, Vector, obligations
from axiom.equivalence import _compile
from axiom.frontends.tracing import capture

# name -> points inside the domain with exact values, points outside it, and
# Lean claims. A claim is (spec body, implementation body, guard or None,
# expected status set). Bodies use x and y; the guard is a comparison.
SPECS = {
    "sqrt": {
        "inside": [
            (Fraction(9, 4), sp.Rational(3, 2)),
            (Fraction(2), sp.sqrt(2)),
            (0, 0),
        ],
        "outside": [Fraction(-1, 3)],
        "claims": [
            ("x", "anp.sqrt(x) * anp.sqrt(x)", "x >= 0", {"PROVED"}),
            ("anp.sqrt(x * x + y * y)", "anp.sqrt(y * y + x * x)", None, {"PROVED"}),
            ("x", "anp.sqrt(x) * anp.sqrt(x)", None, {"UNKNOWN", "REFUTED"}),
            ("x", "anp.sqrt(x)", "x >= 0", {"UNKNOWN", "REFUTED"}),
            # Proves only if the definedness condition is missing.
            ("anp.sqrt(x)", "anp.sqrt(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "abs": {
        "inside": [(Fraction(-3, 2), sp.Rational(3, 2)), (0, 0), (Fraction(2), 2)],
        "outside": [],
        "claims": [
            ("anp.abs(x * y)", "anp.abs(x) * anp.abs(y)", None, {"PROVED"}),
            ("x * x", "anp.abs(x) * anp.abs(x)", None, {"PROVED"}),
            ("x", "anp.abs(x)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "exp": {
        "inside": [
            (0, 1),
            (Fraction(1), sp.E),
            (Fraction(-1, 2), sp.exp(sp.Rational(-1, 2))),
        ],
        "outside": [],
        "claims": [
            ("anp.exp(x + y)", "anp.exp(x) * anp.exp(y)", None, {"PROVED"}),
            ("x + 1", "anp.exp(x)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "log": {
        "inside": [
            (Fraction(1), 0),
            (Fraction(2), sp.log(2)),
            (Fraction(1, 3), -sp.log(3)),
        ],
        "outside": [Fraction(0), Fraction(-1, 2)],
        "claims": [
            ("anp.log(x * x)", "anp.log(x) + anp.log(x)", "x > 0", {"PROVED"}),
            ("x - 1", "anp.log(x)", "x > 0", {"UNKNOWN", "REFUTED"}),
            # Lean's log is total, so this proves only if the domain is missing.
            ("anp.log(x)", "anp.log(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "sin": {
        "inside": [
            (0, 0),
            (Fraction(1), sp.sin(1)),
            (Fraction(-1, 2), -sp.sin(sp.Rational(1, 2))),
        ],
        "outside": [],
        "claims": [
            (
                "1",
                "anp.sin(x) * anp.sin(x) + anp.cos(x) * anp.cos(x)",
                None,
                {"PROVED"},
            ),
            (
                "anp.sin(x + y)",
                "anp.sin(x) * anp.cos(y) + anp.cos(x) * anp.sin(y)",
                None,
                {"PROVED"},
            ),
            ("x", "anp.sin(x)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "cos": {
        "inside": [
            (0, 1),
            (Fraction(1), sp.cos(1)),
            (Fraction(-1, 2), sp.cos(sp.Rational(1, 2))),
        ],
        "outside": [],
        "claims": [
            (
                "anp.cos(x + y)",
                "anp.cos(x) * anp.cos(y) - anp.sin(x) * anp.sin(y)",
                None,
                {"PROVED"},
            ),
            ("anp.cos(x)", "anp.cos(0 - x)", None, {"PROVED"}),
            ("anp.sin(x)", "anp.sin(0 - x)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
}


def _claim(name, spec_body, impl_body, guard):
    """Build an @ax.spec and @ax.implements pair from source text."""
    scope = {"ax": ax, "anp": anp}
    source = f"""
@ax.spec
def {name}_spec(x: ax.Real, y: ax.Real):
    return {spec_body}
"""
    if guard is not None:
        source += f"""
def {name}_guard(x, y):
    return {guard}
"""
    requires = f"requires={name}_guard" if guard else ""
    source += f"""
@ax.implements({name}_spec, {requires})
def {name}_impl(x, y):
    return {impl_body}
"""
    # Axiom reads source through inspect, which also finds it in linecache.
    path = f"<axiom-claim-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope[f"{name}_impl"]


class Registry(unittest.TestCase):
    def test_every_function_has_a_reference(self):
        self.assertEqual(set(ops.names()), set(SPECS))
        for name in ops.names():
            self.assertIs(getattr(anp, name), ops.get(name))


class Layers(unittest.TestCase):
    def test_core_sorts_and_domains(self):
        for name in ops.names():
            fn = ops.get(name)
            for sort in (REAL, Vector(2), Matrix(2, 2)):
                x = Var("x", sort)
                node = Unary(name, x)
                self.assertEqual(node.sort, sort)
                entries = (
                    (x,)
                    if sort is REAL
                    else tuple(Index(x, i) for i in range(2))
                    if isinstance(sort, Vector)
                    else tuple(Index(x, (i, j)) for i in range(2) for j in range(2))
                )
                expected = tuple(c for c in map(fn.domain, entries) if c is not None)
                self.assertEqual(obligations(node), expected)
            with self.assertRaises(TypeError):
                Unary(name, Var("n", Vector("n")))

    def test_exact_values(self):
        for name, spec in SPECS.items():
            fn = ops.get(name)
            x = Var("x", REAL)
            program = capture(lambda t, fn=fn: fn(t), (x,))
            for point, value in spec["inside"]:
                self.assertEqual(sp.simplify(sp.sympify(fn(point)) - value), 0)
                got = exact_evaluate(program.body, {x: point})
                self.assertEqual(sp.simplify(sp.sympify(got) - value), 0)
            for point in spec["outside"]:
                with self.assertRaises(ops.OutsideDomain):
                    fn(point)
                with self.assertRaises(DomainError):
                    exact_evaluate(program.body, {x: point})

    def test_source_text(self):
        for name in SPECS:
            fn = ops.get(name)
            impl = _claim(name, "x", f"anp.{name}(x)", None)
            tasks = {}
            _compile(impl, impl.__axiom_impl__, (), tasks, set())
            text = " ".join(tasks[impl].goals)
            self.assertIn(f"({fn.lean} x0)", text)
            condition = fn.domain_text("x0")
            if condition is not None:
                self.assertIn(condition, tasks[impl].goals)


@unittest.skipUnless(find_spec("jax") and find_spec("numpy"), "requires JAX")
class Execution(unittest.TestCase):
    def test_kernels_and_validity(self):
        import numpy as np

        for name, spec in SPECS.items():
            impl = _claim(name, f"anp.{name}(x)", f"anp.{name}(x)", None)
            kernel = ax.jit(impl)
            for point, value in spec["inside"]:
                args = (np.float64(float(point)), np.float64(0))
                expected = float(sp.N(value, 30))
                self.assertAlmostEqual(float(kernel(*args)), expected, places=5)
                valid, got = kernel.checked(*args)
                self.assertTrue(bool(valid))
                self.assertAlmostEqual(float(got), expected, places=5)
                report = ax.check_numerics(impl, float(point), 0.0, rtol=1e-12)
                self.assertEqual(report.status, "PASSED", report)
            for point in spec["outside"]:
                valid, _ = kernel.checked(np.float32(float(point)), np.float32(0))
                self.assertFalse(bool(valid))


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_claims(self):
        for name, spec in SPECS.items():
            for k, (spec_body, impl_body, guard, expected) in enumerate(spec["claims"]):
                impl = _claim(f"{name}{k}", spec_body, impl_body, guard)
                report = ax.verify(impl)
                self.assertIn(report.status, expected, (name, k, report.diagnostics))
