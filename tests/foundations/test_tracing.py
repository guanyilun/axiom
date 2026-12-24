"""Independent checks of native capture and source lowering."""

import os
import unittest
from fractions import Fraction

from axiom.backends.exact import DomainError, evaluate
from axiom.backends.lean import IMPORTS, definitions
from axiom.core import BOOL, REAL, Binary, Constant, Let, Var, Vector, obligations
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from axiom.program import Program


def strict_square(x):
    _discarded = 1 / x
    y = x * x
    return y + y


def arithmetic(x, y):
    x = 2 - x
    return (3 + -(x**2)) / (y * 2)


def shared(x):
    y = 1 / x
    return y + y


def repeated(x):
    return 1 / x + 1 / x


class Capture(unittest.TestCase):
    def setUp(self):
        self.x, self.y = Var("x", REAL), Var("x", REAL)

    def test_program_scope(self):
        x, y = self.x, self.y
        self.assertEqual(Program((x, y), x).inputs, (x, y))
        with self.assertRaises(ValueError):
            Program((x,), y)
        with self.assertRaises(TypeError):
            Program([x], x)
        with self.assertRaises(ValueError):
            capture(lambda a, b: a, (x, x))
        with self.assertRaises(TypeError):
            capture(lambda a: a, (Var("a", Vector(2)),))

    def test_discarded_operation(self):
        x = self.x
        for frontend in (capture, from_source):
            p = frontend(strict_square, (x,))
            self.assertEqual(obligations(p.body), (Binary("ne", x, Constant(0)),))
            self.assertEqual(evaluate(p.body, {x: -3}), 18)
            with self.assertRaises(DomainError):
                evaluate(p.body, {x: 0})

    def test_reuse_and_duplicate_operations(self):
        x = self.x
        one = capture(shared, (x,)).body
        two = capture(repeated, (x,)).body
        self.assertIsInstance(one, Let)
        self.assertEqual(one.body.value, Binary("add", one.var, one.var))
        self.assertEqual(len(obligations(one)), 1)
        self.assertEqual(len(obligations(two)), 2)
        self.assertEqual(two.body.body.value, Binary("add", two.var, two.body.var))
        for expr in (one, two):
            self.assertEqual(evaluate(expr, {x: 3}), Fraction(2, 3))

    def test_arithmetic(self):
        x, y = self.x, self.y
        for frontend in (capture, from_source):
            p = frontend(arithmetic, (x, y))
            for a in (0, 4, Fraction(1, 3)):
                b = Fraction(-2, 3)
                self.assertEqual(
                    evaluate(p.body, {x: a, y: b}), (3 - (2 - a) ** 2) / (2 * b)
                )
            with self.assertRaises(DomainError):
                evaluate(p.body, {x: 1, y: 0})

    def test_comparisons(self):
        x = self.x
        for fn in (
            lambda t: t == 1,
            lambda t: t != 1,
            lambda t: t < 1,
            lambda t: t <= 1,
            lambda t: t > 1,
            lambda t: 1 <= t,
        ):
            p = capture(fn, (x,))
            self.assertIs(p.body.sort, BOOL)
            for n in (0, 1, 2):
                self.assertIs(evaluate(p.body, {x: n}), fn(n))

    def test_specialization(self):
        calls = []
        scale = 0.1

        def fn(x):
            calls.append(1)
            return scale * x

        with self.assertRaises(ValueError):
            from_source(fn, (self.x,))
        self.assertEqual(calls, [])
        first = capture(fn, (self.x,))
        scale = Fraction(1, 10)
        second = capture(fn, (self.x,))
        self.assertEqual(evaluate(first.body, {self.x: 1}), Fraction.from_float(0.1))
        self.assertEqual(evaluate(second.body, {self.x: 1}), Fraction(1, 10))
        self.assertEqual(calls, [1, 1])

    def test_reject_dynamic_python(self):
        for fn in (
            lambda x: x if x > 0 else -x,
            float,
            int,
            abs,
            lambda x: x**-1,
            lambda x: x**x,
            lambda x: (x, x),
            lambda x: x + True,
        ):
            with self.subTest(fn=fn), self.assertRaises(TypeError):
                capture(fn, (self.x,))

    def test_trace_lifetime(self):
        leaked = []

        def outer(x):
            leaked.append(x)
            with self.assertRaises(TypeError):
                capture(lambda y: y + x, (self.y,))
            with self.assertRaises(TypeError):
                capture(lambda y: x + 1, (self.y,))
            return x + 2

        p = capture(outer, (self.x,))
        self.assertEqual(evaluate(p.body, {self.x: 1}), 3)
        with self.assertRaises(TypeError):
            _ = leaked[0] + 1
        with self.assertRaises(TypeError):
            capture(lambda y: leaked[0], (self.y,))

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_independent_statement(self):
        source = IMPORTS
        for name, frontend in (("Native", capture), ("Parsed", from_source)):
            p = frontend(strict_square, (self.x,))
            source += f"namespace {name}\n{definitions(p.body, p.inputs)}end {name}\n"
        report = run_lean(
            source
            + """
theorem agreement (x : ℝ) :
    (Native.defined x ↔ x ≠ 0) ∧ (Parsed.defined x ↔ x ≠ 0) ∧
    (x ≠ 0 → Native.result x = x*x + x*x ∧ Parsed.result x = x*x + x*x) := by
  exact ⟨Iff.rfl, Iff.rfl, fun _ => ⟨rfl, rfl⟩⟩
#print axioms agreement
""",
            "agreement",
        )
        self.assertEqual(report.status, "PROVED", report.diagnostics)
