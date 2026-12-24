"""Cross-check the first consumers of the mathematical IR."""

import os
import random
import unittest
from fractions import Fraction

import axiom as ax
from axiom.backends.exact import DomainError, evaluate
from axiom.backends.lean import render
from axiom.core import REAL, Binary, Constant, Let, Var, Vector, obligations
from axiom.frontends.python import lower, lower_with_spans
from axiom.lean import run_lean
from axiom.transforms import simplify


def discard(x):
    _unused = x / x
    return 1


@ax.spec
def normalize(x: ax.Real):
    return x / x


def positive(x):
    return x > 0


@ax.implements(normalize, requires=positive)
def unit(x):
    return 1


def equals_one(x, result):
    return result == 1


def shifted(x, y):
    x = x + y
    x = x**2
    return (x - 1) / y


def duplicate(x):
    return x / x + x / x


def opaque(x):
    return abs(x)


def comparison(x):
    return -x > 0.1


class Scalars(unittest.TestCase):
    def setUp(self):
        self.x = Var("same", REAL)
        self.y = Var("same", REAL)

    def test_strict_evaluation_and_domain(self):
        x = self.x
        unused = lower(discard, (x,))
        self.assertIsInstance(unused, Let)
        ratio = lower(normalize, (x,))
        for e in (unused, ratio, simplify(ratio)):
            self.assertEqual(obligations(e), (Binary("ne", x, Constant(0)),))
            self.assertEqual(evaluate(e, {x: 3}), 1)
            with self.assertRaises(DomainError):
                evaluate(e, {x: 0})

    def test_shadowing(self):
        x, y = self.x, self.y
        e = lower(shifted, (x, y))
        rng = random.Random(4511)
        for _ in range(100):
            a, b = (Fraction(rng.randint(-20, 20), rng.randint(1, 8)) for _ in range(2))
            if b:
                self.assertEqual(evaluate(e, {x: a, y: b}), ((a + b) ** 2 - 1) / b)
            else:
                with self.assertRaises(DomainError):
                    evaluate(e, {x: a, y: b})
        with self.assertRaises(ValueError):
            evaluate(e, {x: 1})
        with self.assertRaises(TypeError):
            evaluate(e, {x: 0.1, y: 1})

    def test_source_occurrences(self):
        source = lower_with_spans(duplicate, (self.x,))
        spans = dict(source.spans)
        self.assertEqual(len(spans), 7)
        self.assertNotEqual(spans[(0,)], spans[(1,)])
        self.assertEqual(len(obligations(source.expr)), 2)

    def test_literal_and_predicate(self):
        e = lower(comparison, (self.x,))
        self.assertTrue(evaluate(e, {self.x: -1}))
        self.assertFalse(evaluate(e, {self.x: -Fraction.from_float(0.1)}))

    def test_rejections(self):
        with self.assertRaises(ValueError):
            lower(opaque, (self.x,))
        with self.assertRaises(ValueError):
            lower(shifted, (self.x, self.x))
        with self.assertRaises(TypeError):
            lower(normalize, (Var("v", Vector(2)),))
        with self.assertRaises(ValueError):
            render(lower(discard, (self.x,)), (self.y,))
        with self.assertRaises(ValueError):
            render(self.x, (self.x, self.x))


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class ScalarLean(unittest.TestCase):
    def test_domain_and_value(self):
        x = Var("invalid Lean name", REAL)
        for e in [lower(discard, (x,)), simplify(lower(normalize, (x,)))]:
            source = render(e, (x,))
            self.assertNotIn(x.name, source)
            proof = run_lean(
                source
                + """
theorem fixture : ∀ x : ℝ, (defined x ↔ x ≠ 0) ∧ result x = 1 := by
  intro x
  exact ⟨Iff.rfl, rfl⟩
#print axioms fixture
""",
                "fixture",
            )
            self.assertEqual(proof.status, "PROVED", proof.diagnostics)

    def test_missing_domain_rejected(self):
        x = Var("x", REAL)
        source = render(lower(discard, (x,)), (x,))
        corrupted = source.replace("(x0 ≠ (0 : ℝ))", "True")
        self.assertNotEqual(corrupted, source)
        report = run_lean(
            corrupted
            + """
theorem fixture : ∀ x : ℝ, defined x ↔ x ≠ 0 := by
  intro x
  exact Iff.rfl
#print axioms fixture
""",
            "fixture",
        )
        self.assertEqual(report.status, "UNKNOWN")

    def test_guarded_transfer(self):
        claim = ax.Theorem(spec=normalize, requires=positive, ensures=equals_one)
        report = ax.verify(claim.on(unit))
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        self.assertTrue(report.composition_checked)
        replay = run_lean(
            report.source
            + """
theorem replay (x : ℝ) (h : 0 < x) :
    Implementation.defined x ∧ Implementation.result x = 1 := by
  have proof := certified x h
  exact ⟨proof.1, proof.2.2⟩
#print axioms replay
""",
            "replay",
        )
        self.assertEqual(replay.status, "PROVED", replay.diagnostics)
        corrupted = report.source.replace(
            ":= (1 : ℝ)\n\nend Implementation", ":= (2 : ℝ)\n\nend Implementation"
        )
        self.assertNotEqual(corrupted, report.source)
        self.assertEqual(run_lean(corrupted, "certified").status, "UNKNOWN")
