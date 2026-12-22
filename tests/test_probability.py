from __future__ import annotations

import os
import unittest

import axiom as ax
from examples.unbiased import unbiased


@ax.theorem
def shift(a: ax.Real, x: ax.Random[ax.Real]):
    ax.assume(ax.expect(x) == 0)
    return ax.expect(a + x) == a


class Probability(unittest.TestCase):
    def test_random_denominator(self):
        @ax.theorem
        def ratio(x: ax.Random[ax.Real]):
            return ax.expect(1 / x) == 1

        self.assertEqual(ax.verify(ratio).status, "UNSUPPORTED")

    def test_pointwise_assumption(self):
        @ax.theorem
        def wrong(x: ax.Random[ax.Real]):
            ax.assume(x == 0)
            return ax.expect(x) == 0

        self.assertEqual(ax.verify(wrong).status, "UNSUPPORTED")

    def test_no_execution(self):
        with self.assertRaises(TypeError):
            ax.expect(1)
        with self.assertRaises(TypeError):
            ax.verify(shift, requires=lambda x: True)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class LeanProbability(unittest.TestCase):
    def test_unbiased(self):
        session = ax.Session()
        report = session.verify(unbiased)
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        self.assertIn("IsProbabilityMeasure μ", report.source)
        self.assertIn("Ω → Fin n → ℝ", report.source)
        self.assertIn("≠ 0", report.source)
        self.assertEqual(report.source.count("Integrable (fun ω"), 3)
        self.assertTrue(session.verify(unbiased).reused)

    def test_scalar(self):
        report = ax.verify(shift)
        self.assertEqual(report.status, "PROVED", report.diagnostics)

    def test_missing_mean(self):
        @ax.theorem
        def missing(a: ax.Real, x: ax.Random[ax.Real]):
            return ax.expect(a + x) == a

        self.assertEqual(ax.verify(missing).status, "UNKNOWN")

    def test_no_independence(self):
        @ax.theorem
        def product(x: ax.Random[ax.Real], y: ax.Random[ax.Real]):
            ax.assume(ax.expect(x) == 0)
            ax.assume(ax.expect(y) == 0)
            return ax.expect(x * y) == 0

        report = ax.verify(product)
        self.assertEqual(report.status, "UNKNOWN")
        self.assertIn("(x0 ω) * (x1 ω)", report.source)
