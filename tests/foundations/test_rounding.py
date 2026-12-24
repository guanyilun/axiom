"""Check operation budgets, their Lean interpretation and observed errors separately."""

import os
import unittest
from dataclasses import replace
from fractions import Fraction
from importlib.util import find_spec

from axiom.core import REAL, Var
from axiom.frontends.tracing import capture
from axiom.numerical import ScalarPolicy, lower
from axiom.tools.error_bounds import Inconclusive, analyze
from examples.fit_execution import execution_model
from examples.weighted_fit import verify_budget, weighted_fit

DATA = ((1, 2), (3, 5), (1, 1))


class Rounding(unittest.TestCase):
    def setUp(self):
        self.plan = lower(weighted_fit(), ScalarPolicy(), n=2)

    def test_closed_form(self):
        for dtype, bits in (("float32", 24), ("float64", 53)):
            plan = lower(weighted_fit(), ScalarPolicy(dtype), n=2)
            u = Fraction(1, 2**bits)
            estimate = analyze(plan, *DATA)
            (q,) = estimate.divisions
            factor = (1 + u) ** 3 - 1
            ea, eb = 5 * factor, 13 * factor
            ed = u * (13 + eb) / (5 - ea)
            self.assertEqual(q.denominator.error, ea)
            self.assertEqual(q.numerator.error, eb)
            self.assertEqual(q.division_error, ed)
            self.assertEqual(estimate.result.exact, Fraction(13, 5))
            self.assertEqual(
                estimate.result.error, ed + (eb + Fraction(13, 5) * ea) / (5 - ea)
            )

    def test_cancellation(self):
        # The numerator cancels exactly. A relative error on its sum would vanish.
        estimate = analyze(self.plan, (1, 1), (1, -1), (1, 1))
        self.assertEqual(estimate.result.exact, 0)
        self.assertGreater(estimate.result.error, 0)
        # Positive exact curvature but no robust sign at this precision.
        with self.assertRaisesRegex(Inconclusive, "comparison"):
            analyze(self.plan, (1, 1), (1, 1), (1, -1 + 2**-24))
        with self.assertRaisesRegex(Inconclusive, "denominator"):
            p = capture(lambda x: 1 / (x * x - 1), (Var("x", REAL),))
            analyze(lower(p, ScalarPolicy()), 1)

    def test_literal_and_input_conversion(self):
        p = capture(lambda: Fraction(1, 10), ())
        report = analyze(lower(p, ScalarPolicy()))
        self.assertEqual(report.result.exact, Fraction(1, 10))
        self.assertEqual(
            report.result.error, abs(Fraction(13421773, 134217728) - Fraction(1, 10))
        )
        with self.assertRaisesRegex(ValueError, "represented"):
            analyze(self.plan, (0.1, 2), *DATA[1:])
        with self.assertRaises(ValueError):
            analyze(self.plan, (1,), *DATA[1:])

    def test_instructions_are_bound_to_source(self):
        stale = replace(self.plan, output=self.plan.output - 1)
        with self.assertRaises(ValueError):
            analyze(stale, *DATA)
        with self.assertRaises(ValueError):
            execution_model(stale)
        p = capture(lambda x: x**3, (Var("x", REAL),))
        with self.assertRaisesRegex(Inconclusive, "pow"):
            analyze(lower(p, ScalarPolicy()), 2)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_concrete_budget_replay(self):
        proof = verify_budget(self.plan, DATA)
        self.assertEqual(proof.status, "PROVED", proof.diagnostics[-900:])
        self.assertIn("Rounding.Dot u x x w", proof.source)
        self.assertIn("Rounding.Dot u w x x", proof.source)
        smaller = verify_budget(self.plan, DATA, Fraction(1, 10**8))
        self.assertEqual(smaller.status, "UNKNOWN")

    @unittest.skipUnless(find_spec("jax"), "optional JAX backend")
    def test_measured_error(self):
        import jax.numpy as jnp

        from axiom.backends.jax_program import build

        inputs = tuple(jnp.asarray(x, dtype=jnp.float32) for x in DATA)
        bound = analyze(self.plan, *inputs).result
        for jit in (False, True):
            valid, value = build(self.plan, jit=jit)(*inputs)
            self.assertTrue(valid)
            error = abs(Fraction(float(value)) - bound.exact)
            self.assertGreater(error, Fraction(1, 10**8))
            self.assertLessEqual(error, bound.error)
