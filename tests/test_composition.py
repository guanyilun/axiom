import os
import unittest
from importlib.util import find_spec

import axiom as ax
from examples.least_squares import (
    fast_objective,
    fit,
    minimum,
    normal_equation,
    objective,
    positive,
)


@ax.spec
def identity(x: ax.Real):
    return x


def above_zero(x):
    return x > 0


@ax.implements(identity, requires=above_zero)
def guarded(x):
    return x


class Composition(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "optional NumPy")
    def test_concrete_calls(self):
        import numpy as np

        x, y, w = map(np.array, ([1, 2, 3], [2, 4, 6], [1, 1, 1]))
        self.assertEqual(objective(x, y, w, 2), 0)
        self.assertEqual(fast_objective(x, y, w, 2), 0)
        self.assertEqual(fit(x, y, w), 2)
        self.assertFalse(positive(0 * x, y, w))
        self.assertEqual(ax.sum(x[:0]), 0)

    def test_unsupported_calls(self):
        def plain(x):
            raise AssertionError("never run")

        @ax.implements(identity)
        def indirect(x):
            return plain(x)

        @ax.implements(identity)
        def recursive(x):
            return recursive(x)

        @ax.spec
        def first(x: ax.SymmetricMatrix[2]):
            return x[0, 0]

        @ax.spec
        def general(x: ax.Matrix[2, 2]):
            return x[0, 0]

        @ax.implements(general)
        def bad_shape(x):
            return first(x)

        @ax.implements(general)
        def wrong_rank(x):
            return guarded(x)

        for fn in (indirect, recursive, bad_shape, wrong_rank):
            self.assertEqual(ax.verify(fn).status, "UNSUPPORTED")


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class LeanComposition(unittest.TestCase):
    def test_arbitrary_length(self):
        session = ax.Session()
        report = session.verify(fast_objective)
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        self.assertEqual(report.dependencies, (("fused_inner", "PROVED"),))
        self.assertEqual(session.verify(minimum).status, "PROVED")
        result = session.verify(minimum.on(fit))
        self.assertTrue(result.reused)
        self.assertEqual(result.status, "PROVED", result.diagnostics)
        self.assertIn("Fin n → ℝ", result.source)
        self.assertIn(" ≤ ", result.source)
        self.assertEqual(result.obligations[-1].kind, "postcondition")
        # fit is new here, but fast_objective already proved fused_inner.
        self.assertFalse(result.steps[0].reused)
        self.assertTrue(result.steps[0].steps[0].reused)
        normal = session.verify(normal_equation.on(fit))
        self.assertEqual(normal.status, "PROVED", normal.diagnostics)
        self.assertTrue(normal.steps[0].reused)
        self.assertTrue(session.verify(fit).reused)

    def test_callee_guard_even_if_unused(self):
        @ax.implements(identity)
        def caller(x):
            _unused = guarded(x)
            return x

        report = ax.verify(caller)
        self.assertNotEqual(report.status, "PROVED")
        self.assertEqual(report.steps[0].status, "PROVED")
        self.assertEqual([g.kind for g in report.unsolved], ["precondition"])

    def test_recheck_dependency(self):
        @ax.implements(identity)
        def wrong(x):
            return x + 1

        @ax.implements(identity)
        def correct(x):
            return x

        helper = correct

        @ax.implements(identity)
        def caller(x):
            return helper(x)

        session = ax.Session()
        self.assertEqual(session.verify(caller).status, "PROVED")
        helper = wrong
        report = session.verify(caller)
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual(report.steps[0].status, "REFUTED")
        self.assertEqual(report.unsolved[0].kind, "dependency")
        self.assertEqual(report.steps[0].unsolved[0].kind, "equivalence")
        self.assertEqual(report.steps[0].counterexample, {"x": 1})

    def test_partial_expression(self):
        @ax.spec
        def inverse(x: ax.Real):
            return 1 / x

        @ax.implements(inverse)
        def unsafe(x):
            return 1 / x

        self.assertEqual(ax.verify(unsafe).status, "UNKNOWN")
