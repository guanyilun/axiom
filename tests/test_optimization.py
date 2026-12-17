import os
import unittest
from importlib.util import find_spec

import axiom as ax


@ax.spec
def ratio(x: ax.Real):
    return x / x


def nonzero(x):
    return x != 0


@ax.implements(ratio, requires=nonzero)
def cancel(x):
    return 1


@ax.spec
def offset(a: ax.Real, b: ax.Real):
    return a + b / b


def valid(a, b):
    return b != 0


def unrelated(a, b):
    return a != 0


@ax.implements(offset, requires=valid)
def guarded(a, b):
    return a + b / b


@ax.implements(offset, requires=unrelated)
def missing(a, b):
    return a + b / b


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Conditions(unittest.TestCase):
    def test_conditional(self):
        rule = ax.register_rewrite(cancel)
        chosen = ax.plan(guarded, rules=(rule,))
        self.assertEqual(chosen.rules, ("cancel",))
        self.assertEqual(ax.plan(missing, rules=(rule,)).rules, ())
        report = chosen.verify()
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        equality = next(x for x in report.obligations if x.kind == "equivalence")
        self.assertEqual(chosen.applications[0].premises, equality.facts)
        self.assertEqual(equality.applicable_theorems((rule,)), ("cancel",))
        self.assertFalse(report.unsolved)

    def test_definedness(self):
        report = ax.verify(missing)
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual(len(report.unsolved), 1)
        (goal,) = report.unsolved
        self.assertEqual(goal.kind, "definedness")
        self.assertEqual(goal.expression, "x1 ≠ 0")
        self.assertIn("x0 ≠", goal.assumptions[0])
        self.assertEqual(report.obligations[-1].status, "PROVED")


class Validation(unittest.TestCase):
    def test_invalid_workload(self):
        for options in (
            {"cases": []},
            {"cases": [(1.0, 2.0)], "repeats": 0},
            {"cases": [(1.0, 2.0)], "max_candidates": 0},
        ):
            with self.assertRaises(ValueError):
                ax.optimize(guarded, **options)


@unittest.skipUnless(
    os.getenv("AXIOM_LEAN") and find_spec("jax"), "requires Lean and JAX"
)
class Selection(unittest.TestCase):
    def test_array_search(self):
        from examples.optimize import baseline, residual

        result = ax.optimize(
            baseline,
            rules=(ax.register_rewrite(residual),),
            cases=[(3.0, 1.0), (100003.0, 100002.0)],
            dtype="float32",
            rtol=0,
            repeats=3,
        )
        self.assertEqual([trial.rules for trial in result.trials], [(), ("residual",)])
        self.assertEqual(result.trials[1].audit.numerical.status, "PASSED")
        for trial in result.trials:
            self.assertEqual(trial.proof.status, "PROVED")
            self.assertEqual(
                len(trial.samples_ns),
                3 if trial.audit.numerical.status == "PASSED" else 0,
            )
        self.assertEqual(
            result.trials[result.selected].median_ns,
            min(t.median_ns for t in result.trials if t.samples_ns),
        )
        self.assertEqual(float(result.kernel(100003.0, 100002.0)), 1.0)

    def test_no_acceptable_candidate(self):
        result = ax.optimize(guarded, cases=[(2.0, 0.0)], max_candidates=1)
        self.assertIsNone(result.selected)
        self.assertIsNone(result.kernel)
        self.assertEqual(result.trials[0].audit.numerical.status, "OUT_OF_DOMAIN")
        self.assertFalse(result.trials[0].samples_ns)

    def test_operator_search(self):
        import numpy as np

        X = ax.Space("X")
        P = ax.LinearOperator("P", X, X)
        v = ax.vector("v", X)

        @ax.verified(ensures=lambda P, v, r: ax.equal(r, P.T @ P @ v))
        def gram(P, v):
            return P.T @ P @ v

        args = (np.array([[1.0, 2.0], [3.0, 4.0]]), np.ones((2, 1)))
        result = ax.optimize(gram, P, v, cases=[args], repeats=2)
        self.assertEqual(result.trials[1].rules, ("associate_vector",))
        self.assertTrue(all(len(t.samples_ns) == 2 for t in result.trials))
        np.testing.assert_array_equal(
            result.kernel(*args), args[0].T @ args[0] @ args[1]
        )
