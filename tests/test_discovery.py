import os
import unittest
from unittest.mock import patch

import sympy as sp

import axiom as ax
from examples.template_removal import DIMS, FIXED, query, restricted, seq

grid = {"dimensions": DIMS, "fixed": FIXED, "values": (1, 0), "limit": 8}
x, y = ax.Int("x"), ax.Int("y")
decrement = ax.capture(lambda x: x - 1, x)
goal = decrement.property(lambda x, r: r >= 0)


class Screening(unittest.TestCase):
    def test_empty_support(self):
        with patch("axiom.tools.discovery.verify") as verify:
            p = ax.capture(lambda x: x, x, requires=lambda x: (x < 0, x > 0))
            for result in ax.discover(p).values():
                self.assertEqual(result.status, "UNKNOWN")
            r = ax.sufficient_conditions(
                query, dimensions=DIMS, fixed=FIXED, values=(0,)
            )
            self.assertEqual(r.status, "UNKNOWN")
            self.assertIsNone(r.example)
            verify.assert_not_called()

    def test_no_trusting_samples_or_failed_proofs(self):
        with patch(
            "axiom.tools.discovery.verify",
            return_value=ax.Report("UNKNOWN", "", "failed"),
        ) as verify:
            r = ax.discover(decrement, properties="nonnegative", fixed={"x": 2})
            self.assertEqual(r["nonnegative"].status, "UNKNOWN")
            self.assertEqual(verify.call_args.args[0], goal)
            r = ax.sufficient_conditions(goal, fixed={"x": 2}, max_attempts=1)
            self.assertEqual(r.status, "UNKNOWN")
            self.assertEqual(r.conditions, ())
            self.assertEqual(verify.call_count, 2)

    def test_domain_and_original_hypotheses(self):
        p = ax.capture(lambda x: x - 1, x, requires=lambda x: x > 0)
        with patch("axiom.tools.discovery.verify") as verify:
            r = ax.discover(p, properties="idempotent:x")
            self.assertEqual(r["idempotent:x"].query.defined, (x - 1 > 0,))
            self.assertEqual(r["idempotent:x"].status, "UNKNOWN")
            verify.assert_not_called()

    def test_reject_empty_or_circular_conditions(self):
        positive = ax.capture(lambda x: x, x).property(lambda x, r: r > 0)
        with patch("axiom.tools.discovery.verify") as verify:
            r = ax.sufficient_conditions(positive)
            self.assertEqual(r.status, "UNKNOWN")
            verify.assert_not_called()

    def test_limits(self):
        with self.assertRaises(KeyError):
            ax.discover(decrement, properties="self_adjoint")
        for options in ({"max_terms": -1}, {"max_attempts": 0}, {"limit": 0}):
            with self.assertRaises(ValueError):
                ax.sufficient_conditions(goal, **options)
        self.assertEqual(ax.sufficient_conditions(goal, max_terms=0).status, "UNKNOWN")


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Certification(unittest.TestCase):
    def test_mask(self):
        finding = ax.discover(seq, properties="zero", **grid)["zero"]
        self.assertEqual(finding.query, query)
        self.assertEqual(finding.status, "REFUTED", finding.report.diagnostics)
        self.assertEqual(finding.report.counterexample["w"], sp.Matrix([1, 1, 0]))
        repair = ax.sufficient_conditions(finding.query, **grid)
        self.assertEqual(repair.status, "PROVED", repair.report.diagnostics)
        self.assertEqual(repair.query, restricted)
        self.assertEqual(repair.conditions, restricted.requires)
        self.assertEqual(repair.query.check(repair.example, DIMS), "CHECKED")
        self.assertEqual(repair.example["w"], sp.ones(3, 1))
        self.assertEqual(query.requires, ())

    def test_integer(self):
        p = ax.capture(lambda x: x % 2, x)
        found = ax.discover(p)
        self.assertEqual(
            {name: r.status for name, r in found.items()},
            {
                "zero": "REFUTED",
                "nonnegative": "PROVED",
                "equals:x": "REFUTED",
                "idempotent:x": "PROVED",
            },
        )
        repair = ax.sufficient_conditions(goal)
        self.assertEqual(repair.status, "PROVED")
        self.assertEqual(repair.conditions, (x > 0,))

    def test_conjunction(self):
        p = ax.capture(lambda x, y: x + y, x, y, requires=lambda x, y: x < 3)
        q = p.property(lambda x, y, r: (r >= x, r >= y))
        self.assertEqual(ax.sufficient_conditions(q, max_terms=1).status, "UNKNOWN")
        repair = ax.sufficient_conditions(q)
        self.assertEqual(repair.status, "PROVED")
        self.assertEqual(repair.query.requires, (x < 3, x >= 0, y >= 0))

    def test_square_operator(self):
        space = ax.Space("V")
        a = ax.LinearOperator("A", space, space)
        program = ax.capture(lambda a: a.T @ a, a)
        finding = ax.discover(
            program, properties="self_adjoint", dimensions={"V": 2}, limit=4
        )["self_adjoint"]
        self.assertEqual(finding.status, "PROVED", finding.report.diagnostics)
        self.assertEqual(finding.query.requires, ())
