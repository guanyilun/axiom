"""Check rewrite certificates independently of the proposed transformation."""

import os
import unittest

import axiom.numpy as anp
from axiom.backends.rewrites import certificate, check
from axiom.core import REAL, Binary, Constant, Matrix, Var, Vector
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from axiom.program import Program
from axiom.transforms import simplify
from axiom.transforms.exact import UNRESTRICTED, ExactStep, transform


class Rewrites(unittest.TestCase):
    def setUp(self):
        x = Var("x", REAL)
        self.x = x
        self.ratio = capture(lambda t: t / t, (x,))
        self.one = Program((x,), Constant(1))
        self.positive = Binary("lt", Constant(0), x)
        self.nonzero = Binary("ne", x, Constant(0))

    def test_invalid_proposals(self):
        with self.assertRaises(ValueError):
            ExactStep(self.ratio, Program((Var("x", REAL),), Constant(1)))
        with self.assertRaises(ValueError):
            transform(
                self.ratio, simplify, guard=Binary("ne", Var("x", REAL), Constant(0))
            )
        with self.assertRaises(ValueError):
            transform(
                self.ratio, simplify, guard=Binary("ne", self.ratio.body, Constant(0))
            )
        with self.assertRaises(TypeError):
            transform(self.ratio, simplify, guard=True)
        step = transform(self.ratio, simplify)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            certificate(step, ExactStep(self.ratio, self.one, self.nonzero))

    def matrix_chain(self):
        """A step that assumes a symmetric matrix, then one that assumes nothing."""
        M, x = Var("M", Matrix("d", "d")), Var("x", Vector("d"))
        programs = [
            capture(fn, (M, x))
            for fn in (lambda M, x: M.T @ x, lambda M, x: M @ x, lambda M, x: M.T.T @ x)
        ]
        symmetric = capture(lambda M, x: anp.all(M == M.T), (M, x)).body
        first = ExactStep(*programs[:2], symmetric)
        return first, ExactStep(*programs[1:], UNRESTRICTED)

    def test_equations_stay_in_their_step(self):
        text = certificate(*self.matrix_chain())
        first, second = text.split("theorem edge1")
        self.assertIn("have given :=", first)
        self.assertNotIn(", given", first.split("theorem edge0")[1].split("macro")[-1])
        self.assertNotIn("given", second)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_matrix_chain(self):
        report = run_lean(certificate(*self.matrix_chain()), "preserved")
        self.assertEqual(report.status, "PROVED", report.diagnostics[-900:])

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_unrestricted(self):
        step = transform(self.ratio, simplify)
        report = check(step)
        self.assertEqual(report.status, "PROVED", report.diagnostics[-900:])
        independent = run_lean(
            report.source
            + """
theorem expected (x : ℝ) :
    (P1.defined x ↔ x ≠ 0) ∧ (x ≠ 0 → x / x = P1.result x) := by
  have h := preserved x trivial
  exact ⟨h.1.symm, h.2⟩
#print axioms expected
""",
            "expected",
        )
        self.assertEqual(independent.status, "PROVED", independent.diagnostics[-900:])

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_chain(self):
        first = transform(self.ratio, simplify, guard=self.positive)
        second = ExactStep(first.target, self.one, self.nonzero)
        last = transform(self.one, lambda t: Binary("add", t, Constant(0)))
        report = check(first, second, last)
        self.assertEqual(report.status, "PROVED", report.diagnostics[-900:])
        self.assertIn("edge2", report.source)
        # Identity endpoints cannot hide a wrong intermediate value.
        wrong = Program(self.one.inputs, Constant(2))
        self.assertEqual(
            check(ExactStep(self.one, wrong), ExactStep(wrong, self.one)).status,
            "UNKNOWN",
        )

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_domain_cannot_disappear(self):
        first = transform(self.ratio, simplify)
        self.assertEqual(check(ExactStep(self.ratio, self.one)).status, "UNKNOWN")
        self.assertEqual(check(ExactStep(self.one, self.ratio)).status, "UNKNOWN")
        self.assertEqual(
            check(first, ExactStep(first.target, self.one, self.nonzero)).status,
            "UNKNOWN",
        )
