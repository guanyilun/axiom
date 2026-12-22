"""Both frontends must meet the same total correctness contract."""

import os
import unittest

import axiom as ax
from axiom.core import REAL, Var
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.lean import run_lean


def ratio(x):
    return x / x


def positive(x):
    return x > 0


class ProgramVerification(unittest.TestCase):
    def setUp(self):
        self.inputs = (Var("x", REAL),)
        self.ratio = from_source(ratio, self.inputs)
        self.one = capture(lambda x: 1, self.inputs)
        self.guard = from_source(positive, self.inputs)

    def test_invalid_contract(self):
        with self.assertRaises(TypeError):
            ax.verify(self.one)
        with self.assertRaises(TypeError):
            ax.verify(self.one, against=self.ratio, requires=positive)
        with self.assertRaises(TypeError):
            ax.verify(self.one, against=self.ratio, requires=self.one)
        with self.assertRaises(ValueError):
            ax.verify(
                self.one,
                against=self.ratio,
                requires=capture(lambda x: x / x > 0, self.inputs),
            )
        with self.assertRaises(ValueError):
            ax.verify(self.one, against=from_source(ratio, (Var("x", REAL),)))
        with self.assertRaises(TypeError):
            ax.Session().verify(self.one, against=self.ratio, ensures=positive)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_totality_and_replay(self):
        session = ax.Session()
        proof = session.verify(self.one, against=self.ratio, requires=self.guard)
        self.assertEqual(proof.status, "PROVED", proof.diagnostics[-1000:])
        self.assertFalse(proof.reused)
        self.assertTrue(
            session.verify(self.one, against=self.ratio, requires=self.guard).reused
        )
        replay = run_lean(
            proof.source
            + """
theorem independent (x : ℝ) (h : 0 < x) : x ≠ 0 ∧ (1 : ℝ) = x / x := by
  have p := programCorrect x h
  exact ⟨p.2.1, p.2.2⟩
#print axioms independent
""",
            "independent",
        )
        self.assertEqual(replay.status, "PROVED", replay.diagnostics[-1000:])
        dropped = session.verify(self.one, against=self.ratio)
        self.assertEqual(dropped.status, "UNKNOWN")
        self.assertFalse(dropped.reused)
        same = ax.verify(capture(ratio, self.inputs), against=self.ratio)
        self.assertEqual(same.status, "UNKNOWN")

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_changed_program(self):
        session = ax.Session()
        self.assertEqual(session.verify(self.one, against=self.one).status, "PROVED")
        wrong = capture(lambda x: 2, self.inputs)
        self.assertEqual(session.verify(wrong, against=self.one).status, "UNKNOWN")
