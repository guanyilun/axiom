"""Transfer must check the actual estimator under the original scientific assumptions."""

import os
import unittest

import axiom as ax
from axiom.core import REAL, Var
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from examples.least_squares import fit_spec
from examples.unbiased import implemented_unbiased, unbiased


@ax.spec
def identity(z: ax.Real):
    return z


@ax.spec
def other(z: ax.Real):
    return z


@ax.theorem
def centered(noise: ax.Random[ax.Real]):
    ax.assume(ax.expect(noise) == 0)
    return ax.expect(identity(noise)) == 0


@ax.theorem
def unused(noise: ax.Random[ax.Real]):
    ax.assume(ax.expect(noise) == 0)
    _ = identity(noise)
    return ax.expect(noise) == 0


class Transfer(unittest.TestCase):
    def setUp(self):
        self.inputs = (Var("z", REAL),)
        self.program = capture(lambda z: z, self.inputs)

    def test_binding(self):
        with self.assertRaises(TypeError):
            centered.on(identity, against=identity)
        for claim in (
            centered.on(self.program, against=other),
            unused.on(self.program, against=identity),
            unbiased.on(self.program, against=fit_spec),
        ):
            report = ax.verify(claim)
            self.assertEqual(report.status, "UNSUPPORTED")
            self.assertFalse(report.composition_checked)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_guard_requires_every_outcome(self):
        session = ax.Session()
        claim = centered.on(self.program, against=identity)
        passed = session.verify(claim)
        self.assertEqual(passed.status, "PROVED", passed.diagnostics[-1000:])
        guard = capture(lambda z: z > 0, self.inputs)
        report = session.verify(
            centered.on(self.program, against=identity, requires=guard)
        )
        self.assertEqual([child.status for child in report.steps], ["PROVED", "PROVED"])
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual(ax.evidence(report)["composition"], "unproved")
        self.assertFalse(report.reused)
        self.assertEqual(report.assumptions, passed.assumptions)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_weighted_fit(self):
        claim = implemented_unbiased()
        session = ax.Session()
        report = session.verify(claim)
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1000:])
        self.assertTrue(report.composition_checked)
        self.assertTrue(session.verify(claim).reused)
        self.assertEqual(report.theorem, "implementedMoment")
        self.assertEqual(ax.evidence(report)["composition"], "lean")
        self.assertIn("IsProbabilityMeasure μ", report.assumptions)
        independent = run_lean(
            report.source
            + """
theorem estimatorMean {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (n : ℕ) (x w : Fin n → ℝ) (a : ℝ)
    (ε : Ω → Fin n → ℝ)
    (hint : ∀ i, Integrable (fun ω => ε ω i) μ)
    (hpos : 0 < ∑ i, w i * (x i)^2)
    (hmean : ∀ i, (∫ ω, ε ω i ∂μ) = 0) :
    (∀ ω, Estimator.P0.defined n x (fun i => a*x i + ε ω i) w) ∧
    Integrable (fun ω => Estimator.P0.result n x (fun i => a*x i + ε ω i) w) μ ∧
    (∫ ω, Estimator.P0.result n x (fun i => a*x i + ε ω i) w ∂μ) = a := by
  have h := implementedMoment μ n x a w ε hint hpos hmean
  exact ⟨fun ω => (h.1 ω).2, h.2.2⟩
#print axioms estimatorMean
""",
            "estimatorMean",
        )
        self.assertEqual(independent.status, "PROVED", independent.diagnostics[-1200:])
        wrong = capture(
            lambda x, y, w: ((w * x) @ x) / ((w * x) @ x), claim.implementation.inputs
        )
        stale = session.verify(
            unbiased.on(wrong, against=fit_spec, requires=claim.guard)
        )
        self.assertEqual(stale.status, "UNKNOWN")
        self.assertFalse(stale.reused)
        self.assertTrue(stale.steps[0].reused)
        self.assertEqual(stale.steps[1].status, "UNKNOWN")
        self.assertFalse(stale.composition_checked)
