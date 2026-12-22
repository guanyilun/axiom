"""Independent source and trace checks for one shared, arbitrary vector length."""

import os
import unittest

import axiom as ax
from axiom.backends.exact import DomainError, evaluate
from axiom.backends.rewrites import check
from axiom.core import REAL, Var, Vector, obligations
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from axiom.transforms.exact import ExactStep


def residual(a, x, y):
    return a * x - y


def loss(a, x, y):
    return ax.sum((a * x - y) ** 2)


def dot_loss(a, x, y):
    r = residual(a, x, y)
    return r @ r


def partial(a, x, y):
    _ = (x + (1 / a)) ** 2
    return y


def dot(a, x, y):
    return x @ y


def fake(ax, x, y):
    return ax.sum(x)


class VectorProgram(unittest.TestCase):
    def setUp(self):
        self.inputs = (Var("a", REAL), Var("x", Vector("n")), Var("y", Vector("n")))

    def test_agreement(self):
        for frontend in (capture, from_source):
            for fn, expected in ((dot, 18), (loss, 2), (residual, (-1, 1))):
                expr = frontend(fn, self.inputs).body
                env = dict(zip(self.inputs, (2, (1, 3), (3, 5)), strict=True))
                self.assertEqual(evaluate(expr, env), expected)
            expr = frontend(partial, self.inputs).body
            self.assertEqual(len(obligations(expr)), 1)
            with self.assertRaises(DomainError):
                evaluate(expr, dict(zip(self.inputs, (0, (), ()), strict=True)))

    def test_rejections(self):
        with self.assertRaises(ValueError):
            from_source(fake, self.inputs)
        with self.assertRaises(TypeError):
            ax.verify(
                capture(dot, self.inputs), against=from_source(residual, self.inputs)
            )

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_dot_chain(self):
        first = from_source(dot, self.inputs)
        middle = capture(lambda a, x, y: ax.sum(y * x), self.inputs)
        last = capture(lambda a, x, y: y @ x, self.inputs)
        report = check(ExactStep(first, middle), ExactStep(middle, last))
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1200:])

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_reduction(self):
        reference = from_source(loss, self.inputs)
        report = ax.verify(capture(dot_loss, self.inputs), against=reference)
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1200:])
        independent = run_lean(
            report.source
            + """
theorem loss_formula (n : ℕ) (a : ℝ) (x y : Fin n → ℝ) :
    P0.defined n a x y ∧
    P0.result n a x y = ∑ i : Fin n, (a * x i - y i)^2 := by
  obtain ⟨hd, _, h⟩ := programCorrect n a x y trivial
  refine ⟨hd, h.trans ?_⟩
  unfold P1.result
  simp only [pow_two]
#print axioms loss_formula
""",
            "loss_formula",
        )
        self.assertEqual(independent.status, "PROVED", independent.diagnostics[-1200:])
        wrong = capture(lambda a, x, y: (a * x - y) @ x, self.inputs)
        self.assertEqual(ax.verify(wrong, against=reference).status, "UNKNOWN")

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_vector_output(self):
        impl = capture(lambda a, x, y: -(y - x * a), self.inputs)
        report = ax.verify(impl, against=from_source(residual, self.inputs))
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1200:])

        wrong = capture(lambda a, x, y: a * x + y, self.inputs)
        self.assertEqual(ax.verify(impl, against=wrong).status, "UNKNOWN")

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_discarded(self):
        impl = from_source(partial, self.inputs)
        ref = capture(lambda a, x, y: y, self.inputs)
        guard = capture(lambda a, x, y: a != 0, self.inputs)
        report = ax.verify(impl, against=ref, requires=guard)
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1200:])
        self.assertEqual(ax.verify(impl, against=ref).status, "UNKNOWN")

    def test_jax_loss(self):
        from importlib.util import find_spec

        if not find_spec("jax"):
            self.skipTest("optional JAX backend")
        import jax.numpy as jnp

        from axiom.backends.jax_program import build
        from axiom.numerical import ScalarPolicy, lower

        for program in (from_source(loss, self.inputs), capture(dot_loss, self.inputs)):
            for n, expected in ((0, 0), (2, 2)):
                args = (2, (1, 3)[:n], (3, 5)[:n])
                kernel = build(lower(program, ScalarPolicy(), n=n), jit=True)
                valid, value = kernel(
                    *(jnp.asarray(v, dtype=jnp.float32) for v in args)
                )
                self.assertTrue(valid)
                self.assertEqual(float(value), expected)
