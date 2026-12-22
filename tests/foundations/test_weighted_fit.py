"""One symbolic program, independent exact and floating-point checks."""

import os
import unittest
from fractions import Fraction
from importlib.util import find_spec

from axiom.backends.exact import DomainError, evaluate
from axiom.backends.jax_program import build
from axiom.backends.lean import render
from axiom.core import REAL, Var, Vector
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from axiom.numerical import ScalarPolicy, lower
from axiom.program import Program
from examples.least_squares import objective
from examples.weighted_fit import verify, weighted_fit


class WeightedFit(unittest.TestCase):
    def setUp(self):
        self.p = weighted_fit()

    def exact(self, *args):
        return evaluate(self.p.body, dict(zip(self.p.inputs, args, strict=True)))

    def test_exact(self):
        self.assertEqual(self.exact((1, 2), (3, 5), (1, 1)), Fraction(13, 5))
        # Negative individual weights are allowed if the curvature stays positive.
        self.assertEqual(self.exact((2, 1), (4, 3), (1, -1)), Fraction(5, 3))
        for args in (((), (), ()), ((0,), (3,), (2,)), ((1,), (2,), (-1,))):
            with self.assertRaises(DomainError):
                self.exact(*args)
        with self.assertRaises(ValueError):
            self.exact((1, 2), (3,), (1, 1))

    def test_broadcast_and_reduction(self):
        inputs = (*self.p.inputs, Var("a", REAL))
        q = capture(objective, inputs)
        data = ((1, 2), (3, 5), (1, 1), Fraction(13, 5))
        self.assertEqual(
            evaluate(q.body, dict(zip(inputs, data, strict=True))), Fraction(1, 5)
        )
        with self.assertRaises(TypeError):
            capture(lambda x, y: x @ y, (inputs[0], inputs[-1]))
        for n in (None, -1, True, 2.5):
            with self.assertRaises(ValueError):
                lower(self.p, ScalarPolicy(), n=n)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_proofs(self):
        for bound in (False, True):
            proof = verify(self.p, error_bound=bound)
            self.assertEqual(proof.status, "PROVED", proof.diagnostics[-1200:])

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_corrupted_program(self):
        unguarded = Program(self.p.inputs, self.p.body.value)
        self.assertEqual(verify(unguarded).status, "UNKNOWN")
        wrong = weighted_fit(lambda x, y, w: (w * x) @ x / ((w * x) @ x))
        self.assertEqual(verify(wrong).status, "UNKNOWN")

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_standalone_vector_render(self):
        x = Var("x", Vector("n"))
        p = capture(lambda v: v @ v, (x,))
        report = run_lean(
            render(p.body, p.inputs)
            + """
theorem dot (n : ℕ) (x : Fin n → ℝ) : result n x = ∑ i, x i * x i := by rfl
#print axioms dot
""",
            "dot",
        )
        self.assertEqual(report.status, "PROVED", report.diagnostics[-800:])

    @unittest.skipUnless(find_spec("jax"), "optional JAX backend")
    def test_execution(self):
        import jax.numpy as jnp

        def array(xs):
            return jnp.array(xs, dtype=jnp.float32)

        for jit in (False, True):

            def kernel(n, jit=jit):
                return build(lower(self.p, ScalarPolicy(), n=n), jit=jit)

            fit = kernel(2)
            for w in ((1, 1), (-1, 2), (0, 0), (-1, -1), (1, float("nan"))):
                data = ((1, 2), (3, 5), w)
                valid, value = fit(*map(array, data))
                if w[0] + 4 * w[1] > 0:
                    self.assertTrue(valid)
                    self.assertAlmostEqual(
                        float(value), float(self.exact(*data)), places=5
                    )
                else:
                    self.assertFalse(valid)
            self.assertFalse(kernel(0)(array([]), array([]), array([]))[0])
            with self.assertRaises(TypeError):
                fit(array([1]), array([2, 3]), array([1, 1]))
            self.assertFalse(fit(array([1, 1e30]), array([2, 3]), array([1, 1]))[0])
