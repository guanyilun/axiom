"""Each call needs its own guard and a proof for the frozen dependency."""

import os
import unittest
from importlib.util import find_spec

import axiom as ax
from axiom.backends.exact import DomainError, evaluate
from axiom.core import REAL, Var, Vector, obligations
from axiom.frontends.tracing import capture
from axiom.helpers import Call, expand_calls
from axiom.lean import run_lean

X = (Var("x", REAL),)
V = (Var("a", REAL), Var("x", Vector("n")), Var("y", Vector("n")))


def scalar(fn):
    return capture(fn, X)


positive = scalar(lambda x: x > 0)
twice = scalar(lambda x: 2 * x)
double = ax.helper(scalar(lambda x: x + x), against=twice, requires=positive)
residual = ax.helper(
    capture(lambda a, x, y: -(y - x * a), V),
    against=capture(lambda a, x, y: a * x - y, V),
)


def loss(a, x, y):
    r = residual(a, x, y)
    return r @ r


def discarded(x):
    _ = double(-x)
    return double(x)


class HelperCapture(unittest.TestCase):
    def test_record_and_execute(self):
        p = scalar(lambda x: double(x) + double(x))
        self.assertIsInstance(p.body.value, Call)
        self.assertIsInstance(p.body.body.value, Call)
        self.assertEqual(evaluate(p.body, {X[0]: 3}), 12)
        with self.assertRaises(DomainError):
            evaluate(scalar(discarded).body, {X[0]: 1})
        with self.assertRaises(TypeError):
            double(1)
        with self.assertRaises(TypeError):
            scalar(lambda x: double(x, x))
        with self.assertRaises(TypeError):
            capture(lambda a, x, y: double(x), V)

    def test_explicit_expansion(self):
        p = scalar(lambda x: double(double(x)))
        expr = expand_calls(p.body)
        self.assertEqual(len(obligations(expr)), 2)
        self.assertEqual(evaluate(expr, {X[0]: 2}), 8)
        with self.assertRaises(DomainError):
            evaluate(expr, {X[0]: 0})
        with self.assertRaisesRegex(TypeError, "only in implementations"):
            ax.helper(twice, against=p)
        with self.assertRaisesRegex(TypeError, "only in implementations"):
            ax.helper(twice, against=twice, requires=scalar(lambda x: double(x) > 0))

    def test_swapped_identities(self):
        p = capture(lambda a, x, y: residual(a, y, x), V)
        self.assertEqual(
            evaluate(p.body, dict(zip(V, (2, (1, 3), (4, 6)), strict=True))), (7, 9)
        )

    @unittest.skipUnless(find_spec("jax"), "optional JAX backend")
    def test_jax_calls(self):
        import jax.numpy as jnp

        from axiom.backends.jax_program import build
        from axiom.numerical import ScalarPolicy, lower

        kernel = build(lower(capture(loss, V), ScalarPolicy(), n=2), jit=True)
        valid, value = kernel(
            *(jnp.asarray(v, dtype=jnp.float32) for v in (2, (1, 3), (4, 6)))
        )
        self.assertTrue(valid)
        self.assertEqual(float(value), 4)
        kernel = build(lower(scalar(discarded), ScalarPolicy()), jit=True)
        self.assertFalse(kernel(jnp.asarray(1.0, dtype=jnp.float32))[0])


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class HelperProof(unittest.TestCase):
    def test_repeated_and_stale(self):
        session = ax.Session()
        ref = scalar(lambda x: 4 * x + 2)

        def verify(h):
            return session.verify(
                scalar(lambda x: h(x) + h(x + 1)), against=ref, requires=positive
            )

        report = verify(double)
        self.assertEqual(report.status, "PROVED", report.diagnostics[-900:])
        self.assertTrue(report.composition_checked)
        self.assertEqual(report.source.count("namespace Helper0"), 1)
        self.assertEqual(report.source.count("Helper0.programCorrect"), 2)
        self.assertTrue(verify(double).reused)
        for changed, expected in zip(
            (
                ax.helper(scalar(lambda x: x + 1), against=twice, requires=positive),
                ax.helper(
                    double.contract.source,
                    against=twice,
                    requires=scalar(lambda x: x > 1),
                ),
            ),
            ("UNKNOWN", "PROVED"),
            strict=True,
        ):
            stale = verify(changed)
            self.assertEqual(stale.dependencies, (("Helper0", expected),))
            self.assertEqual(stale.status, "UNKNOWN")
            self.assertFalse(stale.reused)
            self.assertFalse(stale.composition_checked)

    def test_unused_guard(self):
        report = ax.verify(scalar(discarded), against=twice, requires=positive)
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual(report.dependencies, (("Helper0", "PROVED"),))

    def test_discarded_argument(self):
        ignore = ax.helper(scalar(lambda x: 2), against=scalar(lambda x: 2))
        impl = scalar(lambda x: ignore(1 / x))
        ref = scalar(lambda x: 2)
        self.assertEqual(ax.verify(impl, against=ref).status, "UNKNOWN")
        guarded = ax.verify(impl, against=ref, requires=positive)
        self.assertEqual(guarded.status, "PROVED", guarded.diagnostics[-1000:])

    def test_nested(self):
        four = ax.helper(
            scalar(lambda x: double(double(x))),
            against=scalar(lambda x: 4 * x),
            requires=positive,
        )
        report = ax.verify(
            scalar(lambda x: four(x) + double(x)),
            against=scalar(lambda x: 6 * x),
            requires=positive,
        )
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1500:])
        self.assertEqual(len(report.dependencies), 2)
        self.assertEqual(report.source.count("namespace Helper0"), 1)

    def test_loss(self):
        report = ax.verify(
            capture(loss, V),
            against=capture(lambda a, x, y: ax.sum((a * x - y) ** 2), V),
        )
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1500:])
        proof = run_lean(
            report.source
            + """
theorem independent (n : ℕ) (a : ℝ) (x y : Fin n → ℝ) :
    P0.defined n a x y ∧ P0.result n a x y = ∑ i, (a*x i-y i)^2 := by
  obtain ⟨hd, _, h⟩ := programCorrect n a x y trivial
  exact ⟨hd, h.trans (by simp [P1.result, pow_two])⟩
#print axioms independent
""",
            "independent",
        )
        self.assertEqual(proof.status, "PROVED", proof.diagnostics[-900:])
