"""lax.cond evaluates only the branch it selects, so only that must be defined."""

import os
import unittest

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.backends.exact import evaluate
from axiom.core import REAL, Binary, Cond, Constant, Unary, Var, obligations
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.lean import run_lean

from .claims import INPUTS, Claims, F, function, pair, program

CLAIMS = (
    # Each branch may rely on its condition.
    (
        "log_where_positive",
        "c",
        "lax.cond(c > 0, lambda t: anp.exp(anp.log(t)), lambda t: t, c)",
        None,
        True,
    ),
    (
        "log_in_other_branch",
        "c",
        "lax.cond(c > 0, lambda t: t, lambda t: anp.exp(anp.log(t)), c)",
        None,
        False,
    ),
    ("where_needs_both", "c", "anp.where(c > 0, anp.exp(anp.log(c)), c)", None, False),
    ("ratio", "1", "lax.cond(c != 0, lambda t: t / t, lambda t: 1, c)", None, True),
    (
        "ratio_wrong",
        "1",
        "lax.cond(c == 0, lambda t: t / t, lambda t: 1, c)",
        None,
        False,
    ),
    (
        "unused_quotient",
        "c",
        "lax.cond(c != 0, lambda: 0 / c + c, lambda: c)",
        None,
        True,
    ),
    (
        "unused_quotient_wrong",
        "c",
        "lax.cond(c != 0, lambda: c, lambda: 0 / c + c)",
        None,
        False,
    ),
    # Operands and the condition are evaluated whichever branch is selected.
    (
        "strict_operand",
        "1",
        "lax.cond(c > 0, lambda t: 1, lambda t: 1, 1 / c)",
        None,
        False,
    ),
    ("strict_condition", "d", "lax.cond(1 / c > 0, lambda: d, lambda: d)", None, False),
    # Values.
    ("abs", "anp.abs(c)", "lax.cond(c < 0, lambda t: -t, lambda t: t, c)", None, True),
    (
        "swapped",
        "lax.cond(c > 0, lambda: c * d, lambda: d)",
        "lax.cond(c <= 0, lambda: d, lambda: d * c)",
        None,
        True,
    ),
    (
        "swapped_wrong",
        "lax.cond(c > 0, lambda: c * d, lambda: d)",
        "lax.cond(c <= 0, lambda: c * d, lambda: d)",
        None,
        False,
    ),
    (
        "function_names",
        "lax.cond(c > 0, lambda t: anp.log(t), lambda t: -t, c)",
        "lax.cond(c > 0, anp.log, anp.negative, c)",
        None,
        True,
    ),
    (
        "nested",
        "lax.cond((c > 0) & (d > 0), lambda: anp.log(c) + anp.log(d), lambda: 0)",
        "lax.cond(c > 0, lambda: lax.cond(d > 0, lambda: anp.log(c * d), lambda: 0), lambda: 0)",
        None,
        True,
    ),
    (
        "nested_wrong",
        "lax.cond((c > 0) & (d > 0), lambda: anp.log(c) + anp.log(d), lambda: 0)",
        "lax.cond(c > 0, lambda: anp.log(c * d), lambda: 0)",
        None,
        False,
    ),
    # A guard can rule a branch out.
    (
        "unreachable",
        "0",
        "lax.cond(c > 0, lambda: anp.log(d), lambda: 0)",
        "c <= 0",
        True,
    ),
    (
        "reachable",
        "0",
        "lax.cond(c > 0, lambda: 0 * anp.log(d), lambda: 0)",
        "c >= 0",
        False,
    ),
    # Vectors: one truth value selects a branch.
    (
        "vector",
        "x",
        "lax.cond(anp.all(x > 0), lambda v: anp.exp(anp.log(v)), lambda v: v, x)",
        None,
        True,
    ),
    (
        "vector_some",
        "x",
        "lax.cond(anp.any(x > 0), lambda v: anp.exp(anp.log(v)), lambda v: v, x)",
        None,
        False,
    ),
    (
        "mean_or_zero",
        "lax.cond(anp.size(x) > 0, lambda: anp.sum(x) / anp.size(x), lambda: 0)",
        "lax.cond(anp.size(x) > 0, lambda: anp.mean(x), lambda: 0)",
        None,
        True,
    ),
)


class Core(unittest.TestCase):
    def test_sorts(self):
        c, x = INPUTS[2], INPUTS[0]
        p = Binary("lt", Constant(0), c)
        self.assertIs(Cond(p, c, Constant(1)).sort, REAL)
        for branches in ((p, c, x), (c, c, c), (p, c, p)):
            with self.assertRaises(TypeError):
                Cond(*branches)

    def test_obligations(self):
        c = INPUTS[2]
        p, zero = Binary("lt", Constant(0), c), Constant(0)
        node = Cond(p, Binary("div", c, c), Binary("div", zero, c))
        nonzero = Binary("ne", c, zero)
        self.assertEqual(
            obligations(node),
            (
                Binary("implies", p, nonzero),
                Binary("implies", Unary("not", p), nonzero),
            ),
        )


class Capture(unittest.TestCase):
    def setUp(self):
        self.c = INPUTS[2]

    def test_outer_values_in_a_branch(self):
        # An operation on an outer value inside a branch belongs to the branch.
        def f(c):
            inverse = lax.cond(c != 0, lambda: 1 / c, lambda: c)
            return inverse + 1

        traced = capture(f, (self.c,))
        self.assertEqual(evaluate(traced.body, {self.c: F(0)}), 1)
        self.assertEqual(evaluate(traced.body, {self.c: F(2)}), F(3, 2))

    def test_discarded_in_a_branch(self):
        def branch(t):
            _ = 1 / t
            return t

        traced = capture(lambda c: lax.cond(c > 0, branch, lambda t: t, c), (self.c,))
        self.assertEqual(len(obligations(traced.body)), 1)
        self.assertEqual(evaluate(traced.body, {self.c: F(0)}), 0)

    def test_values_cannot_leave_a_branch(self):
        for use in (lambda v: v + 1, lambda v: v, lambda v: 1 + v):

            def f(c, use=use):
                kept = []

                def branch():
                    kept.append(1 / c)
                    return c

                lax.cond(c > 0, branch, lambda: c)
                return use(kept[0])

            with self.assertRaises(TypeError):
                capture(f, (self.c,))

    def test_rejections(self):
        x = INPUTS[0]
        for f in (
            lambda x, c: lax.cond(x > 0, lambda: c, lambda: c),
            lambda x, c: lax.cond(c, lambda: c, lambda: c),
            lambda x, c: lax.cond(c > 0, lambda: x, lambda: c),
        ):
            with self.assertRaises(TypeError):
                capture(f, (x, self.c))

    def test_source_branches(self):
        for text in (
            "lax.cond(c > 0, unknown, lambda t: t, c)",
            "lax.cond(c > 0, lambda s, t: s, lambda t: t, c)",
            "lax.cond(c > 0, lambda t=1: t, lambda t: t, c)",
        ):
            with self.assertRaises(ValueError):
                from_source(function("branches", text), INPUTS)
        # A branch parameter hides an input of the same name.
        read = from_source(
            function("hidden", "lax.cond(c > 0, lambda d: d, lambda d: -d, c) + d"),
            INPUTS,
        )
        self.assertEqual(evaluate(read.body, {self.c: F(-2), INPUTS[3]: F(5)}), 7)

    def test_helpers_stay_outside_branches(self):
        square = capture(lambda t: t * t, (Var("t", REAL),))
        helper = ax.helper(square, against=square)
        with self.assertRaises(TypeError):
            capture(lambda c: lax.cond(c > 0, lambda: helper(c), lambda: c), (self.c,))

    def test_plain_python(self):
        # Only the selected function runs.
        self.assertEqual(lax.cond(True, lambda t: t, lambda t: 1 / 0, 3), 3)


class Branches(Claims, unittest.TestCase):
    CLAIMS = CLAIMS

    def test_gradient_of_the_selected_branch(self):
        try:
            import jax
        except ModuleNotFoundError:
            self.skipTest("optional JAX backend")
        # where would give nan here: its gradient passes through log at 0.
        kernel = ax.jit(pair("safe", *CLAIMS[0][1:4]))
        gradient = jax.grad(lambda c: kernel([1.0], [1.0], c, 0.0))
        self.assertEqual(float(gradient(0.0)), 1.0)
        self.assertAlmostEqual(float(gradient(2.0)), 1.0, places=5)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_meaning(self):
        text = "lax.cond(c > 0, lambda: anp.log(c), lambda: d / c)"
        report = ax.verify(
            program("meaning", text),
            against=program("meaning_ref", text),
            requires=program("meaning_guard", "c != 0"),
        )
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1500:])
        independent = run_lean(
            report.source
            + """
theorem meaning (n : ℕ) (x y : Fin n → ℝ) (c d : ℝ) :
    (P0.defined n x y c d ↔ (0 < c → 0 < c) ∧ (¬ 0 < c → c ≠ 0)) ∧
    (0 < c → P0.result n x y c d = Real.log c) ∧
    (¬ 0 < c → P0.result n x y c d = d / c) := by
  refine ⟨Iff.rfl, fun h => ?_, fun h => ?_⟩
  · simp [P0.result, h]
  · simp [P0.result, h]
#print axioms meaning
""",
            "meaning",
        )
        self.assertEqual(independent.status, "PROVED", independent.diagnostics[-1500:])

    def test_source_claims(self):
        for name, reference, implementation, guard, proved in CLAIMS:
            if name not in ("nested", "nested_wrong", "vector", "unreachable"):
                continue
            report = ax.verify(pair(name, reference, implementation, guard))
            self.assertEqual(report.status, "PROVED" if proved else "UNKNOWN", name)

    def test_scalar_source(self):
        report = ax.verify(safe_log)
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1500:])


@ax.spec
def log_or_zero(c: ax.Real):
    return lax.cond(c > 0, lambda t: anp.log(t), lambda t: 0, c)


@ax.implements(log_or_zero)
def safe_log(c):
    return lax.cond(c > 0, lambda: 2 * anp.log(c) - anp.log(c), lambda: 0)


if __name__ == "__main__":
    unittest.main()
