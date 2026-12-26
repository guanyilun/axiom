"""while_loop: proved to stop, then to return the reference."""

import os
import unittest
from importlib.util import find_spec

import axiom as ax
from axiom import lax
from axiom.backends.exact import evaluate
from axiom.backends.lean import render
from axiom.core import (
    BOOL,
    REAL,
    Binary,
    Constant,
    Tuple,
    Var,
    While,
    free_vars,
    obligations,
    substitute,
)
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from axiom.program import Program

from .claims import INPUTS, Claims, F, load


def loop(condition, body, init="0"):
    return f"lax.while_loop(lambda s: {condition}, lambda s: {body}, {init})"


def pair(condition, first, second, init):
    return loop(condition, f"({first}, {second})", init)


TOTAL = pair("s[0] < x.shape[0]", "s[0] + 1", "s[1] + c", "(0, 0)") + "[1]"
SQRT = loop("s * s - c > d", "(s + c / s) / 2", "c + 1")
TENFOLD = pair("s[0] < 10", "s[0] + 1", "s[1] + x", "(0, 0 * x)") + "[1]"
SMALL = loop("anp.sum(s**2) > 1", "s / 2", "x")
DIVIDED = pair("s[0] < 3", "s[0] + 1", "s[1] / c", "(0, x)") + "[1]"
CLAIMS = (
    # Whole counts end at their bound, without any hint.
    ("count", "10", loop("s < 10", "s + 1"), None, True),
    ("count_wrong", "11", loop("s < 10", "s + 1"), None, False),
    ("count_le", "11", loop("s <= 10", "s + 1"), None, True),
    ("count_by_two", "10", loop("s < 10", "s + 2"), None, False),
    ("count_down", "0", loop("s > 0", "s - 1", "7"), None, True),
    ("count_past_end", "12", loop("s < 10", "s + 1", "12"), None, True),
    ("count_size", "anp.size(x)", loop("s < x.shape[0]", "s + 1"), None, True),
    # c need not be whole, so the last step can pass it.
    ("count_real", "c", loop("s < c", "s + 1"), "c > 0", False),
    ("skipped", "c", loop("s < 0", "s + 1", "c"), "c >= 0", True),
    ("skipped_unguarded", "c", loop("s < 0", "s + 1", "c"), None, False),
    # An invariant links the states.
    ("total", "anp.size(x) * c", TOTAL, None, True),
    ("total_unstated", "anp.size(x) * c", TOTAL, None, False),
    ("total_wrong_hint", "anp.size(x) * c", TOTAL, None, False),
    ("total_wrong", "anp.size(x) * c + 1", TOTAL, None, False),
    # Loops that do not stop, whatever the hint.
    ("stuck", "0", "0 * " + loop("s < 10", "s"), None, False),
    ("away", "0", "0 * " + loop("s < 10", "s - 1"), None, False),
    # Steps shrink, so the state never reaches 2 and the loop runs forever.
    ("shrinking", "0", "0 * " + loop("s < 2", "s + (1 - s) / 2"), None, False),
    ("stuck_unused", "c", f"(c, {loop('s < 10', 's')})[0]", None, False),
    # The caller states what drops.
    ("by_d", "0", "0 * " + loop("s < c", "s + d"), "d > 0", True),
    ("by_d_unguarded", "0", "0 * " + loop("s < c", "s + d"), None, False),
    ("halving", "0", "0 * " + loop("s > 1", "s / 2", "c"), None, True),
    (
        "halving_unstated",
        "0",
        "0 * " + loop("s > 1", "s / 4 + s / 2", "c"),
        None,
        False,
    ),
    # Steps run only while the condition holds.
    ("quotient", "0", "0 * " + loop("s > 0", "s - 1 - 0 / s", "c"), None, True),
    ("quotient_zero", "0", "0 * " + loop("s >= 0", "s - 1 - 0 / s", "c"), None, False),
    (
        "condition_quotient",
        "0",
        "0 * " + loop("1 / s < 0", "s + 1", "c"),
        "c != 0",
        False,
    ),
    # What holds at the end is that the condition fails.
    ("clip", "1", f"anp.where({loop('s < c', 's + 1')} >= c, 1, 0)", None, True),
    ("clip_strict", "1", f"anp.where({loop('s < c', 's + 1')} > c, 1, 0)", None, False),
    # Newton's iteration returns a root to the tolerance d.
    (
        "sqrt",
        "1",
        f"anp.where(anp.abs({SQRT} ** 2 - c) <= d, 1, 0)",
        "(c > 0) & (d > 0)",
        True,
    ),
    (
        "sqrt_unguarded",
        "1",
        f"anp.where(anp.abs({SQRT} ** 2 - c) <= d, 1, 0)",
        "c > 0",
        False,
    ),
    # Two loops, the second from the end of the first.
    (
        "twice",
        "9",
        loop("s < 9", "s + 1", loop("s < 4", "s + 1")),
        None,
        True,
    ),
    # States that are arrays.
    ("tenfold", "10 * x", TENFOLD, None, True),
    ("tenfold_unstated", "10 * x", TENFOLD, None, False),
    ("tenfold_wrong", "9 * x", TENFOLD, None, False),
    ("small", "1", f"anp.where(anp.sum({SMALL} ** 2) <= 1, 1, 0)", None, True),
    ("smaller", "1", f"anp.where(anp.sum({SMALL} ** 2) <= 1 / 2, 1, 0)", None, False),
    ("array_step", "0 * x", f"0 * {DIVIDED}", "c != 0", True),
    ("array_step_undefined", "0 * x", f"0 * {DIVIDED}", None, False),
    # With a loop over the entries.
    (
        "with_fori",
        "anp.sum(x) + 5",
        "lax.fori_loop(0, x.shape[0], lambda i, s: s + x[i], 0) + "
        + loop("s < 5", "s + 1"),
        None,
        True,
    ),
)
INVARIANTS = {
    "total": "lambda s, x, y, c, d: s[1] == s[0] * c",
    "total_wrong_hint": "lambda s, x, y, c, d: s[1] == s[0]",
    "total_wrong": "lambda s, x, y, c, d: s[1] == s[0] * c",
    "tenfold": "lambda s, x, y, c, d: s[1] == s[0] * x",
    "tenfold_wrong": "lambda s, x, y, c, d: s[1] == s[0] * x",
    "sqrt": "lambda s, x, y, c, d: (s > 0, s * s >= c, s <= c + 1)",
    "sqrt_unguarded": "lambda s, x, y, c, d: (s > 0, s * s >= c, s <= c + 1)",
}
DECREASES = {
    "stuck": "lambda s, x, y, c, d: 10 - s",
    "away": "lambda s, x, y, c, d: s + 100",
    "shrinking": "lambda s, x, y, c, d: 100 * (1 - s)",
    "by_d": "lambda s, x, y, c, d: (c - s) / d",
    "by_d_unguarded": "lambda s, x, y, c, d: (c - s) / d",
    "halving": "lambda s, x, y, c, d: 2 * s",
    # A step takes away 3/4 of the sum of squares.
    "small": "lambda s, x, y, c, d: 4 * anp.sum(s**2) / 3",
    "smaller": "lambda s, x, y, c, d: 4 * anp.sum(s**2) / 3",
    # A step from s to s - (s**2 - c) / (2 * s) drops by more than d / (2 * s).
    "sqrt": "lambda s, x, y, c, d: s * 2 * (c + 1) / d",
    "sqrt_unguarded": "lambda s, x, y, c, d: s * 2 * (c + 1) / d",
}
# Loops that never stop have no exact value.
ENDLESS = (
    "stuck",
    "away",
    "shrinking",
    "stuck_unused",
    "by_d_unguarded",
)


class WhileClaims(Claims, unittest.TestCase):
    CLAIMS = CLAIMS
    INVARIANTS = INVARIANTS
    DECREASES = DECREASES
    ENDLESS = ENDLESS


SOURCE = """
def guard(c, d):
    return (c > 0) & (d > 0)

@ax.spec
def within(c: ax.Real, d: ax.Real):
    return anp.where(d > 0, 1, 0)

@ax.implements(within, requires=guard)
def newton(c, d):
    def running(s):
        return s * s - c > d

    def step(s):
        return (s + c / s) / 2

    root = lax.while_loop(running, step, c + 1)
    return anp.where(anp.abs(root * root - c) <= d, 1, 0)

def drained(x):
    k, total = lax.while_loop(lambda s: s[0] > 0, lambda s: (s[0] - 1, s[1] + x), (3, x))
    return total - k

def halved(x):
    return lax.while_loop(lambda s: s >= 1, lambda s: s / 2, x)
"""


class Core(unittest.TestCase):
    def loop(self, step, kind="value", output=None):
        s = Var("s", REAL)
        c = INPUTS[2]
        return While(
            (s,), Binary("lt", s, c), (Constant(0),), step(s), output or s, kind
        )

    def test_scope(self):
        c, d = INPUTS[2:]
        node = self.loop(lambda s: Binary("add", s, d))
        self.assertEqual(free_vars(node), frozenset((c, d)))
        moved = substitute(node, {d: Constant(1)})
        self.assertEqual(free_vars(moved), frozenset((c,)))
        self.assertEqual(evaluate(moved, {c: F(5, 2)}), 3)

    def test_sorts(self):
        s, c = Var("s", REAL), INPUTS[2]
        go = Binary("lt", s, c)
        for states, condition, init, step, output, kind in (
            ((s,), c, (c,), s, s, "value"),
            ((s,), go, (c, c), s, s, "value"),
            ((s,), go, (s,), s, s, "value"),
            ((s,), go, (c,), go, s, "value"),
            ((s,), go, (c,), s, s, "always"),
            ((s,), go, (c,), s, go, "never"),
            ((), go, (), s, s, "value"),
        ):
            with self.assertRaises(TypeError):
                While(states, condition, init, step, output, kind)

    def test_obligations(self):
        """A loop must stop, and its steps be defined while the condition holds."""
        c = INPUTS[2]
        plain = self.loop(lambda s: Binary("add", s, Constant(1)))
        (stops,) = obligations(plain)
        self.assertEqual((stops.kind, stops.sort), ("stops", BOOL))
        partial = self.loop(lambda s: Binary("div", c, s))
        always, stops = obligations(partial)
        self.assertEqual((always.kind, stops.kind), ("always", "stops"))
        self.assertFalse(evaluate(always, {c: F(1)}))

    def test_no_value(self):
        """Exact evaluation gives up on a loop that does not stop."""
        endless = self.loop(lambda s: s)
        with self.assertRaises(RuntimeError):
            evaluate(endless, {INPUTS[2]: F(1)})


class Loops(unittest.TestCase):
    def test_plain_python(self):
        self.assertEqual(lax.while_loop(lambda s: s < 5, lambda s: s + 2, 0), 6)

    def test_rejected(self):
        for text in (
            "lax.while_loop(lambda s: s, lambda s: s, c)",
            "lax.while_loop(lambda s: s < c, lambda s: (s, s), 0)",
            "lax.while_loop(lambda s: s[0] < c, lambda s: s[0] + 1, (0, 0))",
            "lax.while_loop(lambda s: s[0] < c, lambda s: (s[0] + 1,), (0, 0))",
            "lax.while_loop(lambda s: s < c, lambda s: s + 1, x)",
        ):
            f = load("rejected", f"def f(x, c):\n    return {text}\n")["f"]
            for read in (capture, from_source):
                with self.assertRaises((TypeError, ValueError), msg=(text, read)):
                    read(f, INPUTS[::2])

    def test_hints(self):
        c, d = INPUTS[2:]
        stepped = capture(
            lambda c, d: lax.while_loop(lambda s: s < c, lambda s: s + d, 0), (c, d)
        )
        opaque = capture(
            lambda c, d: lax.while_loop(lambda s: s != c, lambda s: s + d, 0), (c, d)
        )
        zero = capture(lambda c, d: 0 * c, (c, d))

        def drops(s, c, d):
            return c - s

        with self.assertRaisesRegex(ValueError, "decreases="):
            ax.verify(opaque, against=zero)
        with self.assertRaisesRegex(ValueError, "1 loops with a condition"):
            ax.verify(stepped, against=zero, decreases=(drops, drops))
        with self.assertRaisesRegex(TypeError, "real number"):
            ax.verify(stepped, against=zero, decreases=lambda s, c, d: s < c)
        with self.assertRaisesRegex(TypeError, "no loop"):
            ax.verify(zero, against=zero, decreases=drops)
        with self.assertRaisesRegex(TypeError, "function"):
            ax.verify(stepped, against=zero, decreases=1)

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_kernel_stops_on_invalid_values(self):
        """A step outside its domain ends the checked kernel."""
        scope = load(
            "invalid",
            """
@ax.spec
def zero(c: ax.Real):
    return 0 * c

@ax.implements(zero)
def implementation(c):
    return 0 * lax.while_loop(lambda s: s < 1, lambda s: s - 1 / c, 0)
""",
        )
        valid, _ = ax.jit(scope["implementation"]).checked(0.0)
        self.assertFalse(bool(valid))

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_kernel_with_invalid_start(self):
        """What a loop starts from can be invalid already, also in another loop."""
        scope = load(
            "invalid_start",
            """
@ax.spec
def same(x: ax.Vector["n"], c: ax.Real):
    return x

@ax.implements(same)
def once(x, c):
    return lax.while_loop(lambda s: anp.sum(s) > 0, lambda s: s, x / c)

@ax.implements(same)
def nested(x, c):
    def body(i, s):
        return lax.while_loop(lambda s: anp.sum(s) > 0, lambda s: s, s / c)
    return lax.fori_loop(0, x.shape[0], body, x)
""",
        )
        for name in ("once", "nested"):
            with self.subTest(name):
                valid, _ = ax.jit(scope[name]).checked([1.0], 0.0)
                self.assertFalse(bool(valid))

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_loops_that_share_steps(self):
        """The order of the states matters, also with the same condition and step."""
        import jax.numpy as jnp

        from axiom.backends.jax_program import build
        from axiom.numerical import ScalarPolicy, lower

        a, b, x, y = (Var(name, REAL) for name in "abxy")
        more = Binary("lt", Constant(0), a)
        step = Tuple((Binary("mul", Constant(0), a), b))
        first = While((a, b), more, (x, y), step, a)
        second = While((b, a), more, (x, y), step, b)
        both = Binary("sub", first, second)
        program = Program((x, y), both)
        self.assertEqual(evaluate(both, {x: F(1), y: F(-1)}), -1)
        self.assertEqual(
            build(lower(program, ScalarPolicy()))(*jnp.float32([1, -1]))[1], -1
        )

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_source_claims(self):
        newton = load("newton", SOURCE)["newton"]
        hints = {
            "invariant": lambda s, c, d: (s > 0, s * s >= c, s <= c + 1),
            "decreases": lambda s, c, d: s * 2 * (c + 1) / d,
        }
        report = ax.verify(newton, **hints)
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1500:])
        self.assertIn("stops_measure", report.source)
        self.assertEqual(ax.verify(newton).status, "UNKNOWN")

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_meaning(self):
        """The Lean terms compute the values of the exact evaluator."""
        x = Var("x", REAL)
        scope = load("definitions", SOURCE)
        for name, steps in (("drained", 3), ("halved", 2)):
            body = from_source(scope[name], (x,)).body
            value = evaluate(body, {x: F(3)})
            for shown, sign in ((value, "="), (value + 1, "≠")):
                source = f"""{render(body, (x,))}
theorem final_eq {{α : Type}} {{c : α → Prop}} {{a : α}} {{f : α → α}} (k : ℕ)
    (hk : ¬ c (AxiomLoop.iter a f k)) (h : ∀ j, j < k → c (AxiomLoop.iter a f j)) :
    AxiomLoop.final c a f = AxiomLoop.iter a f k := by
  classical
  have hs : ∃ k, ¬ c (AxiomLoop.iter a f k) := ⟨k, hk⟩
  have e : Nat.find hs = k :=
    (Nat.find_eq_iff hs).mpr ⟨hk, fun j hj => not_not.mpr (h j hj)⟩
  simp only [AxiomLoop.final, hs, dite_true]
  rw [e]
theorem meaning : result 3 {sign} ({shown.numerator} / {shown.denominator} : ℝ) := by
  have steps0 {{α : Type}} (a : α) f : AxiomLoop.iter a f 0 = a := rfl
  have steps1 {{α : Type}} (a : α) f : AxiomLoop.iter a f 1 = f a := rfl
  have steps2 {{α : Type}} (a : α) f : AxiomLoop.iter a f 2 = f (f a) := rfl
  have steps3 {{α : Type}} (a : α) f : AxiomLoop.iter a f 3 = f (f (f a)) := rfl
  unfold result
  dsimp only
  rw [final_eq {steps}]
  · norm_num [steps2, steps3]
  · norm_num [steps2, steps3]
  · intro j hj
    have cases : j = 0 ∨ j = 1 ∨ j = 2 := by omega
    rcases cases with rfl | rfl | rfl <;> first | omega | norm_num [steps0, steps1, steps2]
#print axioms meaning
"""
                report = run_lean(source, "meaning")
                self.assertEqual(report.status, "PROVED", report.diagnostics[-1500:])


if __name__ == "__main__":
    unittest.main()
