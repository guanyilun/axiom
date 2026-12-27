"""fori_loop and scan: written out for literal counts, proved by induction for n."""

import os
import unittest
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.backends.exact import evaluate
from axiom.backends.lean import render
from axiom.core import (
    BOOL,
    REAL,
    At,
    Below,
    Binary,
    Constant,
    Length,
    Loop,
    Product,
    Tuple,
    Var,
    Vector,
    free_vars,
    obligations,
    substitute,
    walk,
)
from axiom.frontends.loops import read_invariant
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.lean import run_lean

from .claims import INPUTS, Claims, F, load

SIZE = "x.shape[0]"


def loop(body, init="0", over=SIZE):
    return f"lax.fori_loop(0, {over}, lambda i, s: {body}, {init})"


MEAN = loop("s + (x[i] - s) / (i + 1)")
CLAIMS = (
    # Loops that add a term or multiply by a factor per step.
    ("sum", "anp.sum(x)", loop("s + x[i]"), None, True),
    ("sum_wrong_start", "anp.sum(x)", loop("s + x[i]", "1"), None, False),
    ("sum_wrong_term", "anp.sum(x)", loop("s + x[i] * x[i]"), None, False),
    ("dot", "x @ y", loop("x[i] * y[i] + s", over="anp.size(x)"), None, True),
    ("from_c", "anp.sum(x) + c", loop("s + x[i]", "c"), None, True),
    ("count", "anp.size(x)", loop("s + 1"), None, True),
    (
        "mean_square",
        "anp.mean(x * x)",
        loop("s + x[i] * x[i]") + " / x.shape[0]",
        "anp.size(x) > 0",
        True,
    ),
    (
        "mean_square_empty",
        "anp.mean(x * x)",
        loop("s + x[i] * x[i]") + " / x.shape[0]",
        None,
        False,
    ),
    (
        "outer_vector",
        "anp.sum(x) * anp.sum(y)",
        loop("s + anp.sum(x) * y[i]"),
        None,
        True,
    ),
    ("exponentials", "anp.sum(anp.exp(x))", loop("s + anp.exp(x[i])"), None, True),
    # Every step must be defined.
    ("reciprocals", "anp.sum(1 / x)", loop("s + 1 / x[i]"), "anp.all(x != 0)", True),
    ("reciprocals_zero", "anp.sum(1 / x)", loop("s + 1 / x[i]"), None, False),
    ("unused_quotient", "0", loop("s + 0 * (1 / x[i])"), "anp.all(x > 0)", True),
    ("unused_quotient_zero", "0", loop("s + 0 * (1 / x[i])"), None, False),
    ("index_quotient", "0", loop("s + 0 * (1 / i)"), None, False),
    # Recurrences, whose invariant is the reference on the entries so far.
    ("running_mean", "anp.mean(x)", MEAN, "anp.size(x) > 0", True),
    ("running_mean_empty", "anp.mean(x)", MEAN, None, False),
    (
        "running_mean_wrong",
        "anp.mean(x)",
        loop("s + (x[i] - s) / (i + 2)"),
        "anp.size(x) > 0",
        False,
    ),
    # A step's condition can follow from the invariant of the state.
    (
        "state_quotient",
        "anp.size(x)",
        loop("s + (s + 1) / (s + 1)"),
        None,
        True,
    ),
    ("state_quotient_zero", "anp.size(x)", loop("s + s / s"), None, False),
    ("last_wins", "anp.sum(x)", loop("x[i]"), None, False),
    # Invariants stated by the caller.
    ("stated", "anp.mean(x)", MEAN, "anp.size(x) > 0", True),
    ("stated_wrong", "anp.mean(x)", MEAN, "anp.size(x) > 0", False),
    ("stated_weak", "anp.mean(x)", MEAN, "anp.size(x) > 0", False),
    (
        "pair",
        "anp.mean(x)",
        loop("(s[0] + x[i], s[1] + 1)", "(0, 0)") + "[0] / anp.size(x)",
        "anp.size(x) > 0",
        True,
    ),
    # Loops in both programs.
    ("horner", loop("s * c + x[i]"), loop("x[i] + c * s"), None, True),
    ("horner_wrong", loop("s * c + x[i]"), loop("s * d + x[i]"), None, False),
    (
        "nested",
        loop("s + y[i] * lax.fori_loop(0, i, lambda j, t: t + x[j], 0)"),
        loop("s + lax.fori_loop(0, i, lambda j, t: t + x[j] * y[i], 0)"),
        None,
        True,
    ),
    # scan
    (
        "scan_sum",
        "anp.sum(x)",
        "lax.scan(lambda s, a: (s + a, None), 0, x)[0]",
        None,
        True,
    ),
    (
        "scan_dot",
        "x @ y",
        "lax.scan(lambda s, a: (s + a[0] * a[1], None), 0, (x, y))[0]",
        None,
        True,
    ),
    (
        "scan_totals",
        "lax.scan(lambda s, a: (s + c * a, s + c * a), 0, x)[1]",
        "c * lax.scan(lambda s, a: (s + a, s + a), 0, x)[1]",
        None,
        True,
    ),
    (
        "scan_totals_shifted",
        "lax.scan(lambda s, a: (s + a, s + a), 0, x)[1]",
        "lax.scan(lambda s, a: (s + a, s), 0, x)[1]",
        None,
        False,
    ),
    (
        "scan_map",
        "x * x + y",
        "lax.scan(lambda s, a: (s, a[0] ** 2 + a[1]), 0, (x, y))[1]",
        None,
        True,
    ),
    # The output that is not returned is computed too.
    (
        "scan_unused",
        "0",
        "lax.scan(lambda s, a: (s, 1 / a), 0, x)[0]",
        "anp.all(x > 0)",
        True,
    ),
    (
        "scan_unused_zero",
        "0",
        "lax.scan(lambda s, a: (s, 1 / a), 0, x)[0]",
        None,
        False,
    ),
    # Literal counts are written out.
    ("cube", "c ** 3", "lax.fori_loop(0, 3, lambda i, s: s * c, 1)", None, True),
    ("cube_wrong", "c ** 3", "lax.fori_loop(0, 4, lambda i, s: s * c, 1)", None, False),
    ("indices", "c + 9", "lax.fori_loop(2, 5, lambda i, s: s + i, c)", None, True),
    ("no_steps", "c", "lax.fori_loop(3, 1, lambda i, s: s * d, c)", None, True),
)
INVARIANTS = {
    "stated": "lambda i, s, x, y, c, d: s * i == anp.sum(x[:i])",
    "stated_wrong": "lambda i, s, x, y, c, d: s == anp.sum(x[:i])",
    "stated_weak": "lambda i, s, x, y, c, d: i >= 0",
    "pair": "lambda i, s, x, y, c, d: (s[0] == anp.sum(x[:i]), s[1] == i)",
}

DEFINITIONS = '''
def running(x):
    n = x.shape[0]

    def body(i, s):
        """Add the next entry."""
        mean, count = s
        count = count + 1
        return mean + (x[i] - mean) / count, count

    mean, count = lax.fori_loop(0, n, body, (0, 0))
    return mean + 0 * count


def newton(c):
    steps = 3

    def body(i, s):
        t = c / s
        return (s + t) / 2

    s = lax.fori_loop(0, steps, body, 1)
    return s


def outputs(x):
    def body(s, a):
        t = s + a
        return t, (t * t, a)

    s, (squares, same) = lax.scan(body, 0, x)
    return squares + s * same


def triangle(x):
    return lax.fori_loop(
        0, anp.size(x), lambda i, s: s + lax.fori_loop(0, i, lambda j, t: t + x[j] * i, 0), 0
    )
'''

FIXED = """
@ax.spec
def reference(a: ax.Vector[3], M: ax.Matrix[2, 2], c: ax.Real):
    return {reference}

@ax.implements(reference)
def implementation(a, M, c):
    two = 2

    def add(i, s):
        t = a[i] * a[i]
        return s + t

    return {implementation}
"""
FIXED_CLAIMS = (
    ("a @ a", "lax.fori_loop(0, 3, add, 0)", "PROVED"),
    ("a @ a", "lax.fori_loop(0, len(a), add, 0)", "PROVED"),
    ("a @ a", "lax.fori_loop(0, two, add, 0)", "REFUTED"),
    ("a[1] - a[0] + a[2] - a[1]", "lax.fori_loop(0, 2, lambda i, s: s + a[i + 1] - a[i], 0)", "PROVED"),
    ("anp.sum(M)", "lax.fori_loop(0, M.shape[0], lambda i, s: s + M[i, 0] + M[i, 1], 0)", "PROVED"),
    ("anp.stack((a[0], a[0] + a[1], a[0] + a[1] + a[2]))", "lax.scan(lambda s, x: (s + x, s + x), 0, a)[1]", "PROVED"),
    ("anp.stack((a[0], a[0] + a[1], a[0] + a[1] + a[2]))", "lax.scan(lambda s, x: (s + x, s), 0, a)[1]", "REFUTED"),
    # A step's result is computed even if the next step ignores it.
    ("a[2]", "lax.fori_loop(0, 3, lambda i, s: a[i] + 0 * (1 / a[0]), 0)", "UNKNOWN"),
)  # fmt: skip


class Core(unittest.TestCase):
    def setUp(self):
        self.x, self.c = INPUTS[0], INPUTS[2]
        self.i, self.s = Var("i", Below("n")), Var("s", REAL)

    def loop(self, step, output=None, **fields):
        parts = {"stop": Length(self.x), "init": (Constant(0),), **fields}
        output = self.s if output is None else output
        return Loop(self.i, (self.s,), step=step, output=output, **parts)

    def test_sorts(self):
        step = Binary("add", self.s, At(self.x, self.i))
        self.assertIs(self.loop(step).sort, REAL)
        self.assertEqual(self.loop(step, each=True).sort, Vector("n"))
        self.assertIs(
            self.loop(step, Binary("lt", self.s, self.c), each=True).sort, BOOL
        )
        self.assertEqual(Tuple((self.s, self.c)).sort, Product((REAL, REAL)))
        for wrong in (
            lambda: self.loop(self.x),
            lambda: self.loop(step, init=(self.x,)),
            lambda: self.loop(step, init=(self.s,)),
            lambda: self.loop(step, stop=self.c),
            lambda: self.loop(step, stop=self.i),
            lambda: self.loop(step, stop=Var("j", Below("n")), each=True),
            lambda: self.loop(step, Binary("mul", At(self.x, self.i), self.s)),
            lambda: self.loop(Tuple((self.s, self.s))),
            lambda: At(self.x, self.c),
            lambda: At(Var("a", Vector(3)), self.i),
            # An index below one size cannot read an axis of another.
            lambda: At(Var("y", Vector("m")), self.i),
            lambda: self.loop(step, stop=Length(Var("y", Vector("m")))),
            lambda: self.loop(step, stop=Length(Var("a", Vector(3)))),
        ):
            with self.assertRaises(TypeError):
                wrong()

    def test_scope(self):
        node = self.loop(Binary("mul", self.s, self.c))
        self.assertEqual(free_vars(node), {self.x, self.c})
        d = Var("d", REAL)
        self.assertEqual(
            substitute(node, {self.c: d}), self.loop(Binary("mul", self.s, d))
        )
        self.assertEqual(substitute(node, {self.s: d}), node)
        with self.assertRaises(ValueError):
            substitute(node, {self.c: self.s})

    def test_obligations(self):
        quotient = Binary("div", self.s, At(self.x, self.i))
        nonzero = Binary("ne", At(self.x, self.i), Constant(0))
        self.assertEqual(
            obligations(self.loop(quotient)),
            (self.loop(quotient, nonzero, each=True),),
        )


class Capture(unittest.TestCase):
    x, y, c, _ = INPUTS

    def test_conditions_per_step(self):
        """They are an array in Python, not one condition on all steps."""
        source = """
def signs(x):
    return anp.where(lax.scan(lambda s, a: (s + a, a > 0), 0, x)[1], 1, 0)
"""
        signs = load("signs", source)["signs"]
        for reader in (capture, from_source):
            with self.assertRaisesRegex(TypeError, "numbers at each step"):
                reader(signs, (self.x,))

    def test_definitions(self):
        scope = load("definitions", DEFINITIONS)
        x = (F(1), F(4), F(-2))
        expected = {
            "running": (self.x, x, F(1)),
            "newton": (self.c, F(4), F(3281, 1640)),
            "outputs": (self.x, x, (F(1 + 3), F(25 + 12), F(9 - 6))),
            "triangle": (self.x, x, F(1 * 1 + 2 * 5)),
        }
        for name, (var, value, result) in expected.items():
            for program in (
                capture(scope[name], (var,)),
                from_source(scope[name], (var,)),
            ):
                self.assertEqual(
                    evaluate(program.body, {var: value}),
                    result,
                    name,
                )

    def test_bodies_are_closed(self):
        kept = []

        def body(i, s):
            kept.append(s)
            return s + 1

        def leak(x):
            lax.fori_loop(0, x.shape[0], body, 0)
            return kept[0] + 1

        with self.assertRaises(TypeError):
            capture(leak, (self.x,))

    def test_unsupported(self):
        n = SIZE
        for text in (
            f"lax.fori_loop(1, {n}, lambda i, s: s, 0)",
            "lax.fori_loop(0, c, lambda i, s: s, 0)",
            f"lax.fori_loop(0, {n}, lambda i, s: s + x[c], 0)",
            f"lax.fori_loop(0, {n}, lambda i, s: s + x[i + 1], 0)",
            f"lax.fori_loop(0, {n}, lambda i, s: s + c[i], 0)",
            f"lax.fori_loop(0, {n}, lambda i, s: s + anp.sum(x[:i]), 0)",
            f"lax.fori_loop(0, {n}, lambda i, s: s, x > 0)",
            f"lax.fori_loop(0, {n}, lambda i, s: x, 0)",
            f"lax.fori_loop(0, {n}, lambda i, s: (s, s), 0)",
            f"lax.fori_loop(0, {n}, lambda i, s: s, (0, 0))[2]",
            f"lax.fori_loop(0, {n}, lambda i: 0, 0)",
            "lax.fori_loop(0, 2000, lambda i, s: s, 0)",
            "lax.fori_loop(0, 2.5, lambda i, s: s, 0)",
            "lax.scan(lambda s, a: s + a, 0, x)[0]",
            "lax.scan(lambda s, a: (s, a), 0, c)[0]",
            "x.shape[1]",
            "x[c]",
        ):
            scope = load("bad", f"def bad(x, c):\n    return {text}\n")
            for read in (capture, from_source):
                with (
                    self.subTest(text=text, read=read.__name__),
                    self.assertRaises((TypeError, ValueError, IndexError)),
                ):
                    read(scope["bad"], (self.x, self.c))

    def test_invariants(self):
        total = capture(
            lambda x: lax.fori_loop(0, x.shape[0], lambda i, s: s + x[i], 0), (self.x,)
        )
        plain = capture(anp.sum, (self.x,))

        def holds(i, s, x):
            return s == anp.sum(x[:i])

        for program, invariant, error in (
            (plain, holds, TypeError),
            (total, (holds, holds), ValueError),
            (total, "s == 0", TypeError),
            (total, lambda i, s, x: s, TypeError),
            (total, lambda i, s, x: anp.sum(x[:s]) == 0, TypeError),
            (total, lambda i, s, x: anp.sum(x[1:i]) == 0, TypeError),
        ):
            with self.subTest(error=error), self.assertRaises(error):
                ax.verify(program, against=plain, invariant=invariant)
        with self.assertRaises(TypeError):
            ax.verify(lambda x: x, ensures=lambda x, r: r >= x, invariant=holds)
        # The entries so far are accepted, alone and in arithmetic.
        loop = next(e for e in walk(total.body) if isinstance(e, Loop))
        for invariant in (holds, lambda i, s, x: s == anp.sum(2 * x[:i]) / 2):
            _, _, claim = read_invariant(invariant, loop, total.inputs)
            self.assertEqual(claim.sort, BOOL)


class Loops(Claims, unittest.TestCase):
    CLAIMS = CLAIMS
    INVARIANTS = INVARIANTS

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_outside_programs(self):
        import jax
        import jax.numpy as jnp

        def total(x):
            return lax.fori_loop(0, 3, lambda i, s: s + x[i], 0.0)

        def totals(x):
            return lax.scan(lambda s, a: (s + a, s + a), 0.0, x)

        x = jnp.asarray([1.0, 4.0, -2.0])
        self.assertEqual(float(jax.jit(total)(x)), 3)
        self.assertEqual(total((1.0, 4.0, -2.0)), 3)
        self.assertEqual(jax.jit(totals)(x)[1].tolist(), [1, 5, 3])
        self.assertEqual(totals((1.0, 4.0, -2.0)), (3, (1, 5, 3)))

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_gradient(self):
        import jax
        import numpy as np

        scope = load(
            "grad",
            """
@ax.spec
def mean(x: ax.Vector["n"]):
    return anp.mean(x)

@ax.implements(mean)
def running(x):
    return lax.fori_loop(0, x.shape[0], lambda i, s: s + (x[i] - s) / (i + 1), 0)
""",
        )
        kernel = ax.jit(scope["running"])
        x = np.array([1.0, 4.0, -2.0], np.float32)
        np.testing.assert_allclose(jax.grad(kernel)(x), np.full(3, 1 / 3), rtol=1e-5)

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_fixed_values(self):
        import numpy as np

        a, m = np.array([1.0, 4.0, -2.0]), np.array([[1.0, 2.0], [3.0, 5.0]])
        for k, (reference, implementation, status) in enumerate(FIXED_CLAIMS):
            scope = self.fixed(k, reference, implementation)
            left, right = (
                np.asarray(ax.jit(scope[f])(a, m, 2.0))
                for f in ("implementation", "same")
            )
            self.assertEqual(np.allclose(left, right), status != "REFUTED", k)

    @staticmethod
    def fixed(k, reference, implementation):
        text = FIXED.format(reference=reference, implementation=implementation)
        text += f"""
@ax.implements(reference)
def same(a, M, c):
    return {reference}
"""
        return load(f"fixed{k}", text)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_fixed_claims(self):
        for k, (reference, implementation, status) in enumerate(FIXED_CLAIMS):
            with self.subTest(implementation):
                scope = self.fixed(k, reference, implementation)
                report = ax.verify(scope["implementation"])
                self.assertEqual(report.status, status, report.diagnostics[-1500:])

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_source_claims(self):
        text = """
def guard(x):
    return anp.size(x) > 0

@ax.spec
def mean(x: ax.Vector["n"]):
    return anp.mean(x)

@ax.implements(mean, requires=guard)
def running(x):
    def body(i, s):
        return s + (x[i] - s) / (i + 1)

    return lax.fori_loop(0, x.shape[0], body, 0)
"""
        running = load("source", text)["running"]
        invariant = INVARIANTS["stated"].replace(", y, c, d", "")
        stated = eval(invariant, {"anp": anp})
        self.assertEqual(ax.verify(running).status, "PROVED")
        report = ax.verify(running, invariant=stated)
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1500:])
        self.assertIn("run_induct", report.source)
        self.assertEqual(
            ax.verify(running, invariant=lambda i, s, x: s == 0).status, "UNKNOWN"
        )

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_meaning(self):
        """The Lean terms compute the values of the exact evaluator."""
        x = INPUTS[0]
        point = {x: (F(1), F(4), F(-2))}
        scope = load("definitions", DEFINITIONS)
        for name in ("running", "triangle"):
            body = from_source(scope[name], (x,)).body
            value = evaluate(body, point)
            for shown, sign in ((value, "="), (value + 1, "≠")):
                source = f"""{render(body, (x,))}
theorem meaning : result 3 ![1, 4, -2] {sign} ({shown.numerator} / {shown.denominator} : ℝ) := by
  have steps0 {{α : Type}} (a : α) f : AxiomLoop.run 0 a f = a := rfl
  have steps1 {{α : Type}} (a : α) f : AxiomLoop.run 1 a f = f 0 a := rfl
  have steps2 {{α : Type}} (a : α) f : AxiomLoop.run 2 a f = f 1 (f 0 a) := rfl
  have steps3 {{α : Type}} (a : α) f : AxiomLoop.run 3 a f = f 2 (f 1 (f 0 a)) := rfl
  norm_num [result, steps0, steps1, steps2, steps3, AxiomLoop.get]
#print axioms meaning
"""
                report = run_lean(source, "meaning")
                self.assertEqual(report.status, "PROVED", report.diagnostics[-1500:])


if __name__ == "__main__":
    unittest.main()
