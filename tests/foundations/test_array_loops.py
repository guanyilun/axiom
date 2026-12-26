"""Loops that carry arrays with named sizes and update them at the loop's index."""

import os
import unittest
from importlib.util import find_spec

import axiom as ax
from axiom import lax
from axiom.backends.exact import evaluate
from axiom.core import BOOL, REAL, Loop, Matrix, Var, Vector, walk
from axiom.frontends.loops import read_invariant
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture

from .claims import Claims, F, load

INPUTS = (
    Var("x", Vector("n")),
    Var("y", Vector("n")),
    Var("A", Matrix("n", "m")),
    Var("w", Vector("m")),
    Var("c", REAL),
)
POINTS = (
    (
        (F(1), F(4)),
        (F(2), F(-1)),
        ((F(1), F(2), F(3)), (F(-1), F(0), F(5))),
        (F(1), F(3), F(-2)),
        F(3),
    ),
    ((F(-2),), (F(5),), ((F(1), F(2)),), (F(2), F(7)), F(0)),
)


def fill(body, init="anp.zeros_like(x)", over="x.shape[0]"):
    return f"lax.fori_loop(0, {over}, lambda i, s: {body}, {init})"


ROWS, COLUMNS = "A.shape[0]", "A.shape[1]"
RUNNING = fill("(s[0] + x[i], s[1].at[i].set(s[0] + x[i]))", "(0, anp.zeros_like(x))")
CLAIMS = (
    # One entry per step.
    ("scale", "c * x", fill("s.at[i].set(c * x[i])"), None, True),
    ("scale_wrong", "c + x", fill("s.at[i].set(c * x[i])"), None, False),
    ("copy", "x", fill("s.at[i].set(x[i])", "y"), None, True),
    ("constant", "anp.ones_like(x)", fill("s.at[i].set(1)", "x"), None, True),
    ("in_place", "c * x + 1", fill("s.at[i].set(c * s[i] + 1)", "x"), None, True),
    ("multiply", "c * x", fill("s.at[i].multiply(c)", "x"), None, True),
    ("add", "x + y", fill("s.at[i].add(y[i])", "x"), None, True),
    ("add_wrong_start", "x + y", fill("s.at[i].add(y[i])", "y"), None, False),
    ("function", "anp.exp(x)", fill("s.at[i].set(anp.exp(x[i]))"), None, True),
    (
        "clip",
        "anp.where(x > 0, x, 0)",
        fill("s.at[i].set(anp.where(x[i] > 0, x[i], 0))"),
        None,
        True,
    ),
    (
        "total",
        "c * anp.sum(x)",
        f"anp.sum({fill('s.at[i].set(c * x[i])')})",
        None,
        True,
    ),
    ("twice", "2 * c * x", f"2 * {fill('s.at[i].set(c * x[i])')}", None, True),
    # Every step must be defined, also where it reads the array itself.
    ("quotient", "x / y", fill("s.at[i].set(x[i] / y[i])"), "anp.all(y != 0)", True),
    ("quotient_zero", "x / y", fill("s.at[i].set(x[i] / y[i])"), None, False),
    ("reciprocal", "1 / x", fill("s.at[i].set(1 / s[i])", "x"), "anp.all(x > 0)", True),
    ("reciprocal_zero", "1 / x", fill("s.at[i].set(1 / s[i])", "x"), None, False),
    # An entry other than the loop's own.
    ("first", "0 * x", fill("s.at[0].set(0)", "x"), "anp.size(x) > 0", False),
    # Rows and columns.
    ("rows", "c * A", fill("s.at[i].set(c * A[i])", "0 * A", ROWS), None, True),
    ("clear", "0 * A", fill("s.at[i].set(0)", "A", ROWS), None, True),
    ("columns", "c * A", fill("s.at[:, i].multiply(c)", "A", COLUMNS), None, True),
    ("columns_wrong", "A", fill("s.at[:, i].multiply(c)", "A", COLUMNS), None, False),
    ("apply", "A @ w", fill("s.at[i].set(A[i] @ w)"), None, True),
    ("row_sums", "anp.sum(A, axis=1)", fill("s.at[i].set(anp.sum(A[i]))"), None, True),
    # A whole array per step.
    (
        "by_columns",
        "A @ w",
        fill("s + w[i] * A[:, i]", "anp.zeros_like(x)", COLUMNS),
        None,
        True,
    ),
    (
        "by_columns_wrong",
        "A @ w",
        fill("s + A[:, i]", "anp.zeros_like(x)", COLUMNS),
        None,
        False,
    ),
    ("by_rows", "x @ A", fill("s + x[i] * A[i]", "0 * w", ROWS), None, True),
    ("repeat", "A + anp.size(x) * c * A", fill("s + c * A", "A"), None, True),
    (
        "scan_rows",
        "x @ A",
        "lax.scan(lambda s, a: (s + a[0] * a[1], None), 0 * w, (x, A))[0]",
        None,
        True,
    ),
    # A running value beside the array needs an invariant.
    ("running", "anp.cumsum(x)", RUNNING + "[1]", None, True),
    ("running_wrong", "anp.cumsum(x)", RUNNING + "[1]", None, False),
    ("running_weak", "anp.cumsum(x)", RUNNING + "[1]", None, False),
    ("running_total", "anp.sum(anp.cumsum(x))", f"anp.sum({RUNNING}[1])", None, True),
    (
        "running_before",
        "anp.cumsum(x) - x",
        fill("(s[0] + x[i], s[1].at[i].set(s[0]))", "(0, y)") + "[1]",
        None,
        True,
    ),
    (
        "running_product",
        "anp.cumprod(x)",
        fill("(s[0] * x[i], s[1].at[i].set(s[0] * x[i]))", "(1, x)") + "[1]",
        None,
        True,
    ),
    (
        "two_arrays",
        "x * y + c",
        fill("(s[0].at[i].set(x[i] * y[i]), s[1].at[i].set(x[i] * y[i] + c))", "(x, y)")
        + "[1]",
        None,
        True,
    ),
    (
        "rows_and_count",
        "c * A",
        fill("(s[0] + 1, s[1].at[i].set(c * A[i]))", "(0, A)", ROWS) + "[1]",
        None,
        True,
    ),
    (
        "rest_unchanged",
        "c * x",
        fill("(s[0] + 1, s[1].at[i].multiply(c))", "(0, x)") + "[1]",
        None,
        True,
    ),
    (
        "rest_overwritten",
        "c * x",
        fill("(s[0] + 1, (0 * s[1]).at[i].set(c * x[i]))", "(0, x)") + "[1]",
        None,
        False,
    ),
    (
        "whole_array",
        "anp.size(y) * x",
        fill("(s[0] + 1, s[1] + x)", "(0, 0 * x)", "anp.size(y)") + "[1]",
        None,
        True,
    ),
    (
        "defined_by_invariant",
        "x / (1 + anp.cumsum(x * x))",
        fill(
            "(s[0] + x[i] ** 2, s[1].at[i].set(x[i] / (1 + s[0] + x[i] ** 2)))",
            "(0, y)",
        )
        + "[1]",
        None,
        True,
    ),
    # Loops one after the other, and in the reference.
    (
        "two_loops",
        "c * x + y",
        fill("s.at[i].add(y[i])", fill("s.at[i].set(c * x[i])")),
        None,
        True,
    ),
    (
        "both",
        fill("s.at[i].set(x[i] + y[i])"),
        fill("s.at[i].add(x[i])", "y"),
        None,
        True,
    ),
    ("largest", "anp.maximum(x, 0)", fill("s.at[i].max(0)", "x"), None, True),
    (
        "nonnegative",
        "anp.ones_like(x)",
        f"anp.where({fill('s.at[i].set(x[i] ** 2)', 'y')} >= 0, 1, 0)",
        None,
        True,
    ),
)
_TOTAL = "s[0] == anp.sum(x[:i])"
_HINT = "lambda i, s, x, y, A, w, c: "
INVARIANTS = {
    "running": f"{_HINT}({_TOTAL}, s[1][:i] == anp.cumsum(x)[:i])",
    "running_wrong": f"{_HINT}({_TOTAL}, s[1][:i] == x[:i])",
    "running_weak": _HINT + _TOTAL,
    "running_total": f"{_HINT}({_TOTAL}, s[1][:i] == anp.cumsum(x)[:i])",
    "running_product": f"{_HINT}(s[0] == lax.fori_loop(0, i, lambda j, t: t * x[j], 1),"
    " s[1][:i] == anp.cumprod(x)[:i])",
    "two_arrays": f"{_HINT}s[1][:i] == x[:i] * y[:i] + c",
    "rows_and_count": f"{_HINT}s[1][:i] == (c * A)[:i]",
    "rest_unchanged": f"{_HINT}s[1][:i] == c * x[:i]",
    "rest_overwritten": f"{_HINT}s[1][:i] == c * x[:i]",
    "whole_array": f"{_HINT}s[1] == i * x",
    "defined_by_invariant": f"{_HINT}(s[0] == anp.sum(x[:i] ** 2),"
    " s[1][:i] == (x / (1 + anp.cumsum(x * x)))[:i])",
    "running_before": f"{_HINT}({_TOTAL}, s[1][:i] == anp.cumsum(x)[:i] - x[:i])",
}


class ArrayLoops(Claims, unittest.TestCase):
    CLAIMS, INPUTS, POINTS, INVARIANTS = CLAIMS, INPUTS, POINTS, INVARIANTS

    def test_empty(self):
        x = Var("x", Vector("n"))
        for body in ("s.at[i].set(2 * x[i])", "s + x[i] * x"):
            text = f"def empty(x):\n    return {fill(body)}\n"
            fn = load("empty", text)["empty"]
            for program in (capture(fn, (x,)), from_source(fn, (x,))):
                self.assertEqual(evaluate(program.body, {x: ()}), ())

    def test_nested_updates(self):
        """Updates at two indices run, though Axiom has no proof for them yet."""
        text = """def table(x, y, A, w, c):
    def row(i, s):
        return lax.fori_loop(0, w.shape[0], lambda j, t: t.at[i, j].set(x[i] * w[j]), s)

    return lax.fori_loop(0, x.shape[0], row, anp.zeros_like(A))
"""
        fn = load("table", text)["table"]
        for point in POINTS:
            x, _, _, w, _ = point
            expected = tuple(tuple(a * b for b in w) for a in x)
            for read in (capture, from_source):
                body = read(fn, INPUTS).body
                found = evaluate(body, dict(zip(INPUTS, point, strict=True)))
                self.assertEqual(found, expected)

    def test_unsupported(self):
        for text in (
            fill("s.at[i + 1].set(0)", "x"),
            fill("s.at[c].set(0)", "x"),
            fill("s.at[i].set(x)", "x"),
            # The index is below n, and A has m columns.
            fill("s.at[:, i].set(0)", "A"),
            # The state must keep its shape.
            fill("s[0]", "x"),
            fill("s + 1", "0") + "[0]",
            "lax.while_loop(lambda s: anp.sum(s) < 1, lambda s: anp.sum(s), x)",
            "lax.scan(lambda s, a: (s, x), 0, x)[1]",
            "anp.zeros_like(c)",
        ):
            scope = load("bad", f"def bad(x, y, A, w, c):\n    return {text}\n")
            for read in (capture, from_source):
                with (
                    self.subTest(text=text, read=read.__name__),
                    self.assertRaises((TypeError, ValueError, IndexError)),
                ):
                    read(scope["bad"], INPUTS)

    def test_prefix_comparisons(self):
        loop = capture(lambda x: lax.fori_loop(0, x.shape[0], self.keep, x), INPUTS[:1])
        loop = next(e for e in walk(loop.body) if isinstance(e, Loop))
        for holds in (
            lambda i, s, x: s[:i] == x[:i],
            lambda i, s, x: s[:i] >= 0,
            lambda i, s, x: 0 < s[:i],
            lambda i, s, x: s == x,
        ):
            _, _, claim = read_invariant(holds, loop, INPUTS[:1])
            self.assertEqual(claim.sort, BOOL)
        with self.assertRaises(TypeError):
            read_invariant(lambda i, s, x: s[:i] != x[:i], loop, INPUTS[:1])

    @staticmethod
    def keep(i, s):
        return s.at[i].set(s[i])


FIXED = """
@ax.spec
def reference(a: ax.Vector[3], M: ax.Matrix[2, 2], c: ax.Real):
    return {reference}

@ax.implements(reference)
def implementation(a, M, c):
    return {implementation}
"""
FIXED_CLAIMS = (
    (
        "c * a",
        "lax.fori_loop(0, 3, lambda i, s: s.at[i].set(c * a[i]), anp.zeros_like(a))",
        "PROVED",
    ),
    ("c * a", "lax.fori_loop(0, 2, lambda i, s: s.at[i].multiply(c), a)", "REFUTED"),
    (
        "anp.stack((a[0], a[0] + a[1], a[0] + a[1] + a[2]))",
        "lax.fori_loop(1, 3, lambda i, s: s.at[i].add(s[i - 1]), a)",
        "PROVED",
    ),
    ("c * M", "lax.fori_loop(0, 2, lambda i, s: s.at[i].multiply(c), M)", "PROVED"),
    ("M - M + c", "anp.full_like(M, c)", "PROVED"),
    ("a / a", "anp.ones_like(a)", "UNKNOWN"),
)


class FixedSizes(unittest.TestCase):
    def implementation(self, k):
        reference, implementation, _ = FIXED_CLAIMS[k]
        text = FIXED.format(reference=reference, implementation=implementation)
        return load(f"fixed{k}", text)["implementation"]

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_like_jax(self):
        import jax.numpy as jnp
        import numpy as np

        a, M, c = jnp.array([1.0, 2, 4]), jnp.array([[1.0, 2], [3, 5]]), 3.0
        for k in range(len(FIXED_CLAIMS)):
            with self.subTest(FIXED_CLAIMS[k][1]):
                fn = self.implementation(k)
                np.testing.assert_allclose(ax.jit(fn)(a, M, c), fn(a, M, c))

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_claims(self):
        for k, (_, text, status) in enumerate(FIXED_CLAIMS):
            with self.subTest(text):
                self.assertEqual(ax.verify(self.implementation(k)).status, status)
