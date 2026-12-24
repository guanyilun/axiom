"""Entries at literal indices, and updated copies such as x.at[0].set(v)."""

import os
import re
import unittest
from importlib.util import find_spec

import axiom as ax
from axiom.core import (
    REAL,
    Binary,
    Constant,
    Get,
    Length,
    Matrix,
    Put,
    Var,
    Vector,
    obligations,
)

from .claims import Claims, F, load
from .test_shapes import _arguments, _pair

INPUTS = (
    Var("A", Matrix("m", "n")),
    Var("x", Vector("n")),
    Var("y", Vector("n")),
    Var("c", REAL),
)
ROWS = ((F(1), F(4), F(2)), (F(-2), F(3), F(7)))
POINTS = (
    (ROWS, (F(1), F(4), F(5)), (F(2), F(1), F(-3)), F(3)),
    ((((F(2),),)), (F(6),), (F(9),), F(2)),
    (((),), (), (), F(1)),
)
ONE = "anp.size(x) > 0"
TWO = "anp.size(x) > 1"
ROW = f"(A.shape[0] > 0) & ({ONE})"
# (name, reference, implementation, guard or None, whether Lean proves it)
CLAIMS = (
    # Reading.
    ("first", "x[0] + y[0]", "(x + y)[0]", ONE, True),
    ("first_shift", "x[0] + c", "(x + c)[0]", ONE, True),
    ("first_empty", "0 * c", "0 * x[0]", None, False),
    ("second_short", "0 * c", "0 * x[1]", ONE, False),
    ("last", "c * x[-1]", "(c * x)[-1]", ONE, True),
    ("last_empty", "0 * c", "0 * x[-1]", None, False),
    ("last_two", "x[-1] - x[-2]", "(x - x[-2])[-1]", TWO, True),
    ("last_two_short", "0 * c", "0 * x[-2]", ONE, False),
    ("first_last", "x[0]", "x[-1]", ONE, False),
    ("only", "x[0]", "x[-1]", "anp.size(x) == 1", True),
    ("row", "A[0] + x", "(A + 0 * c)[0] + x", ROW, True),
    ("column", "A[:, 0]", "A.T[0]", ONE, True),
    ("corner", "A[0, -1]", "A.T[-1, 0]", ROW, True),
    ("corner_wrong", "A[0, -1]", "A.T[0, -1]", ROW, False),
    ("row_of_product", "A[0] @ x", "(A @ x)[0]", ROW, True),
    ("full", "A[0, :] @ x", "A[0] @ x[:]", ROW, True),
    ("log_first", "anp.log(x[0])", "anp.log(x)[0]", "anp.all(x > 0)", False),
    (
        "log_first_guarded",
        "anp.log(x[0])",
        "anp.log(x)[0]",
        f"({ONE}) & anp.all(x > 0)",
        True,
    ),
    # Updating.
    ("read_back", "c", "x.at[0].set(c)[0]", ONE, True),
    ("read_other", "x[1]", "x.at[0].set(c)[1]", TWO, True),
    ("read_last", "x[-1]", "x.at[0].set(c)[-1]", TWO, True),
    ("read_last_short", "x[-1]", "x.at[0].set(c)[-1]", ONE, False),
    ("no_change", "x", "x.at[-1].set(x[-1])", ONE, True),
    ("update_empty", "x", "x.at[0].set(x[0])", None, False),
    ("twice", "x.at[0].set(c)", "x.at[0].set(5).at[0].set(c)", ONE, True),
    (
        "in_any_order",
        "x.at[0].set(c).at[1].add(2)",
        "x.at[1].add(2).at[0].set(c)",
        TWO,
        True,
    ),
    (
        "order_matters",
        "x.at[0].set(c).at[-1].add(2)",
        "x.at[-1].add(2).at[0].set(c)",
        ONE,
        False,
    ),
    ("add", "x.at[0].add(c)", "x.at[0].set(x[0] + c)", ONE, True),
    ("divide", "x.at[0].divide(c)", "x.at[0].multiply(1 / c)", ONE, False),
    (
        "divide_guarded",
        "x.at[0].divide(c)",
        "x.at[0].multiply(1 / c)",
        f"({ONE}) & (c > 0)",
        True,
    ),
    ("max", "anp.maximum(x[0], c)", "x.at[0].max(c)[0]", ONE, True),
    ("total", "anp.sum(x) + c", "anp.sum(x.at[0].add(c))", ONE, True),
    (
        "total_set",
        "anp.sum(x) - x[-1] + c",
        "anp.sum(x.at[-1].set(c))",
        ONE,
        True,
    ),
    ("dot", "x @ y + c * y[0]", "x.at[0].add(c) @ y", ONE, True),
    ("dot_wrong", "x @ y + c", "x.at[0].add(c) @ y", ONE, False),
    ("set_row", "x", "A.at[0].set(x)[0]", ROW, True),
    ("fill_row", "c + 0 * x", "A.at[0].set(c)[0]", ROW, True),
    ("set_entry", "c", "A.at[0, 0].set(c)[0, 0]", ROW, True),
    ("other_rows", "A.at[0].set(x)[1]", "A[1]", "A.shape[0] > 1", True),
    ("set_column", "c + 0 * A[:, 0]", "A.at[:, 0].set(c)[:, 0]", ONE, True),
    ("column_or_row", "A.at[:, 0].set(c)", "A.at[0].set(c)", ROW, False),
    # Entries at a loop's index and at a literal one.
    (
        "relative",
        "anp.sum(x) / x[0]",
        "lax.fori_loop(0, x.shape[0], lambda i, s: s + x[i] / x[0], 0)",
        f"({ONE}) & anp.all(x > 0)",
        True,
    ),
    (
        "first_column",
        "anp.sum(A[:, 0])",
        "lax.fori_loop(0, A.shape[0], lambda i, s: s + A[i, 0], 0)",
        ONE,
        True,
    ),
)

# Calls over fixed a, b (3,), M, N (2, 3) and a real s.
FIXED = (
    "a[-1]",
    "M[-1]",
    "M[-1, -3]",
    "M[:, -1]",
    "a[jnp.array((2, 0))]",
    "a[jnp.array((1, 1, -1))]",
    "M[jnp.array((1, 0))]",
    "M[:, jnp.array((2, 0))]",
    "M[1, jnp.array((2, 0))]",
    "a.at[1].set(s)",
    "a.at[-1].set(5)",
    "a.at[0].add(s)",
    "a.at[0].subtract(s)",
    "a.at[0].multiply(s)",
    "a.at[0].mul(s)",
    "a.at[0].divide(s)",
    "a.at[0].max(s)",
    "a.at[2].min(2)",
    "a.at[1:].set(b[:2])",
    "a.at[::2].add(1)",
    "a.at[:].set(b)",
    "a.at[jnp.array((2, 0))].set(b[1:])",
    "a.at[jnp.array((2, 0))].multiply(b[1:])",
    "M.at[0].set(a)",
    "M.at[1].add(a * s)",
    "M.at[:, 1].set(b[:2])",
    "M.at[:, 1].multiply(3)",
    "M.at[0, 2].set(s)",
    "M.at[1, 1:].divide(a[:2])",
    "M.at[:, 1:].add(N[:, :2])",
    "a.at[0].set(a[1]).at[1].set(a[0])",
)
FIXED_CLAIMS = (
    ("anp.sum(a) + s", "anp.sum(a.at[1].add(s))", None, True),
    ("anp.sum(a) + s", "anp.sum(a.at[1].set(s))", None, False),
    ("a[::-1]", "a[(2, 1, 0),]", None, True),
    ("anp.flip(a)", "a.at[0].set(a[2]).at[2].set(a[0])", None, True),
    ("M + N", "M.at[0].add(N[0]).at[1].add(N[1])", None, True),
    # The entry an update replaces is computed too, and so is a division.
    ("a.at[0].divide(s)", "a.at[0].multiply(1 / s)", "s > 0", True),
    ("b", "(a / s).at[:].set(b)", None, False),
)


class IndexClaims(Claims, unittest.TestCase):
    CLAIMS = CLAIMS
    INPUTS = INPUTS
    POINTS = POINTS


class Core(unittest.TestCase):
    def test_nodes(self):
        A, x, _, c = INPUTS
        self.assertEqual(Get(A, 0).sort, Vector("n"))
        self.assertEqual(Get(x, -1).sort, REAL)
        self.assertEqual(Put(A, 0, x).sort, A.sort)
        for bad in (
            lambda: Get(c, 0),
            lambda: Get(x, True),
            lambda: Get(Var("v", Vector(3)), 0),
            lambda: Put(x, 0, x),
            lambda: Put(A.__class__("B", Matrix("n", "m")), 0, x),
        ):
            with self.assertRaises(TypeError):
                bad()

    def test_obligations(self):
        """An index is in range: k < n, or k <= n when counted from the end."""
        x, c = INPUTS[1], INPUTS[3]
        self.assertEqual(
            obligations(Get(x, 2)), (Binary("lt", Constant(2), Length(x)),)
        )
        self.assertEqual(
            obligations(Put(x, -2, c)), (Binary("le", Constant(2), Length(x)),)
        )


class FixedSizes(unittest.TestCase):
    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_match_jax(self):
        import jax.numpy as jnp
        import numpy as np

        args = _arguments()
        scope = dict(zip("abMNs", map(jnp.asarray, args), strict=True))
        for k, call in enumerate(FIXED):
            expected = np.asarray(eval(call, {"jnp": jnp, **scope}))
            # Source gives a list of indices as a literal.
            source = re.sub(r"jnp\.array\(\((.*?)\)\)", r"[\1]", call)
            f = _pair(f"index{k}", *[source] * 2)
            valid, value = ax.jit(f).checked(*args)
            self.assertTrue(bool(valid), call)
            np.testing.assert_allclose(value, expected, rtol=1e-6, err_msg=call)

    def test_rejected(self):
        for call in (
            "a[3]",
            "a[-4]",
            "a[(0, 3),]",
            "M[(0, 1), (0, 1)]",
            "a.at[3].set(s)",
            "a.at[(0, 0),].add(s)",
            "a.at[0].set(b)",
            "M.at[:].set(a)",
            "anp.outer(a, a).at[:].set(a)",
            "a.at[0].power(2)",
            "a.at[0].set(s, mode='drop')",
            "a.at[s].set(1)",
        ):
            report = ax.verify(_pair("rejected", call, call))
            self.assertEqual(report.status, "UNSUPPORTED", call)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_claims(self):
        for k, (reference, implementation, guard, proved) in enumerate(FIXED_CLAIMS):
            with self.subTest(implementation):
                report = ax.verify(_pair(f"at{k}", reference, implementation, guard))
                self.assertEqual(
                    report.status == "PROVED", proved, report.diagnostics[-900:]
                )


class NamedSizes(unittest.TestCase):
    def verified(self, call):
        scope = load(
            "named",
            f"""
@ax.spec
def reference(x: ax.Vector["n"], c: ax.Real):
    return {call}

@ax.implements(reference)
def implementation(x, c):
    return {call}
""",
        )
        return scope["implementation"]

    def test_rejected(self):
        for call in (
            "x[1:]",
            "x[(0, 1),]",
            "x[0, 0]",
            "x[c]",
            "x.at[:].set(c)",
            "x.at[1:].set(c)",
            "x.at[0].set(x)",
            "lax.fori_loop(0, x.shape[0], lambda i, s: s + x[i + 1], 0)",
        ):
            report = ax.verify(self.verified(call))
            self.assertEqual(report.status, "UNSUPPORTED", call)

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_out_of_range(self):
        """JAX reads another entry or skips the update; the kernel flags it."""
        import numpy as np

        for call in ("x[2]", "x[-3]", "x.at[2].set(c)", "x.at[-3].add(c)"):
            kernel = ax.jit(self.verified(call))
            self.assertFalse(bool(kernel.checked(np.ones(2), 1.0)[0]), call)
            self.assertTrue(bool(kernel.checked(np.ones(3), 1.0)[0]), call)


if __name__ == "__main__":
    unittest.main()
