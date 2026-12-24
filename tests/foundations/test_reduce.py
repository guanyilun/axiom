"""Reductions along an axis, over arrays of named and of fixed sizes."""

import os
import unittest
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom.core import REAL, Constant, Matrix, Reduce, Var, Vector, obligations, reduce

from .claims import Claims, F, load
from .test_shapes import _arguments, _pair

INPUTS = (
    Var("A", Matrix("m", "n")),
    Var("x", Vector("n")),
    Var("y", Vector("n")),
    Var("c", REAL),
)
ROWS = ((F(1), F(4)), (F(-2), F(3)), (F(0), F(5)))
POINTS = (
    (ROWS, (F(1), F(4)), (F(2), F(1)), F(3)),
    (ROWS, (F(-1), F(4)), (F(2), F(-3)), F(-2)),
    ((((F(2),),)), (F(0),), (F(0),), F(0)),
    (((),), (), (), F(1)),
)
SOFTMAX = "anp.exp({0}) / anp.sum(anp.exp({0}))"
SOME = "anp.size(x) > 0"
# (name, reference, implementation, guard or None, whether Lean proves it)
CLAIMS = (
    # Along an axis.
    ("rows_total", "anp.sum(A)", "anp.sum(anp.sum(A, axis=1))", None, True),
    ("columns_total", "anp.sum(A)", "anp.sum(anp.sum(A, axis=0))", None, True),
    ("axes_differ", "anp.sum(A.T, axis=0)", "anp.sum(A, axis=1)", None, True),
    ("wrong_axis", "anp.sum(A @ x)", "anp.sum(A, 0) @ y", None, False),
    ("columns_dot", "anp.sum(A @ x)", "anp.sum(A, 0) @ x", None, True),
    ("rows_scaled", "c * anp.sum(A, 1)", "anp.sum(c * A, axis=-1)", None, True),
    (
        "row_means",
        "anp.sum(A, axis=1) / anp.size(A, axis=1)",
        "anp.mean(A, axis=1)",
        SOME,
        True,
    ),
    ("row_means_empty", "0 * c", "0 * anp.sum(anp.mean(A, axis=1))", None, False),
    # Products.
    ("prod_mul", "anp.prod(x) * anp.prod(y)", "anp.prod(x * y)", None, True),
    ("prod_add", "anp.prod(x) + anp.prod(y)", "anp.prod(x + y)", None, False),
    ("prod_square", "anp.prod(x) ** 2", "anp.prod(x * x)", None, True),
    ("prod_exp", "anp.exp(anp.sum(x))", "anp.prod(anp.exp(x))", None, True),
    (
        "prod_loop",
        "anp.prod(x)",
        "lax.fori_loop(0, x.shape[0], lambda i, s: s * x[i], 1)",
        None,
        True,
    ),
    ("prod_rows", "anp.prod(A)", "anp.prod(anp.prod(A, axis=1))", None, True),
    # Running sums and products.
    (
        "cumsum_linear",
        "c * anp.cumsum(x) + anp.cumsum(y)",
        "anp.cumsum(c * x + y)",
        None,
        True,
    ),
    ("cumsum_mul", "anp.cumsum(x) * anp.cumsum(y)", "anp.cumsum(x * y)", None, False),
    (
        "cumprod_mul",
        "anp.cumprod(x) * anp.cumprod(y)",
        "anp.cumprod(x * y)",
        None,
        True,
    ),
    (
        "cumprod_add",
        "anp.cumprod(x) + anp.cumprod(y)",
        "anp.cumprod(x + y)",
        None,
        False,
    ),
    (
        "cumsum_rows",
        "c * anp.cumsum(A, axis=1)",
        "anp.cumsum(c * A, axis=1)",
        None,
        True,
    ),
    ("cumsum_axes", "anp.cumsum(A, axis=0)", "anp.cumsum(A, axis=1)", None, False),
    (
        "cumsum_transposed",
        "anp.cumsum(A.T, axis=1).T",
        "anp.cumsum(A, axis=0)",
        None,
        True,
    ),
    # The largest and smallest entry exist only if there are entries.
    ("max_shift", "anp.max(x) + c", "anp.max(x + c)", SOME, True),
    ("max_empty", "anp.max(x) + c", "anp.max(x + c)", None, False),
    ("max_neg", "-anp.min(x)", "anp.max(-x)", SOME, True),
    ("max_scale", "c * anp.max(x)", "anp.max(c * x)", f"({SOME}) & (c >= 0)", True),
    ("max_scale_sign", "c * anp.max(x)", "anp.max(c * x)", SOME, False),
    ("max_min", "anp.max(x)", "anp.min(x)", SOME, False),
    (
        "spread",
        "anp.max(x) - anp.min(x)",
        "anp.max(x + c) - anp.min(x + c)",
        SOME,
        True,
    ),
    ("row_max", "anp.max(A, axis=1) - c", "anp.max(A - c, axis=1)", SOME, True),
    ("bound", "1 + 0 * c", "anp.where(anp.max(x) >= anp.min(x), 1, 0)", SOME, True),
    # Shares of a total.
    ("softmax_shift", SOFTMAX.format("x"), SOFTMAX.format("(x + c)"), SOME, True),
    ("softmax_scale", SOFTMAX.format("x"), SOFTMAX.format("(c * x)"), SOME, False),
    ("softmax_total", "1 + 0 * c", f"anp.sum({SOFTMAX.format('x')})", SOME, True),
    ("softmax_empty", "1 + 0 * c", f"anp.sum({SOFTMAX.format('x')})", None, False),
)

# Calls over fixed a, b (3,), M, N (2, 3) and a real s.
FIXED = tuple(
    f"anp.{name}({array}{axis})"
    for name in (
        "sum",
        "mean",
        "prod",
        "max",
        "min",
        "amax",
        "amin",
        "cumsum",
        "cumprod",
    )
    for array, axes in (
        ("a", ("", ", axis=0")),
        ("M", ("", ", 0", ", axis=1", ", axis=-1")),
    )
    for axis in axes
)
FIXED_CLAIMS = (
    ("a[0] * a[1] * a[2]", "anp.prod(a)", True),
    ("a[0] * a[1]", "anp.prod(a)", False),
    ("anp.sum(M)", "anp.sum(anp.sum(M, axis=0))", True),
    ("M @ anp.stack((1, 1, 1))", "anp.sum(M, axis=1)", True),
    ("anp.sum(a)", "anp.cumsum(a)[2]", True),
    ("anp.max(a) + s", "anp.max(a + s)", True),
    ("anp.max(a)", "anp.max(a[:2])", False),
)


class ReduceClaims(Claims, unittest.TestCase):
    CLAIMS = CLAIMS
    INPUTS = INPUTS
    POINTS = POINTS


class Core(unittest.TestCase):
    def test_sorts(self):
        A, x = INPUTS[:2]
        self.assertEqual(reduce("sum", A, 0).sort, Vector("n"))
        self.assertEqual(reduce("max", A, -1).sort, Vector("m"))
        self.assertEqual(reduce("prod", A).sort, REAL)
        self.assertEqual(reduce("sum", A, 1, True).sort, A.sort)
        self.assertEqual(reduce("prod", x, 0), reduce("prod", x))
        for bad in (
            lambda: Reduce("max", x, 0, True),
            lambda: Reduce("sum", A, None, True),
            lambda: Reduce("sum", A, 2),
            lambda: Reduce("median", x),
            lambda: Reduce("sum", INPUTS[3]),
            lambda: reduce("sum", x, 1),
            lambda: reduce("sum", x, True),
        ):
            with self.assertRaises((TypeError, ValueError)):
                bad()

    def test_obligations(self):
        """Only extremes need entries, along each axis they combine."""
        A, x = INPUTS[:2]
        self.assertEqual(obligations(reduce("prod", x)), ())
        self.assertEqual(len(obligations(reduce("max", A))), 2)
        (positive,) = obligations(reduce("min", A, 0))
        self.assertEqual(positive.left, Constant(0))
        self.assertEqual(positive.right.size, "m")


class FixedSizes(unittest.TestCase):
    def test_match_numpy(self):
        import numpy as np

        args = _arguments()
        scope = dict(zip(("a", "b", "M", "N", "s"), args, strict=True))
        for k, call in enumerate(FIXED):
            f = _pair(f"reduce{k}", call, call)
            expected = eval(call, {"anp": np, **scope})
            np.testing.assert_allclose(f(*args), expected, err_msg=call)
            report = ax.check_numerics(f, *args)
            self.assertEqual(report.status, "PASSED", (call, report))
            if find_spec("jax"):
                np.testing.assert_allclose(
                    np.asarray(ax.jit(f)(*args)), expected, rtol=1e-6, err_msg=call
                )

    def test_exact_values(self):
        x = (F(1, 2), F(3), F(-2))
        self.assertEqual(anp.prod(x), F(-3))
        self.assertEqual(anp.cumsum(x), (F(1, 2), F(7, 2), F(3, 2)))
        self.assertEqual(anp.max((x, x), axis=1), (F(3), F(3)))
        self.assertEqual(anp.cumprod((x[:2], x[:2]), axis=0)[1], (F(1, 4), F(9)))

    def test_rejected(self):
        for call in (
            "anp.max(a, axis=1)",
            "anp.max(a, keepdims=True)",
            "anp.prod(a, 0, 1)",
        ):
            report = ax.verify(_pair("rejected", "s", call))
            self.assertEqual(report.status, "UNSUPPORTED", call)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_claims(self):
        for k, (reference, implementation, proved) in enumerate(FIXED_CLAIMS):
            with self.subTest(implementation):
                report = ax.verify(_pair(f"fixed{k}", reference, implementation))
                self.assertEqual(
                    report.status == "PROVED", proved, report.diagnostics[-900:]
                )


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class Kernels(unittest.TestCase):
    def test_no_entries(self):
        """The checked kernel flags the largest of no entries."""
        import numpy as np

        scope = load(
            "largest",
            """
def some(x):
    return anp.size(x) > 0

@ax.spec
def largest(x: ax.Vector["n"]):
    return anp.max(x)

@ax.implements(largest, requires=some)
def same(x):
    return anp.max(x)
""",
        )
        kernel = ax.jit(scope["same"])
        self.assertFalse(bool(kernel.checked(np.zeros(0))[0]))
        valid, value = kernel.checked(np.array([1.0, 5.0]))
        self.assertEqual((bool(valid), float(value)), (True, 5.0))


if __name__ == "__main__":
    unittest.main()
