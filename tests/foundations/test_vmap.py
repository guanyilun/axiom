"""vmap: a function applied to every row, proved for one arbitrary row."""

import os
import unittest
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom.core import REAL, Matrix, Var, Vector
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture

from .claims import Claims, F, load

INPUTS = (
    Var("X", Matrix("m", "n")),
    Var("Y", Matrix("m", "n")),
    Var("y", Vector("n")),
    Var("w", Vector("m")),
    Var("c", REAL),
)
POINTS = (
    (
        ((F(1), F(4)), (F(2), F(-1)), (F(3), F(5))),
        ((F(2), F(1)), (F(1), F(3)), (F(-2), F(7))),
        (F(3), F(2)),
        (F(1), F(-2), F(4)),
        F(3),
    ),
    (((F(-2),),), ((F(5),),), (F(4),), (F(2),), F(0)),
)
ROWS = "anp.size(X, axis=1) > 0"
CLAIMS = (
    ("squares", "anp.sum(X * X, axis=1)", "ax.vmap(lambda x: x @ x)(X)", None, True),
    ("squares_wrong", "anp.sum(X, axis=1)", "ax.vmap(lambda x: x @ x)(X)", None, False),
    ("two", "anp.sum(X * Y, axis=1)", "ax.vmap(lambda x, z: x @ z)(X, Y)", None, True),
    (
        "whole",
        "X @ y",
        "ax.vmap(lambda x, z: x @ z, in_axes=(0, None))(X, y)",
        None,
        True,
    ),
    ("closure", "X @ y", "ax.vmap(lambda x: x @ y)(X)", None, True),
    ("entries", "c * w + 1", "ax.vmap(lambda a: c * a + 1)(w)", None, True),
    ("columns", "anp.sum(X, axis=0)", "ax.vmap(anp.sum, in_axes=1)(X)", None, True),
    ("columns_wrong", "anp.sum(X, axis=1)", "ax.vmap(anp.sum)(2 * X)", None, False),
    ("scaled", "c * X", "ax.vmap(lambda x: c * x)(X)", None, True),
    (
        "weighted",
        "ax.vmap(lambda x, a: a * x)(X, w)",
        "ax.vmap(lambda a, x: x * a)(w, X)",
        None,
        True,
    ),
    (
        "product",
        "X @ Y.T",
        "ax.vmap(lambda x: ax.vmap(lambda z: x @ z)(Y))(X)",
        None,
        True,
    ),
    (
        "outer",
        "ax.vmap(lambda a: a * y)(w)",
        "ax.vmap(lambda b: b * w, in_axes=0)(y).T",
        None,
        True,
    ),
    ("total", "anp.sum(X)", "anp.sum(ax.vmap(anp.sum)(X))", None, True),
    # One row at a time, where the function has no axis argument.
    ("mean", "anp.mean(X, axis=1)", "ax.vmap(anp.mean)(X)", ROWS, True),
    (
        "mean_shift",
        "ax.vmap(anp.mean)(X) + c",
        "ax.vmap(lambda x: anp.mean(x + c))(X)",
        ROWS,
        True,
    ),
    ("mean_empty", "ax.vmap(anp.mean)(X)", "ax.vmap(anp.mean)(X)", None, False),
    (
        "variance",
        "ax.vmap(anp.var)(X)",
        "ax.vmap(lambda x: anp.var(x + c))(X)",
        ROWS,
        True,
    ),
    (
        "variance_wrong",
        "ax.vmap(anp.var)(X)",
        "ax.vmap(lambda x: anp.var(c * x))(X)",
        ROWS,
        False,
    ),
    (
        "softmax",
        "anp.ones_like(w)",
        "ax.vmap(lambda x: anp.sum(nn.softmax(x)))(X)",
        ROWS,
        True,
    ),
    ("nested", "X * X", "ax.vmap(ax.vmap(lambda a: a * a))(X)", None, True),
    # Each row must be defined.
    ("log", "ax.vmap(lambda x: anp.log(x))(X)", "anp.log(X)", "anp.all(X > 0)", True),
    ("log_domain", "ax.vmap(lambda x: anp.log(x))(X)", "anp.log(X)", None, False),
    ("ratio", "w / (1 + w * w)", "ax.vmap(lambda a: a / (1 + a * a))(w)", None, True),
    (
        "select",
        "anp.where(w > 0, w, 0)",
        "ax.vmap(lambda a: lax.cond(a > 0, lambda b: b, lambda b: 0, a))(w)",
        None,
        True,
    ),
    # A loop for each row.
    (
        "loop",
        "anp.sum(X, axis=1)",
        "ax.vmap(lambda x: lax.fori_loop(0, x.shape[0], lambda i, s: s + x[i], 0))(X)",
        None,
        True,
    ),
    (
        "loop_wrong",
        "anp.sum(X, axis=1)",
        "ax.vmap(lambda x: lax.fori_loop(0, x.shape[0], lambda i, s: s + 2 * x[i], 0))(X)",
        None,
        False,
    ),
    # vmap inside a loop.
    (
        "in_loop",
        "X @ y",
        "lax.fori_loop(0, y.shape[0], lambda i, s: s + ax.vmap(lambda a: a * y[i])(X[:, i]), 0 * w)",
        None,
        True,
    ),
)


def undecorated(x):
    return x @ x


@ax.spec
def squares(X: ax.Matrix["m", "n"]):  # noqa: F821
    return anp.sum(X * X, axis=1)


@ax.implements(squares)
def by_undecorated(X):
    return ax.vmap(undecorated)(X)


@ax.implements(squares)
def by_first_of_two(X):
    a, _ = ax.vmap(lambda x: (x @ x, 1 / anp.sum(x)))(X)
    return a


def some(X):
    return anp.size(X, axis=1) > 0


@ax.spec
def mean(x: ax.Vector["n"]):  # noqa: F821
    return anp.mean(x)


@ax.spec
def means(X: ax.Matrix["m", "n"]):  # noqa: F821
    return anp.mean(X, axis=1)


@ax.implements(means, requires=some)
def by_mean(X):
    return ax.vmap(mean)(X)


@ax.implements(means)
def by_mean_unguarded(X):
    return ax.vmap(mean)(X)


@ax.spec
def product(w: ax.Vector["m"], X: ax.Matrix["m", "n"]):  # noqa: F821
    return w @ X


@ax.implements(product)
def recursive(w, X):
    return ax.vmap(recursive, in_axes=(1, None))(X, X)


@ax.spec
def dot(x: ax.Vector[2], y: ax.Vector[2]):
    return x[0] * y[0] + x[1] * y[1]


@ax.implements(dot)
def dot_product(x, y):
    return x @ y


@ax.spec
def fixed(X: ax.Matrix[3, 2], y: ax.Vector[2]):
    return X @ y


@ax.implements(fixed)
def fixed_rows(X, y):
    return ax.vmap(lambda x: x[0] * y[0] + x[1] * y[1])(X)


@ax.implements(fixed)
def fixed_named(X, y):
    return ax.vmap(dot_product, in_axes=(0, None))(X, y)


@ax.implements(fixed)
def fixed_wrong(X, y):
    return ax.vmap(lambda x: x[0] * y[0])(X)


@ax.spec
def fixed_double(X: ax.Matrix[3, 2]):
    return 2 * X


@ax.implements(fixed_double)
def fixed_columns(X):
    return ax.vmap(lambda a: a + a, in_axes=1)(X).T


@ax.implements(fixed_double)
def fixed_axis(X):
    return ax.vmap(lambda a: a + a, in_axes=2)(X)


class Rows(Claims, unittest.TestCase):
    INPUTS, CLAIMS, POINTS = INPUTS, CLAIMS, POINTS

    def test_unsupported(self):
        for text in (
            # The function returns a real, a vector or a condition on them per row.
            "ax.vmap(lambda x: X)(X)",
            "ax.vmap(lambda x: X > 0)(X)",
            "ax.vmap(lambda x: None)(X)",
            # Different numbers of rows, and axes that do not exist.
            "ax.vmap(lambda x, z: x @ z)(X, X.T)",
            "ax.vmap(lambda a: a, in_axes=1)(w)",
            "ax.vmap(lambda a: a, in_axes=2)(X)",
            "ax.vmap(lambda a: a, in_axes=-1)(X)",
            "ax.vmap(lambda a: a, in_axes=True)(X)",
            "ax.vmap(lambda a: a, in_axes=(0, 0))(X)",
            "ax.vmap(lambda a: a, in_axes=None)(X)",
            "ax.vmap(lambda a: a)(c)",
            "ax.vmap(lambda a, b: a)(X)",
        ):
            fn = load("bad", f"def bad(X, Y, y, w, c):\n    return {text}\n")["bad"]
            for read in (capture, from_source):
                with (
                    self.subTest(text, read=read.__name__),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    read(fn, INPUTS)

    def test_diagnostics(self):
        report = ax.verify(by_undecorated)
        self.assertEqual(report.status, "UNSUPPORTED")
        self.assertIn("decorated with @ax.spec", report.diagnostics)
        self.assertEqual(ax.verify(recursive).status, "UNSUPPORTED")
        self.assertIn("recursive", ax.verify(recursive).diagnostics)
        self.assertEqual(ax.verify(fixed_axis).status, "UNSUPPORTED")

    @unittest.skipUnless(find_spec("jax") and find_spec("numpy"), "requires JAX")
    def test_execution(self):
        import jax
        import jax.numpy as jnp
        import numpy as np

        X, y = np.arange(6.0).reshape(3, 2), np.array([1.0, 2.0])
        for fn in (fixed_rows, fixed_named):
            for value in (fn(X, y), fn(jnp.array(X), y), ax.jit(fn)(X, y)):
                np.testing.assert_allclose(value, X @ y)
            self.assertEqual(ax.check_numerics(fn, X, y).status, "PASSED")
        for value in (fixed_columns(X), ax.jit(fixed_columns)(X)):
            np.testing.assert_allclose(value, 2 * X)
        kernel = ax.jit(by_mean)
        np.testing.assert_allclose(kernel(X), X.mean(axis=1))
        gradient = jax.grad(lambda X: kernel(X).sum())(jnp.array(X))
        np.testing.assert_allclose(gradient, np.full((3, 2), 0.5))
        # No rows is defined and no entries is not.
        valid, value = kernel.checked(np.zeros((0, 2)))
        self.assertTrue(valid)
        self.assertEqual(value.shape, (0,))
        self.assertFalse(kernel.checked(np.zeros((3, 0)))[0])
        # JAX traces y, which the function uses although X is a NumPy array.
        for transform in (jax.grad, lambda f: jax.jit(jax.grad(f))):
            found = transform(lambda y: fixed_rows(X, y).sum())(jnp.array(y))
            np.testing.assert_allclose(found, X.sum(axis=0))
        # A list is several results, as in JAX.
        for value in (X, jnp.array(X)):
            first, double = ax.vmap(lambda x: [x[0], 2 * x])(value)
            np.testing.assert_allclose(first, X[:, 0])
            np.testing.assert_allclose(double, 2 * X)
        with self.assertRaisesRegex(ValueError, "without a row"):
            by_mean(np.zeros((0, 2)))
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            ax.vmap(lambda a, b: a)(X, y)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_decorated(self):
        for fn, status in (
            (by_mean, "PROVED"),
            (fixed_rows, "PROVED"),
            (fixed_named, "PROVED"),
            (fixed_columns, "PROVED"),
            (fixed_wrong, "REFUTED"),
            # A row must be defined even if its result is not used.
            (by_first_of_two, "UNKNOWN"),
            (by_mean_unguarded, "UNKNOWN"),
        ):
            with self.subTest(fn.__name__):
                report = ax.verify(fn)
                self.assertEqual(report.status, status, report.diagnostics[-1500:])


if __name__ == "__main__":
    unittest.main()
