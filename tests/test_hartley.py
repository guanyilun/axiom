"""The discrete Hartley transform: proofs for every length, and its FFT."""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.core import REAL, Hartley, Matrix, Var, Vector, walk
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture


@ax.verified(ensures=lambda x, X, out: (out[0] == x, out[1] == X))
def twice(x: ax.Vector["n"], X: ax.Matrix["d", "n"]):
    return ax.hartley(ax.hartley(x)), ax.hartley(ax.hartley(X))


@ax.verified(ensures=lambda X, Y, out: (out[0] == out[1], out[2] == anp.sum(X**2)))
def symmetric(X: ax.Matrix["d", "n"], Y: ax.Matrix["d", "n"]):
    x, y = ax.hartley(X), ax.hartley(Y)
    return anp.sum(x * Y), anp.sum(X * y), anp.sum(x**2)


@ax.verified(
    ensures=lambda X, Y, a, out: (
        out[0] == ax.hartley(X) + a * ax.hartley(Y),
        out[1] == ax.hartley(X),
    )
)
def by_row(X: ax.Matrix["d", "n"], Y: ax.Matrix["d", "n"], a: ax.Real):
    return ax.hartley(X + a * Y), ax.vmap(ax.hartley)(X)


@ax.verified(
    requires=lambda X, Y, W: anp.all(W >= 0),
    ensures=lambda X, Y, W, out: (out[0] == out[1], out[2] >= 0),
)
def filtered(X: ax.Matrix["d", "n"], Y: ax.Matrix["d", "n"], W: ax.Matrix["d", "n"]):
    of_x, of_y = ax.hartley(W * ax.hartley(X)), ax.hartley(W * ax.hartley(Y))
    return anp.sum(Y * of_x), anp.sum(of_y * X), anp.sum(X * of_x)


@ax.verified(requires=lambda x, w: anp.all(w > 0), ensures=lambda x, w, out: out == x)
def undone(x: ax.Vector["n"], w: ax.Vector["n"]):
    return ax.hartley(ax.hartley(ax.hartley(w * ax.hartley(x))) / w)


@ax.verified(
    requires=lambda x, y, w: anp.all(w > 0),
    ensures=lambda x, y, w, out: (out[0] == out[1], out[2] >= 0),
)
def filtered_vector(x: ax.Vector["n"], y: ax.Vector["n"], w: ax.Vector["n"]):
    of_x, of_y = ax.hartley(w * ax.hartley(x)), ax.hartley(w * ax.hartley(y))
    return y @ of_x, of_y @ x, x @ of_x


def residual(s, P, W, D, tol, limit):
    b = ax.hartley(W * ax.hartley(D)) @ P
    return s[2] == b - ax.hartley(W * ax.hartley(s[1] @ P.T)) @ P


def solved(P, W, D, tol, limit, out):
    b = ax.hartley(W * ax.hartley(D)) @ P
    gap = b - ax.hartley(W * ax.hartley(out[0] @ P.T)) @ P
    return (out[1] >= limit) | (anp.sum(gap**2) <= tol)


@ax.verified(ensures=solved)
def fit(
    P: ax.Matrix["t", "n"],
    W: ax.Matrix["d", "t"],
    D: ax.Matrix["d", "t"],
    tol: ax.Real,
    limit: ax.Real,
):
    """Steepest descent for one fit per row, with weights for each frequency."""

    def step(s):
        i, x, r = s
        q = ax.hartley(W * ax.hartley(r @ P.T)) @ P
        curve = anp.sum(r * q)
        size = anp.where(curve > 0, anp.sum(r * r) / anp.where(curve > 0, curve, 1), 0)
        return i + 1, x + size * r, r - size * q

    b = ax.hartley(W * ax.hartley(D)) @ P
    i, x, _ = lax.while_loop(
        lambda s: (s[0] < limit) & (anp.sum(s[2] * s[2]) > tol),
        step,
        (0, anp.zeros_like(b), b),
    )
    return x, i


@ax.verified(ensures=lambda A, out: out[0] == out[1])
def axes(A: ax.Matrix["n", "n"]):
    return ax.hartley(A), ax.hartley(A.T).T


CLAIMS = {
    "twice": (twice, {}, "PROVED"),
    "symmetric": (symmetric, {}, "PROVED"),
    "by row": (by_row, {}, "PROVED"),
    "filtered": (filtered, {}, "PROVED"),
    "filtered vector": (filtered_vector, {}, "PROVED"),
    "undone": (undone, {}, "PROVED"),
    "fit": (fit, {"invariant": residual}, "PROVED"),
    "once": (
        undone,
        {"ensures": lambda x, w, out: out == ax.hartley(x)},
        "UNKNOWN",
    ),
    "undone, any weights": (
        undone,
        {"requires": lambda x, w: anp.all(w <= 1)},
        "UNKNOWN",
    ),
    "filtered, any weights": (
        filtered,
        {
            "requires": lambda X, Y, W: anp.all(W <= 1),
            "ensures": lambda X, Y, W, out: out[2] >= 0,
        },
        "UNKNOWN",
    ),
    "other axis": (axes, {}, "UNKNOWN"),
}


class Layers(unittest.TestCase):
    def test_readers(self):
        def f(x):
            return ax.hartley(x)

        for sort in (Vector("n"), Matrix("d", "n")):
            for read in (capture, from_source):
                program = read(f, (Var("x", sort),))
                self.assertTrue(any(isinstance(e, Hartley) for e in walk(program.body)))
                self.assertEqual(program.body.sort, sort)
        # A symmetric matrix does not stay symmetric.
        square = Var("A", Matrix("n", "n", True))
        self.assertEqual(Hartley(square).sort, Matrix("n", "n"))
        for sort in (REAL, Vector(3)):
            with self.assertRaisesRegex(TypeError, "named sizes"):
                Hartley(Var("x", sort))

    def test_exact_values(self):
        import sympy as sp

        x = (Fraction(1), Fraction(2), Fraction(0))
        first = sp.sqrt(3), 1, -1
        self.assertEqual(sp.simplify(ax.hartley(x)[0] - first[0]), 0)
        for got, value in zip(ax.hartley(ax.hartley(x)), x, strict=True):
            self.assertEqual(sp.simplify(got - value), 0)
        self.assertEqual(ax.hartley(()), ())


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class Execution(unittest.TestCase):
    def test_formula(self):
        import jax.numpy as jnp
        import numpy as np

        kernel, rng = ax.jit(twice), np.random.default_rng(0)
        once = ax.jit(by_row)
        for n in (0, 1, 2, 3, 8, 9, 100):
            i = np.arange(n)
            angle = 2 * np.pi * np.outer(i, i) / max(n, 1)
            matrix = (np.cos(angle) + np.sin(angle)) / max(n, 1) ** 0.5
            X = rng.standard_normal((2, n)).astype(np.float32)
            valid, results = kernel.checked(X[0], X)
            self.assertTrue(valid)
            for got, value in zip(results, (X[0], X), strict=True):
                np.testing.assert_allclose(got, value, atol=1e-5)
            whole, rows = once(X, X, 0.0)
            for got in (whole, rows, ax.hartley(X), ax.hartley(jnp.asarray(X))):
                self.assertEqual(got.dtype, np.float32)
                np.testing.assert_allclose(got, X @ matrix, atol=1e-5)

    def test_gradient(self):
        import jax
        import numpy as np

        kernel, X = ax.jit(symmetric), np.float32([[1, 2, 3], [0, -1, 4]])
        gradient = jax.grad(lambda X: kernel(X, X)[2])(X)
        np.testing.assert_allclose(gradient, 2 * X, atol=1e-5)

    def test_solver(self):
        import numpy as np

        rng = np.random.default_rng(0)
        P = np.eye(4, dtype=np.float32)[rng.integers(0, 4, 32)]
        k = np.minimum(np.arange(32), 32 - np.arange(32))
        W = np.float32([k / (1 + k) + 0.1, 1 + 0 * k])
        truth = rng.standard_normal((2, 4)).astype(np.float32)
        x, steps = ax.jit(fit)(P, W, truth @ P.T, 1e-9, 200.0)
        self.assertLess(steps, 200)
        np.testing.assert_allclose(x, truth, atol=1e-3)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_claims(self):
        def run(claim):
            function, options, _ = claim
            return ax.verify(function, **options)

        with ThreadPoolExecutor(4) as pool:
            reports = pool.map(run, CLAIMS.values())
            for (name, claim), report in zip(CLAIMS.items(), reports, strict=True):
                with self.subTest(name):
                    self.assertEqual(report.status, claim[2], report.diagnostics)
