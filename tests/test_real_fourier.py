"""rfft and irfft: proofs for every length, exact values, and the FFT that runs."""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from importlib.util import find_spec

import sympy as sp

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.backends.exact import evaluate
from axiom.core import (
    COMPLEX,
    Binary,
    Constant,
    Fourier,
    Get,
    Matrix,
    Put,
    Var,
    Vector,
    obligations,
    walk,
)
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.source_contracts import source_contract

X, HALF, SPECTRUM = (
    ax.Vector["n"],
    ax.Vector["n // 2 + 1"],
    ax.ComplexVector["n // 2 + 1"],
)
XS, HALVES, SPECTRA = (
    ax.Matrix["d", "n"],
    ax.Matrix["d", "n // 2 + 1"],
    ax.ComplexMatrix["d", "n // 2 + 1"],
)
P = ax.Matrix["n", "p"]
rfft, irfft = anp.fft.rfft, anp.fft.irfft


def claim(requires=None, *, ensures):
    return ax.verified(requires=requires, ensures=ensures)


def filtered(w, x):
    return irfft(w * rfft(x), x.shape[-1])


@claim(ensures=lambda x, out: out == x)
def back(x: X):
    return irfft(rfft(x), x.shape[-1])


@claim(ensures=lambda x, out: (out[0] == x, out[1] == x))
def rows(x: XS):
    by_column = irfft(rfft(x.T, axis=0), anp.size(x, -1), axis=0).T
    return irfft(rfft(x), x.shape[1]), by_column


@claim(ensures=lambda x, y, c, out: out == rfft(x) + c * rfft(y))
def linear(x: X, y: X, c: ax.Real):
    return rfft(x + c * y)


@claim(
    lambda x, z: (anp.size(x) > 0) & (z[0].imag == 0) & (z[-1].imag == 0),
    ensures=lambda x, z, out: out == z,
)
def spectrum(x: X, z: SPECTRUM):
    return rfft(irfft(z, x.shape[-1]))


@claim(lambda x, z: anp.size(x) > 0, ensures=lambda x, z, out: out == z)
def wrong_spectrum(x: X, z: SPECTRUM):
    return rfft(irfft(z, x.shape[-1]))


@claim(
    lambda x, z: (z[0].imag == 0) & (z[-1].imag == 0),
    ensures=lambda x, z, out: out == z,
)
def wrong_empty(x: X, z: SPECTRUM):
    """False if x is empty."""
    return rfft(irfft(z, x.shape[-1]))


@claim(lambda x, w: anp.all(w > 0), ensures=lambda x, w, out: out == x)
def undone(x: X, w: HALF):
    y = irfft(w * rfft(x), x.shape[-1])
    return irfft(rfft(y) / w, x.shape[-1])


@claim(lambda x, w: anp.all(w >= 0), ensures=lambda x, w, out: out == x)
def wrong_undone(x: X, w: HALF):
    y = irfft(w * rfft(x), x.shape[-1])
    return irfft(rfft(y) / w, x.shape[-1])


@claim(
    lambda x, w: anp.all(w != 0) & (w[0].imag == 0) & (w[-1].imag == 0),
    ensures=lambda x, w, out: out == x,
)
def complex_undone(x: X, w: SPECTRUM):
    n = x.shape[-1]
    return irfft(rfft(irfft(w * rfft(x), n)) / w, x.shape[-1])


@claim(
    lambda x, w: anp.all(w != 0) & (w[0].imag == 0), ensures=lambda x, w, out: out == x
)
def wrong_last(x: X, w: SPECTRUM):
    """False for an even length: the last entry loses its imaginary part."""
    n = x.shape[-1]
    return irfft(rfft(irfft(w * rfft(x), n)) / w, x.shape[-1])


@claim(lambda x, w: anp.all(w > 0), ensures=lambda x, w, out: out == x)
def undone_rows(x: XS, w: HALVES):
    n = x.shape[-1]
    return irfft(rfft(irfft(w * rfft(x), n)) / w, x.shape[-1])


@claim(ensures=lambda x, w, v, out: out == filtered(w * v, x))
def composed(x: X, w: HALF, v: HALF):
    n = x.shape[-1]
    return irfft(w * rfft(irfft(v * rfft(x), n)), n)


@claim(ensures=lambda x, w, v, out: out == filtered(w * v, x))
def wrong_composed(x: X, w: SPECTRUM, v: SPECTRUM):
    n = x.shape[-1]
    return irfft(w * rfft(irfft(v * rfft(x), n)), n)


@claim(ensures=lambda x, w, out: out[0] == anp.sum(x))
def first_entry(x: X, w: HALF):
    return rfft(x)[0], w[0]


@claim(
    lambda x, y, w: anp.all(w >= 0),
    ensures=lambda x, y, w, out: (out[0] == out[1], out[2] >= 0),
)
def symmetric(x: X, y: X, w: HALF):
    n = x.shape[-1]
    return (
        y @ irfft(w * rfft(x), n),
        irfft(w * rfft(y), n) @ x,
        x @ irfft(w * rfft(x), n),
    )


@claim(ensures=lambda x, w, out: out >= 0)
def wrong_sign(x: X, w: HALF):
    n = x.shape[-1]
    return x @ irfft(w * rfft(x), n)


@claim(ensures=lambda x, y, w, out: out[0] == out[1])
def adjoint(x: X, y: X, w: SPECTRUM):
    n = x.shape[-1]
    return y @ irfft(w * rfft(x), n), irfft(w.conj() * rfft(y), n) @ x


@claim(ensures=lambda x, y, w, out: out[0] == out[1])
def wrong_adjoint(x: X, y: X, w: SPECTRUM):
    n = x.shape[-1]
    return y @ irfft(w * rfft(x), n), irfft(w * rfft(y), n) @ x


@claim(lambda M, x, w: anp.all(w >= 0), ensures=lambda M, x, w, out: out >= 0)
def through_a_map(M: P, x: ax.Vector["p"], w: HALF):
    y = M @ x
    return x @ (M.T @ irfft(w * rfft(y), n=y.shape[-1]))


@claim(
    lambda x, y, w: anp.all(w >= 0),
    ensures=lambda x, y, w, out: (out[0] == out[1], out[2] >= 0),
)
def symmetric_rows(x: XS, y: XS, w: HALVES):
    n = x.shape[-1]
    of_x, of_y = irfft(w * rfft(x), n), irfft(w * rfft(y), n)
    return anp.sum(y * of_x), anp.sum(of_y * x), anp.sum(x * of_x)


@claim(
    lambda x, rate, tau: (rate[0] == 0) & (rate[-1] == 0),
    ensures=lambda x, rate, tau, out: out == x,
)
def time_constant(x: X, rate: HALF, tau: ax.Real):
    n = x.shape[-1]
    w = 1 / (1 + 1j * rate * tau)
    return irfft(rfft(irfft(w * rfft(x), n)) / w, n)


@claim(ensures=lambda x, rate, tau, out: out == x)
def wrong_time_constant(x: X, rate: HALF, tau: ax.Real):
    n = x.shape[-1]
    w = 1 / (1 + 1j * rate * tau)
    return irfft(rfft(irfft(w * rfft(x), n)) / w, n)


@claim(lambda x, w: anp.all(w > 0), ensures=lambda x, w, out: out == x)
def each_row(x: XS, w: HALF):
    y = ax.vmap(lambda r: irfft(w * rfft(r), r.shape[-1]))(x)
    return ax.vmap(lambda r: irfft(rfft(r) / w, r.shape[-1]))(y)


@claim(ensures=lambda x, y, w, out: out[0] == out[1])
def symmetric_columns(
    x: ax.Matrix["n", "d"],
    y: ax.Matrix["n", "d"],
    w: ax.Matrix["n // 2 + 1", "d"],
):
    n = x.shape[0]
    of_x = irfft(w * rfft(x, axis=0), n, axis=0)
    return anp.sum(y * of_x), anp.sum(x * irfft(w * rfft(y, axis=0), n, axis=0))


def left(M, w, d, x):
    return filtered(w, d) @ M - filtered(w, x @ M.T) @ M


def residual(s, M, w, d, tol, limit):
    """Before each step of ``fit``."""
    return s[2] == left(M, w, d, s[1])


def fits(M, w, d, tol, limit, out):
    return (out[1] >= limit) | (anp.sum(left(M, w, d, out[0]) ** 2) <= tol)


def wrong_fits(M, w, d, tol, limit, out):
    gap = left(M, w.conj(), d, out[0])
    return (out[1] >= limit) | (anp.sum(gap**2) <= tol)


def _fit(M: P, w: SPECTRA, d: XS, tol: ax.Real, limit: ax.Real):
    """Steepest descent for one fit per row, with complex weights per frequency."""

    def step(s):
        i, x, r = s
        y = r @ M.T
        q = irfft(w * rfft(y), y.shape[-1]) @ M
        curve = anp.sum(r * q)
        size = anp.where(curve > 0, anp.sum(r * r) / anp.where(curve > 0, curve, 1), 0)
        return i + 1, x + size * r, r - size * q

    b = irfft(w * rfft(d), d.shape[-1]) @ M
    i, x, _ = lax.while_loop(
        lambda s: (s[0] < limit) & (anp.sum(s[2] * s[2]) > tol),
        step,
        (0, anp.zeros_like(b), b),
    )
    return x, i


fit = claim(ensures=fits)(_fit)
wrong_fit = claim(ensures=wrong_fits)(_fit)

INVARIANTS = {fit: residual, wrong_fit: residual}
WRONG = [
    wrong_spectrum,
    wrong_empty,
    wrong_undone,
    wrong_last,
    wrong_composed,
    wrong_sign,
    wrong_adjoint,
    wrong_time_constant,
    wrong_fit,
]
CLAIMS = [
    back,
    rows,
    linear,
    spectrum,
    undone,
    complex_undone,
    undone_rows,
    composed,
    first_entry,
    symmetric,
    adjoint,
    through_a_map,
    symmetric_rows,
    time_constant,
    each_row,
    symmetric_columns,
    fit,
]


def read(fn):
    return source_contract(fn.__axiom__).implementation


class Layers(unittest.TestCase):
    def test_readers(self):
        def f(x):
            n = x.shape[-1]
            return irfft(rfft(x), n)

        def g(x):
            return irfft(rfft(x), n=x.shape[-1])

        for sort in (Vector("n"), Matrix("d", "n")):
            for fn in (f, g):
                for reader in (capture, from_source):
                    body = reader(fn, (Var("x", sort),)).body
                    self.assertEqual(body.sort, sort)
                    kinds = [e.kind for e in walk(body) if isinstance(e, Fourier)]
                    self.assertEqual(sorted(kinds), ["irfft", "rfft"])

    def test_node(self):
        z = Var("z", Vector("n // 2 + 1", COMPLEX))
        self.assertEqual(Fourier(z, "irfft", "n").sort, Vector("n"))

        class Other(str):
            """Equal to a name, but written differently in Lean."""

            def __format__(self, spec):
                return "irfft"

        for error, args in (
            (TypeError, (Var("x", Vector("n")), Other("rfft"))),
            (TypeError, (z, "rfft")),
            (TypeError, (z, "irfft")),
            (TypeError, (z, "hfft")),
            (TypeError, (Var("x", Vector("n")), "rfft", "n")),
            (ValueError, (z, "irfft", "m")),
            (ValueError, (Var("x", Vector("n // 2 + 1")), "rfft")),
        ):
            with self.subTest(args), self.assertRaises(error):
                Fourier(*args)

    def test_unsupported(self):
        def missing(x: X, z: SPECTRUM):
            return irfft(z)

        def literal(x: X, z: SPECTRUM):
            return irfft(z, 8)

        def number(x: X, z: SPECTRUM):
            return irfft(z, x.shape[-1] + 1)

        def longer(x: X, z: SPECTRUM):
            return irfft(rfft(x), z.shape[-1])

        def other(x: X, z: SPECTRUM):
            return irfft(rfft(x) @ z * x, x.shape[-1])

        def norm(x: X, z: SPECTRUM):
            return irfft(z, x.shape[-1], norm="ortho")

        def cut(x: X, z: SPECTRUM):
            return rfft(x, 4)

        def unpacked(x: X, z: SPECTRUM):
            return rfft(**x)

        for fn, message in (
            (missing, "the length of an array"),
            (literal, "the length of an array"),
            (number, "the length of an array"),
            (longer, "a size that is a name"),
            (other, "entries, not n"),
            (norm, "default norm"),
            (cut, "n is not supported"),
        ):
            with self.subTest(fn.__name__), self.assertRaisesRegex(ValueError, message):
                read(claim(ensures=lambda x, z, out: out == 0)(fn))

        with self.assertRaisesRegex(TypeError, "unexpected argument"):
            read(claim(ensures=lambda x, z, out: out == 0)(unpacked))

    def test_positions(self):
        """Only positions that an array of every length has need no condition."""
        w = Var("w", Vector("n // 2 + 1"))
        for k, needed in ((0, 0), (-1, 0), (1, 1), (-2, 1)):
            self.assertEqual(len(obligations(Get(w, k))), needed)
            self.assertEqual(len(obligations(Put(w, k, Constant(0)))), needed)
        partial = Binary("div", Constant(1), Get(w, 0))
        self.assertEqual(len(obligations(Put(w, 0, partial))), 1)

    def test_exact_values(self):
        four = tuple(map(Fraction, (1, 2, 3, 4)))
        self.assertEqual(rfft(four), (10, -2 + 2 * sp.I, -2))
        self.assertEqual(irfft(rfft(four), 4), four)
        self.assertEqual(irfft((1 + sp.I, 2 + sp.I), n=2), (1.5, -0.5))
        self.assertEqual(irfft((Fraction(1), sp.I), 3)[0], Fraction(1, 3))
        self.assertEqual(rfft((four, four)), (rfft(four),) * 2)
        self.assertEqual(irfft(rfft((four, four)), 4), (four, four))
        columns = tuple(zip(four, four, strict=True))
        self.assertEqual(irfft(rfft(columns, axis=0), 4, axis=0), columns)
        self.assertEqual(rfft(()), (0,))
        self.assertEqual(irfft((sp.I,), 0), ())
        self.assertEqual(irfft(((), ()), 3, axis=0), ((), (), ()))
        for args, options in (
            ((rfft(four), 6), {}),
            ((rfft(four), 4), {"axis": 1}),
            (((rfft(four),) * 3, 4), {"axis": 3}),
            ((((), ()), 8), {"axis": 0}),
            (((1,), -1), {}),
        ):
            with self.subTest(args), self.assertRaises(ValueError):
                irfft(*args, **options)
        with self.assertRaisesRegex(ValueError, "length of its result"):
            irfft(rfft(four))
        contract = read(back)
        for x in ((1,), (1, 2, 0, 1, 5), (1, 2, 0, 1, 5, 3)):
            found = evaluate(contract.body, {contract.inputs[0]: x})
            self.assertEqual(
                [sp.simplify(a - b) for a, b in zip(found, x)], [0] * len(x)
            )


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class Execution(unittest.TestCase):
    def test_formula(self):
        """Compare with the matrices of the definition in Lean."""
        import jax
        import jax.numpy as jnp
        import numpy as np

        @claim(ensures=lambda x, z, out: out[0] == rfft(x))
        def both(x: X, z: SPECTRUM):
            return rfft(x), irfft(z, x.shape[-1])

        kernel, by_row, rng = ax.jit(both), ax.jit(rows), np.random.default_rng(0)
        for n in (0, 1, 2, 3, 7, 8, 100):
            k = np.arange(n // 2 + 1)
            wave = np.exp(-2j * np.pi * np.outer(k, np.arange(n)) / max(n, 1))
            times = np.where((k == 0) | (2 * k == n), 1, 2)
            x = rng.standard_normal((2, n)).astype("float32")
            z = rng.standard_normal((2, 2, k.size)).astype("float32")
            z = z[0] + 1j * z[1]
            spectrum, array = x @ wave.T, ((z * times) @ wave.conj()).real / max(n, 1)
            with self.subTest(n):
                valid, found = kernel.checked(x[0], z[0])
                self.assertTrue(bool(valid))
                self.assertEqual(
                    [str(a.dtype) for a in found], ["complex64", "float32"]
                )
                for a, b in zip(found, (spectrum[0], array[0]), strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-4)
                for a in by_row(x):
                    np.testing.assert_allclose(a, x, atol=1e-5)
                # Outside kernels, on arrays of either library.
                for xp in (np, jnp):
                    a, b = xp.asarray(x), xp.asarray(z)
                    np.testing.assert_allclose(rfft(a), spectrum, atol=1e-4)
                    np.testing.assert_allclose(irfft(b, n), array, atol=1e-5)
                traced = jax.jit(irfft, static_argnums=1)(z, n)
                np.testing.assert_allclose(traced, array, atol=1e-5)
        with self.assertRaisesRegex(ValueError, "takes 5 entries, not 3"):
            irfft(np.ones(3), 8)
        with self.assertRaisesRegex(ValueError, "not n // 2 \\+ 1 = 5"):
            kernel(np.ones(8, "float32"), np.ones(4, "complex64"))

    def test_gradient(self):
        import jax
        import numpy as np

        for n in (5, 6):
            x = np.arange(n, dtype="float32")
            w = np.arange(1, n // 2 + 2, dtype="float32")
            kernel = ax.jit(symmetric)
            gradient = jax.grad(lambda x, w=w, kernel=kernel: kernel(x, x, w)[2])(x)
            expected = 2 * np.fft.irfft(w * np.fft.rfft(x), n)
            np.testing.assert_allclose(gradient, expected, atol=1e-4)

    def test_solver(self):
        import numpy as np

        rng = np.random.default_rng(0)
        M = np.eye(4, dtype="float32")[rng.integers(0, 4, 33)]
        k = np.arange(17)
        w = np.complex64([k / (1 + k) + 0.1, 1 + 0 * k])
        truth = rng.standard_normal((2, 4)).astype("float32")
        x, steps = ax.jit(fit)(M, w, truth @ M.T, 1e-9, 200.0)
        self.assertLess(steps, 200)
        np.testing.assert_allclose(x, truth, atol=1e-3)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def check(self, claims, status):
        def run(fn):
            options = {"invariant": INVARIANTS[fn]} if fn in INVARIANTS else {}
            return ax.verify(fn, **options)

        with ThreadPoolExecutor(4) as pool:
            for fn, report in zip(claims, pool.map(run, claims), strict=True):
                with self.subTest(fn.__name__):
                    self.assertEqual(report.status, status, report.diagnostics[:2000])

    def test_claims(self):
        self.check(CLAIMS, "PROVED")

    def test_wrong_claims(self):
        self.check(WRONG, "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
