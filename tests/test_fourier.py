"""Fourier transforms: proofs for every length, exact values, and the FFT that runs."""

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
from axiom.core import COMPLEX, Fourier, Matrix, Var, Vector, walk
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.source_contracts import source_contract

X, Z = ax.Vector["n"], ax.ComplexVector["n"]
XS, ZS = ax.Matrix["d", "n"], ax.ComplexMatrix["d", "n"]
P = ax.Matrix["t", "n"]
fft, ifft = anp.fft.fft, anp.fft.ifft


def claim(requires=None, *, ensures):
    return ax.verified(requires=requires, ensures=ensures)


@claim(ensures=lambda x, z, out: (out[0] == x, out[1] == z, out[2] == x))
def twice(x: X, z: Z):
    return ifft(fft(x)), fft(ifft(z)), ifft(fft(x)).real


@claim(ensures=lambda z, out: out == z)
def wrong_twice(z: Z):
    return fft(fft(z))


@claim(ensures=lambda x, z, out: (out[0] == x, out[1] == z, out[2] == fft(z)))
def rows(x: XS, z: ZS):
    return ifft(fft(x)), ifft(fft(z, axis=0), axis=0), ax.vmap(fft)(z)


@claim(ensures=lambda z, out: out[0] == out[1])
def wrong_axis(z: ax.ComplexMatrix["n", "n"]):
    return fft(z), fft(z, axis=0)


@claim(ensures=lambda x, y, c, out: out == fft(x) + c * fft(y))
def linear(x: Z, y: X, c: ax.Complex):
    return fft(x + c * y)


@claim(ensures=lambda x, y, c, out: out == fft(x) + c * fft(y))
def linear_in_real(x: X, y: X, c: ax.Real):
    return fft(x + c * y)


@claim(lambda x, t: anp.all(t != 0), ensures=lambda x, t, out: out == x)
def undone(x: X, t: Z):
    y = ifft(t * fft(x))
    return ifft(fft(y) / t).real


@claim(ensures=lambda x, t, out: out == x)
def wrong_undone(x: X, t: Z):
    y = ifft(t * fft(x))
    return ifft(fft(y) / t).real


@claim(lambda x, w: anp.all(w > 0), ensures=lambda x, w, out: out == x)
def wrong_real_part(x: X, w: X):
    """False if w differs at k and n - k."""
    y = ifft(w * fft(x)).real
    return ifft(fft(y) / w).real


@claim(ensures=lambda x, rate, tau, out: out == x)
def time_constant(x: X, rate: X, tau: ax.Real):
    response = 1 / (1 + 1j * rate * tau)
    y = ifft(response * fft(x))
    return ifft(fft(y) * (1 + 1j * rate * tau)).real


@claim(lambda x, t: anp.all(t != 0), ensures=lambda x, t, out: out == x)
def undone_rows(x: XS, t: ZS):
    return ifft(fft(ifft(t * fft(x))) / t).real


@claim(ensures=lambda x, w, v, out: out == ifft(w * v * fft(x)))
def composed(x: Z, w: Z, v: Z):
    return ifft(w * fft(ifft(v * fft(x))))


@claim(
    ensures=lambda x, y, out: (
        out[0] == anp.size(x) * anp.sum(anp.abs(x) ** 2),
        out[1] == anp.size(x) * anp.vdot(x, y),
        out[2] == anp.size(x) * ifft(x.conj()),
    )
)
def energy(x: Z, y: Z):
    return anp.sum(anp.abs(fft(x)) ** 2), anp.vdot(fft(x), fft(y)), fft(x).conj()


@claim(ensures=lambda x, out: out == anp.sum(anp.abs(x) ** 2))
def wrong_energy(x: Z):
    return anp.sum(anp.abs(fft(x)) ** 2)


@claim(lambda x: anp.size(x) > 0, ensures=lambda x, out: out == anp.sum(x))
def first_entry(x: Z):
    return fft(x)[0]


@claim(
    lambda x, y, w: anp.all(w >= 0),
    ensures=lambda x, y, w, out: (out[0] == out[1], out[2] >= 0),
)
def filtered(x: X, y: X, w: X):
    of_x, of_y = ifft(w * fft(x)).real, ifft(w * fft(y)).real
    return y @ of_x, of_y @ x, x @ of_x


@claim(ensures=lambda x, w, out: out >= 0)
def wrong_sign(x: X, w: X):
    return x @ ifft(w * fft(x)).real


@claim(ensures=lambda x, y, w, out: out[0] == out[1])
def adjoint(x: X, y: X, w: Z):
    return y @ ifft(w * fft(x)).real, ifft(w.conj() * fft(y)).real @ x


@claim(ensures=lambda x, y, w, out: out[0] == out[1])
def wrong_adjoint(x: X, y: X, w: Z):
    return y @ ifft(w * fft(x)).real, ifft(w * fft(y)).real @ x


@claim(
    lambda M, x, w: anp.all(w >= 0),
    ensures=lambda M, x, w, out: out >= 0,
)
def through_a_map(M: P, x: X, w: ax.Vector["t"]):
    return x @ (M.T @ ifft(w * fft(M @ x)).real)


@claim(
    lambda x, y, w: anp.all(w >= 0),
    ensures=lambda x, y, w, out: (out[0] == out[1], out[2] >= 0),
)
def filtered_rows(x: XS, y: XS, w: XS):
    of_x, of_y = ifft(w * fft(x)).real, ifft(w * fft(y)).real
    return anp.sum(y * of_x), anp.sum(of_y * x), anp.sum(x * of_x)


def left(M, w, d, x):
    return ifft(w * fft(d)).real @ M - ifft(w * fft(x @ M.T)).real @ M


def residual(s, M, w, d, tol, limit):
    """Before each step of ``fit``."""
    return s[2] == left(M, w, d, s[1])


def fits(M, w, d, tol, limit, out):
    return (out[1] >= limit) | (anp.sum(left(M, w, d, out[0]) ** 2) <= tol)


def wrong_fits(M, w, d, tol, limit, out):
    gap = left(M, w.conj(), d, out[0])
    return (out[1] >= limit) | (anp.sum(gap**2) <= tol)


def _fit(
    M: P,
    w: ax.ComplexMatrix["d", "t"],
    d: ax.Matrix["d", "t"],
    tol: ax.Real,
    limit: ax.Real,
):
    """Steepest descent for one fit per row, with complex weights per frequency."""

    def step(s):
        i, x, r = s
        q = ifft(w * fft(r @ M.T)).real @ M
        curve = anp.sum(r * q)
        size = anp.where(curve > 0, anp.sum(r * r) / anp.where(curve > 0, curve, 1), 0)
        return i + 1, x + size * r, r - size * q

    b = ifft(w * fft(d)).real @ M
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
    wrong_twice,
    wrong_axis,
    wrong_undone,
    wrong_real_part,
    wrong_energy,
    wrong_sign,
    wrong_adjoint,
    wrong_fit,
]
CLAIMS = [
    twice,
    rows,
    linear,
    linear_in_real,
    undone,
    time_constant,
    undone_rows,
    composed,
    energy,
    first_entry,
    filtered,
    adjoint,
    through_a_map,
    filtered_rows,
    fit,
]


def read(fn):
    return source_contract(fn.__axiom__).implementation


class Layers(unittest.TestCase):
    def test_readers(self):
        def f(x):
            return anp.fft.fft(x)

        for shape in (("n",), ("d", "n")):
            for entry in (COMPLEX, None):
                kind = Vector if len(shape) == 1 else Matrix
                sort = kind(*shape) if entry is None else kind(*shape, entry=entry)
                for reader in (capture, from_source):
                    program = reader(f, (Var("x", sort),))
                    self.assertTrue(
                        any(isinstance(e, Fourier) for e in walk(program.body))
                    )
                    self.assertEqual(program.body.sort, kind(*shape, entry=COMPLEX))
        for sort in (Vector("n"), COMPLEX, Vector(3, COMPLEX)):
            with self.assertRaises(TypeError):
                Fourier(Var("x", sort))

    def test_unsupported(self):
        def length(x: X):
            return anp.fft.fft(x, 8)

        def norm(x: X):
            return anp.fft.fft(x, norm="ortho")

        def axis(x: X):
            return anp.fft.fft(x, axis=1)

        def number(x: ax.Real):
            return anp.fft.fft(x)

        for fn, message in (
            (length, "n is not supported"),
            (norm, "default norm"),
            (axis, "no axis 1"),
            (number, "a vector or a matrix"),
        ):
            with self.subTest(fn.__name__), self.assertRaisesRegex(ValueError, message):
                read(claim(ensures=lambda x, out: out == 0)(fn))

    def test_exact_values(self):
        half = Fraction(1, 2)
        self.assertEqual(anp.fft.fft((Fraction(1), Fraction(2))), (3, -1))
        self.assertEqual(anp.fft.ifft((Fraction(1), Fraction(2))), (3 * half, -half))
        found = anp.fft.fft(tuple(map(Fraction, (1, 2, 3, 4))))
        self.assertEqual(found, (10, -2 + 2 * sp.I, -2, -2 - 2 * sp.I))
        self.assertEqual(anp.fft.fft(()), ())

        # Values in different forms are equal: for 5 and 7, the angles have cosines
        # that do not simplify by themselves.
        @claim(ensures=lambda x, out: out == 1)
        def same(x: X):
            return anp.where(ifft(fft(x)).real == x, 1, 0)

        for x in ((1, 2, 0, 1, 5), (1, 2, 0, 1, 5, 3, 2)):
            contract = read(same)
            values = {contract.inputs[0]: tuple(map(Fraction, x))}
            self.assertEqual(evaluate(contract.body, values), (1,) * len(x))


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class Execution(unittest.TestCase):
    def test_formula(self):
        import jax
        import jax.numpy as jnp
        import numpy as np

        kernel, rng = ax.jit(twice), np.random.default_rng(0)
        by_row, sums = ax.jit(rows), ax.jit(linear)
        for n in (0, 1, 2, 3, 7, 8, 100):
            i = np.arange(n)
            matrix = np.exp(-2j * np.pi * np.outer(i, i) / max(n, 1))
            x = rng.standard_normal((2, n)).astype("float32")
            z = (x + 1j * rng.standard_normal((2, n))).astype("complex64")
            with self.subTest(n):
                valid, found = kernel.checked(x[0], z[0])
                self.assertTrue(bool(valid))
                for a, b in zip(found, (x[0], z[0], x[0]), strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-5)
                for a, b in zip(by_row(x, z), (x, z, z @ matrix), strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-4)
                one = sums(z[0], x[0], np.complex64(0))
                self.assertEqual(str(one.dtype), "complex64")
                np.testing.assert_allclose(one, z[0] @ matrix, atol=1e-4)
                # Outside kernels, on arrays of either library.
                for a in (fft(z), fft(jnp.asarray(z)), jax.jit(fft)(z)):
                    np.testing.assert_allclose(a, z @ matrix, atol=1e-4)

    def test_gradient(self):
        import jax
        import numpy as np

        kernel, x = ax.jit(filtered), np.float32([1, 2, 3, 0])
        w = np.float32([1, 2, 3, 2])
        gradient = jax.grad(lambda x: kernel(x, x, w)[2])(x)
        expected = 2 * np.fft.ifft(w * np.fft.fft(x)).real
        np.testing.assert_allclose(gradient, expected, atol=1e-5)

    def test_solver(self):
        import numpy as np

        rng = np.random.default_rng(0)
        M = np.eye(4, dtype="float32")[rng.integers(0, 4, 32)]
        k = np.minimum(np.arange(32), 32 - np.arange(32))
        w = np.complex64([k / (1 + k) + 0.1, 1 + 0 * k])
        truth = rng.standard_normal((2, 4)).astype("float32")
        x, steps = ax.jit(fit)(M, w, truth @ M.T, 1e-9, 200.0)
        self.assertLess(steps, 200)
        np.testing.assert_allclose(x, truth, atol=1e-3)

    def test_function_for_a_matrix(self):
        import numpy as np

        M = np.random.default_rng(0).standard_normal((6, 3)).astype("float32")
        x, w = np.float32([1, 2, 3]), np.float32([1, 2, 3, 4, 3, 2])
        kernel = ax.jit(through_a_map)
        found = kernel(lambda v: M @ v, x, w), kernel(M, x, w)
        np.testing.assert_allclose(*found, rtol=1e-5)

    def test_other_tools(self):
        import numpy as np

        @ax.spec
        def same(x: X):
            return x

        @ax.implements(same)
        def back(x):
            return ifft(fft(x)).real

        x = np.arange(3.0)
        with self.assertRaisesRegex(TypeError, "check_against"):
            ax.jit(back).audit([(x,)])
        report = ax.check_against(
            lambda x: np.fft.ifft(np.fft.fft(x)).real, same, [(x,)]
        )
        self.assertEqual(report.status, "PASSED")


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
