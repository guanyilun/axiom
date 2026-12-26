"""Complex numbers: reading, exact values, kernels and proofs."""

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
from axiom.core import BOOL, COMPLEX, Constant, Matrix
from axiom.source_contracts import source_contract

Z, W = ax.ComplexVector["n"], ax.ComplexVector["m"]
X, A = ax.Vector["n"], ax.ComplexMatrix["m", "n"]
P, F = ax.Matrix["m", "n"], ax.ComplexMatrix["f", "m"]


def claim(requires=None, *, ensures):
    return ax.verified(requires=requires, ensures=ensures)


# Each function with the claim about it: PROVED, and UNKNOWN if it is false.


@claim(ensures=lambda x, z, c, out: out == c * z + x)
def mixed(x: X, z: Z, c: ax.Complex):
    return x + z * c


@claim(ensures=lambda z, out: out == anp.sum(z.real**2 + z.imag**2))
def squares(z: Z):
    return anp.vdot(z, z).real


@claim(ensures=lambda z, out: out >= 0)
def norm(z: Z):
    return anp.vdot(z, z).real


@claim(ensures=lambda z, out: out >= 0)
def wrong_norm(z: Z):
    return (z @ z).real


@claim(ensures=lambda z, out: out == z)
def parts(z: Z):
    return z.real + 1j * z.imag


@claim(ensures=lambda z, out: out == z)
def wrong_parts(z: Z):
    return z.real - 1j * z.imag


@claim(lambda x, t: anp.all(t != 0), ensures=lambda x, t, out: out == x)
def undo(x: X, t: Z):
    return ((x * t) / t).real


@claim(ensures=lambda x, t, out: out == x)
def wrong_undo(x: X, t: Z):
    return ((x * t) / t).real


@claim(ensures=lambda z, out: out**2 == z.real**2 + z.imag**2)
def modulus(z: ax.Complex):
    return anp.abs(z)


@claim(ensures=lambda w, tau, out: out * (1 + 1j * w * tau) == 1)
def one_pole(w: ax.Real, tau: ax.Real):
    return 1 / (1 + 1j * w * tau)


@claim(ensures=lambda M, x, y, out: out == M @ x + 1j * (M @ y))
def linear(M: P, x: X, y: X):
    return M @ (x + 1j * y)


@claim(ensures=lambda M, z, w, out: out == anp.vdot(w, M @ z))
def adjoint(M: A, z: Z, w: W):
    return anp.vdot(M.T.conj() @ w, z)


@claim(ensures=lambda M, z, w, out: out == anp.vdot(w, M @ z))
def wrong_adjoint(M: A, z: Z, w: W):
    return anp.vdot(M.T @ w, z)


@claim(ensures=lambda M, z, out: out == M @ z.real)
def real_matrix(M: P, z: Z):
    return (M @ z).real


@claim(ensures=lambda M, z, out: out == M @ z.real)
def wrong_real_matrix(M: A, z: Z):
    return (M @ z).real


@claim(lambda w, z: anp.all(w >= 0), ensures=lambda w, z, out: out >= 0)
def positive(w: X, z: Z):
    return anp.vdot(z, w * z).real


@claim(ensures=lambda w, x, y, out: out == anp.vdot(y, w * x).conj())
def hermitian(w: X, x: Z, y: Z):
    return anp.vdot(x, w * y)


@claim(ensures=lambda x, z, out: out == anp.where(x > 0, z, 0))
def masked(x: X, z: Z):
    return anp.where(x > 0, 1, 0) * z


@claim(ensures=lambda z, out: out == anp.sum(z))
def total(z: Z):
    return lax.scan(lambda s, a: (s + a, None), 0j, z)[0]


@claim(ensures=lambda M, z, out: out == M @ z)
def rows(M: A, z: Z):
    return ax.vmap(lambda a: a @ z)(M)


@claim(ensures=lambda z, out: out == z + 1)
def filled(z: Z):
    return lax.fori_loop(
        0, anp.size(z), lambda i, s: s.at[i].set(z[i] + 1), anp.zeros_like(z)
    )


@claim(ensures=lambda z, out: out == anp.sum(z) * anp.conj(anp.sum(z)))
def two_sums(z: Z):
    s, t = lax.fori_loop(
        0,
        anp.size(z),
        lambda i, s: (s[0] + z[i], s[1] + z[i].conj()),
        (0j, 0j),
    )
    return s * t


def sums(i, s, z):
    """Before step i of ``two_sums``."""
    return (s[0] == anp.sum(z[:i])) & (s[1] == anp.sum(anp.conj(z[:i])))


def normal(M, F, w, x):
    """A real map, a filter between transforms, and back."""
    return M.T @ (F.T.conj() @ (w * (F @ (M @ x)))).real


def _residual(M, F, w, d, x):
    return M.T @ (F.T.conj() @ (w * (F @ d))).real - normal(M, F, w, x)


def residual(s, M, F, w, d, tol, limit):
    """Before each step of ``filtered``."""
    return s[2] == _residual(M, F, w, d, s[1])


def solves(M, F, w, d, tol, limit, out):
    return (out[1] >= limit) | (anp.sum(_residual(M, F, w, d, out[0]) ** 2) <= tol)


def wrong_solves(M, F, w, d, tol, limit, out):
    """With the transpose of F in place of its adjoint."""
    left = M.T @ (F.T @ (w * (F @ (d - M @ out[0])))).real
    return (out[1] >= limit) | (anp.sum(left**2) <= tol)


def _filtered(
    M: P,
    F: F,
    w: ax.ComplexVector["f"],
    d: ax.Vector["m"],
    tol: ax.Real,
    limit: ax.Real,
):
    def step(s):
        i, x, r = s
        q = M.T @ (F.T.conj() @ (w * (F @ (M @ r)))).real
        curve = r @ q
        size = anp.where(curve > 0, (r @ r) / anp.where(curve > 0, curve, 1), 0)
        return i + 1, x + size * r, r - size * q

    def running(s):
        return (s[0] < limit) & (s[2] @ s[2] > tol)

    b = M.T @ (F.T.conj() @ (w * (F @ d))).real
    i, x, _ = lax.while_loop(running, step, (0, anp.zeros_like(b), b))
    return x, i


filtered = claim(ensures=solves)(_filtered)
wrong_filtered = claim(ensures=wrong_solves)(_filtered)

INVARIANTS = {two_sums: sums, filtered: residual, wrong_filtered: residual}
WRONG = {
    wrong_norm,
    wrong_parts,
    wrong_undo,
    wrong_adjoint,
    wrong_real_matrix,
    wrong_filtered,
}
CLAIMS = [
    mixed,
    squares,
    norm,
    wrong_norm,
    parts,
    wrong_parts,
    undo,
    wrong_undo,
    modulus,
    one_pole,
    linear,
    adjoint,
    wrong_adjoint,
    real_matrix,
    wrong_real_matrix,
    positive,
    hermitian,
    masked,
    total,
    rows,
    filled,
    two_sums,
    filtered,
    wrong_filtered,
]


def program(fn):
    """The function without a claim."""
    return ax.verified(ensures=lambda *args: args[0] == args[0])(fn)


@program
def changed(z: Z, a: ax.Real):
    return z.at[0].set(a).at[-1].add(1j)


@program
def reduced(M: A):
    return (
        anp.sum(M, axis=0),
        anp.prod(M, axis=1),
        anp.cumsum(M, axis=1),
        anp.mean(M),
    )


@program
def powers(z: Z, c: ax.Complex):
    return z**2, c**3, z / c, 1 / z, anp.abs(z), anp.square(z)


@program
def branches(z: ax.Complex, a: ax.Real):
    return lax.cond(a > 0, lambda t: t * 1j, lambda t: t.conj(), z)


@program
def mapped(M: A, z: Z):
    return ax.vmap(lambda a: (anp.vdot(a, z), a * z))(M)


@program
def of_reals(x: X):
    return x.imag, x.real, x.conj(), anp.conj(x)


@program
def compared(z: Z, w: Z):
    return anp.where(z == w, z, 0j), anp.where(z != 1, 1, w)


@program
def products(z: Z, x: X):
    return z @ x, x @ z, anp.dot(z, z), anp.vdot(x, z), anp.vdot(z, x)


@program
def scanned(z: Z):
    return lax.scan(lambda s, a: (s + a, s * a), 0j, z)


@program
def created(z: Z):
    return anp.ones_like(z), anp.full_like(z, 2j), anp.full_like(z.real, 2)


@program
def after_empty(z: Z):
    return anp.sum(z) - 1j, anp.prod(z) / 1j, z @ z


@program
def times(z: Z, a: ax.Complex):
    return z * a


@program
def over(z: Z, a: ax.Complex):
    return z / a


@program
def cubed(z: ax.Complex):
    return z**3


@program
def squared(z: Z):
    return z**2, anp.square(z)


@program
def multiplied(z: Z):
    return anp.prod(z)


@program
def there_and_back(M: P, F: F, x: X):
    return M.T @ (F.T.conj() @ (F @ (M @ x))), M @ (x * 1j)


@program
def entries(M: A):
    return M[0], M[:, 1], M[1, 2], M.T


half = Fraction(1, 2)
VECTOR = ((1, 2), (3, -1), (-2, half))
MATRIX = (((0, 5), (1, 4), (2, 3)), ((3, 2), (4, 1), (5, 0)))
REALS = (Fraction(1), Fraction(-2), Fraction(3))
# Complex numbers are pairs of their parts.
POINTS = [
    (changed, (VECTOR, Fraction(2))),
    (reduced, (MATRIX,)),
    (powers, (VECTOR, (2, -1))),
    (branches, ((1, 2), Fraction(-1))),
    (branches, ((1, 2), Fraction(1))),
    (mapped, (MATRIX, VECTOR)),
    (of_reals, (REALS,)),
    (compared, (VECTOR, ((1, 2), (1, 0), (1, 0)))),
    (products, (VECTOR, REALS)),
    (scanned, (VECTOR,)),
    (created, (VECTOR,)),
    (entries, (MATRIX,)),
]


def converted(value, number):
    """The value with each pair of parts replaced by one number."""
    if not isinstance(value, tuple):
        return value
    if len(value) == 2 and not isinstance(value[0], tuple):
        return number(*value)
    return tuple(converted(v, number) for v in value)


def exact(value):
    return converted(value, lambda a, b: sp.Rational(a) + sp.I * sp.Rational(b))


class Reading(unittest.TestCase):
    def point(self, fn, *values):
        """What the exact evaluator takes."""
        contract = source_contract(fn.__axiom__).implementation
        return contract.body, dict(zip(contract.inputs, values, strict=True))

    def test_literals(self):
        self.assertEqual(Constant(1 + 2j), Constant((1, 2), COMPLEX))
        for value, sort in (((1j, 2), COMPLEX), (1j, BOOL), ((1, 2, 3), COMPLEX)):
            with self.subTest(value), self.assertRaises(TypeError):
                Constant(value, sort)
        with self.assertRaises(TypeError):
            Matrix("n", "n", symmetric=True, entry=COMPLEX)

    def test_unsupported(self):
        def order(z: ax.Complex, w: ax.Complex):
            return anp.where(z < w, 1, 0)

        def exponential(z: Z):
            return anp.exp(z)

        def largest(z: Z):
            return anp.max(z)

        def store(x: X, c: ax.Complex):
            return x.at[0].set(c)

        for fn, message in (
            (order, "no order"),
            (exponential, "complex"),
            (largest, "complex"),
            (store, "cannot hold a complex one"),
        ):
            with (
                self.subTest(fn.__name__),
                self.assertRaisesRegex((TypeError, ValueError), message),
            ):
                source_contract(program(fn).__axiom__)
        with self.assertRaisesRegex((TypeError, ValueError), "named sizes"):
            ax.ComplexVector[3]

    def test_exact_values(self):
        z, w = 1 + 2 * sp.I, 3 - sp.I
        self.assertEqual(anp.vdot((z, w), (z, w)), 15)
        self.assertEqual(anp.abs(3 + 4j), 5)
        found = evaluate(*self.point(after_empty, ()))
        self.assertEqual([sp.expand(v) for v in found], [-sp.I, -sp.I, 0])
        for bad in (sp.oo, sp.zoo, sp.I * sp.oo, sp.nan, 1.5 * sp.I):
            with self.subTest(bad), self.assertRaisesRegex(TypeError, "exact"):
                evaluate(*self.point(branches, bad, Fraction(1)))
        contract = source_contract(products.__axiom__).implementation
        values = dict(zip(contract.inputs, ((z, w), (2, 1)), strict=True))
        found = evaluate(contract.body, values)
        self.assertEqual(
            [sp.expand(v) for v in found],
            [
                5 + 3 * sp.I,
                5 + 3 * sp.I,
                sp.expand(z**2 + w**2),
                5 + 3 * sp.I,
                5 - 3 * sp.I,
            ],
        )


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class Kernels(unittest.TestCase):
    def arrays(self, value):
        import numpy as np

        found = np.asarray(converted(value, complex))
        return found.astype(float) if found.dtype == object else found

    def assertClose(self, found, expected):
        import numpy as np

        expected = np.vectorize(complex)(np.array(expected, dtype=object))
        np.testing.assert_allclose(np.asarray(found), expected, rtol=1e-5)

    def test_same_as_exact(self):
        for fn, values in POINTS:
            with self.subTest(fn.__name__):
                valid, found = ax.jit(fn).checked(*map(self.arrays, values))
                self.assertTrue(bool(valid))
                contract = source_contract(fn.__axiom__).implementation
                env = dict(zip(contract.inputs, map(exact, values), strict=True))
                expected = evaluate(contract.body, env)
                if not isinstance(found, tuple):
                    found, expected = (found,), (expected,)
                for a, b in zip(found, expected, strict=True):
                    self.assertClose(a, b)

    def test_types(self):
        import numpy as np

        kernel = ax.jit(products)
        z = self.arrays(VECTOR).astype("complex64")
        x = np.array([1, -2, 3], "float32")
        self.assertEqual(str(kernel(z, x)[0].dtype), "complex64")
        self.assertEqual(str(kernel(x, x)[0].dtype), "complex64")
        with self.assertRaisesRegex((TypeError, ValueError), "real"):
            kernel(z, z)
        empty = np.zeros(0, "complex64")
        each = ax.jit(scanned)(empty)[1]
        self.assertEqual((each.shape, str(each.dtype)), ((0,), "complex64"))
        self.assertClose(ax.jit(after_empty)(empty), [-1j, -1j, 0])

    def test_flags(self):
        import numpy as np

        kernel = ax.jit(powers)
        for bad in (complex(1, np.nan), complex(np.inf, 0), 0j, 1e-30 + 0j):
            with self.subTest(bad):
                valid, _ = kernel.checked(
                    np.array([bad], "complex64"), np.complex64(1j)
                )
                self.assertFalse(bool(valid))

    def test_lost_parts(self):
        """One part that becomes zero next to one that does not."""
        import numpy as np

        small, big = 2.0**-80, 2.0**80
        z, one = complex(1, small), complex(1, 1)
        for fn, args, good in (
            (times, ([z], complex(small)), False),
            (times, ([z], complex(2)), True),
            (times, ([z], 1j), True),
            (times, ([one], one), True),
            (times, ([0j], one), True),
            (times, ([z], z), True),
            (over, ([z], complex(big)), False),
            (over, ([z], complex(2)), True),
            (over, ([one], one.conjugate()), True),
            (over, ([one], complex(1, small)), True),
            (cubed, (complex(small, 1),), True),
            (cubed, (complex(2.0**-40, small),), False),
            (squared, ([complex(2.0**-30, 2.0**-125)],), False),
            (squared, ([z, one],), True),
            (multiplied, ([z, complex(small)],), False),
            (multiplied, ([one, one, 0j],), True),
            (multiplied, ([one, one, z],), True),
        ):
            with self.subTest(fn.__name__, args=args):
                args = [np.asarray(a, "complex64") for a in args]
                self.assertEqual(bool(ax.jit(fn).checked(*args)[0]), good)

    def test_function_for_a_real_matrix(self):
        import numpy as np

        rng = np.random.default_rng(0)
        M = rng.normal(size=(4, 3)).astype("float32")
        F = (rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4))).astype("complex64")
        x = rng.normal(size=3).astype("float32")
        kernel = ax.jit(there_and_back)
        expected = M.T @ (F.T.conj() @ (F @ (M @ x))), M @ (x * 1j)
        for found in (kernel(M, F, x), kernel(lambda v: M @ v, F, x)):
            for a, b in zip(found, expected, strict=True):
                self.assertClose(a, b)

    def test_gradient(self):
        """The conjugate of the direction of steepest ascent, as in JAX."""
        import jax
        import jax.numpy as jnp

        kernel = ax.jit(norm)
        z = jnp.array(self.arrays(VECTOR))
        self.assertClose(jax.grad(kernel)(z), 2 * self.arrays(VECTOR).conj())
        self.assertClose(jax.jit(jax.vmap(kernel))(jnp.stack([z, 2 * z])), [19.25, 77])


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_claims(self):
        def run(fn):
            options = {"invariant": INVARIANTS[fn]} if fn in INVARIANTS else {}
            return ax.verify(fn, **options)

        with ThreadPoolExecutor(4) as pool:
            reports = list(pool.map(run, CLAIMS))
        for fn, report in zip(CLAIMS, reports, strict=True):
            with self.subTest(fn.__name__):
                self.assertEqual(report.status, "UNKNOWN" if fn in WRONG else "PROVED")


if __name__ == "__main__":
    unittest.main()
