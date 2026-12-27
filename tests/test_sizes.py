"""Sizes such as n // 2 + 1: values, refusals, execution and proofs."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.backends.exact import evaluate
from axiom.backends.lean import lean_size
from axiom.core import Below, Vector, size_text, size_value
from axiom.source_contracts import source_contract
from axiom.tools.kernel_check import check_kernel

X = ax.Vector["n"]
HALF = ax.Vector["n // 2 + 1"]
ROWS = ax.Matrix["d", "n // 2 + 1"]
LONGER = ax.Matrix["n", "n // 2 + 1"]
SHORTER = ax.Matrix["n // 2 + 1", "n"]
COMPLEX = ax.ComplexVector["n // 2 + 1"]


def claim(requires=None, *, ensures):
    options = {} if requires is None else {"requires": requires}
    return ax.verified(ensures=ensures, **options)


@claim(ensures=lambda x, w, out: (out[0] == anp.sum(w), out[1] == anp.sum(x)))
def loops(x: X, w: HALF):
    """Over both axes."""
    of_w = lax.fori_loop(0, w.shape[-1], lambda i, s: s + w[i], 0.0)
    return of_w, lax.fori_loop(0, x.shape[0], lambda i, s: s + x[i], 0.0)


# 2 * (n // 2 + 1) is n + 1 or n + 2, and real division would give n + 2.
@claim(ensures=lambda x, w, out: out >= 1)
def length(x: X, w: HALF):
    return anp.size(w) * 1.0


@claim(ensures=lambda x, w, out: 2 * out == anp.size(x) + 2)
def wrong_length(x: X, w: HALF):
    return anp.size(w) * 1.0


# There is always an entry, unlike in x.
@claim(ensures=lambda x, w, out: (out[0] == w[0], out[1] == w[-1]))
def ends(x: X, w: HALF):
    return w[0], w[-1]


@claim(ensures=lambda x, w, out: out == x[0])
def wrong_ends(x: X, w: HALF):
    return x[0]


@claim(ensures=lambda x, A, w, out: (out[0] == w @ (A.T @ (A @ w)), out[1] == A * 2))
def products(x: X, A: ROWS, w: HALF):
    rows = ax.vmap(lambda a: a + a)(A)
    return (A @ w) @ (A @ w), rows * A.shape[-1] / A.shape[1]


@claim(ensures=lambda x, z, out: out == 0)
def energy(x: X, z: COMPLEX):
    return anp.sum(z.conj() * z).imag


@claim(ensures=lambda x, w, out: out == w)
def fill(x: X, w: HALF):
    return lax.fori_loop(
        0, w.shape[0], lambda i, a: a.at[i].set(w[i]), anp.zeros_like(w)
    )


@ax.spec
def total(w: HALF):
    return anp.sum(w)


@ax.implements(total)
def by_loop(w):
    return lax.fori_loop(0, anp.size(w), lambda i, s: s + w[i], 0.0)


TRUE = [loops, length, ends, products, energy, fill, by_loop]
WRONG = [wrong_length, wrong_ends]


class Sizes(unittest.TestCase):
    def test_text(self):
        for text, normal in (
            ("n", "n"),
            ("n//2+1", "n // 2 + 1"),
            (" n // 1 + 0 ", "n"),
            ("rows + 2", "rows + 2"),
            ("e\u0301//2", "e\u0301 // 2"),
            ("n // 3", "n // 3"),
        ):
            self.assertEqual(size_text(text), normal)
            self.assertEqual(ax.Vector[text], ax.Vector[normal])
        for text in (
            "n - 1",
            "2 * n",
            "n // 0",
            "n / 2",
            "n + m",
            "2",
            "",
            "n + 1 // 2",
        ):
            with self.subTest(text), self.assertRaisesRegex(ValueError, "identifier"):
                ax.Vector[text]
        # The core takes only the normal form, so that equal sizes are equal text.
        with self.assertRaises(TypeError):
            Vector("n//2+1")

    def test_values(self):
        for n in range(6):
            self.assertEqual(size_value("n // 2 + 1", {"n": n}), n // 2 + 1)
        self.assertIsNone(size_value("m // 2", {"n": 3}))
        self.assertEqual(lean_size("n // 2 + 1"), "(n / 2 + 1 : ℕ)")
        self.assertEqual(lean_size("m // 2"), "(n_m / 2 : ℕ)")
        self.assertEqual(Below("n // 2").size, "n // 2")

    def test_different_sizes(self):
        def add(x: X, w: HALF):
            return x + w

        def past_the_end(x: X, w: HALF):
            return lax.fori_loop(0, x.shape[0], lambda i, s: s + w[i], 0.0)

        def no_axis(x: X, w: HALF):
            return w * w.shape[-2]

        for fn in (add, past_the_end, no_axis):
            with self.subTest(fn.__name__), self.assertRaises((TypeError, ValueError)):
                source_contract(claim(ensures=lambda x, w, out: out == 0)(fn).__axiom__)

    def test_exact(self):
        program = source_contract(length.__axiom__).implementation
        x, w = program.inputs
        for n in range(5):
            values = {x: (Fraction(1),) * n, w: (Fraction(1),) * (n // 2 + 1)}
            self.assertEqual(evaluate(program.body, values), n // 2 + 1)
            self.assertEqual(
                evaluate(program.body, dict(reversed(values.items()))), n // 2 + 1
            )
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            evaluate(program.body, {x: (Fraction(1),) * 4, w: (Fraction(1),) * 4})
        with self.assertRaisesRegex(ValueError, "no input determines"):
            evaluate(program.body, {w: (Fraction(1),) * 4})


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class Execution(unittest.TestCase):
    def test_kernels(self):
        import numpy as np

        for n in (0, 1, 4, 5):
            x = np.arange(n, dtype="float32")
            w = np.arange(n // 2 + 1, dtype="float32") + 1
            A = np.outer(np.float32([1, 2]), w)
            with self.subTest(n):
                valid, found = ax.jit(loops).checked(x, w)
                self.assertTrue(bool(valid))
                np.testing.assert_allclose(found, (w.sum(), x.sum()))
                self.assertEqual(ax.jit(length)(x, w), n // 2 + 1)
                np.testing.assert_allclose(ax.jit(ends)(x, w), (w[0], w[-1]))
                np.testing.assert_allclose(ax.jit(fill)(x, w), w)
                square, twice = ax.jit(products)(x, A, w)
                np.testing.assert_allclose(square, (A @ w) @ (A @ w))
                np.testing.assert_allclose(twice, 2 * A)

    def test_wrong_lengths(self):
        import numpy as np

        kernel, w = ax.jit(length), np.ones(3, "float32")
        for n in (2, 3, 6):
            with self.assertRaisesRegex(ValueError, "3 entries, not n // 2"):
                kernel(np.ones(n, "float32"), w)
        with self.assertRaisesRegex(ValueError, "no array shows the size n"):
            ax.jit(by_loop)(w)

    def test_function_for_a_matrix(self):
        import numpy as np

        @claim(ensures=lambda A, B, x, out: out == B @ (A @ x))
        def twice(A: SHORTER, B: ROWS, x: X):
            return B @ (A @ x)

        A = np.arange(12, dtype="float32").reshape(3, 4)
        B, x = A.T[:2], np.ones(4, "float32")
        kernel = ax.jit(twice)
        found = kernel(lambda v: A @ v, lambda v: B @ v, x)
        np.testing.assert_allclose(found, B @ (A @ x))

        # Here only the function shows n.
        @claim(ensures=lambda A, w, out: out == A @ w)
        def apply(A: LONGER, w: HALF):
            return A @ w

        w = np.ones(3, "float32")
        found = ax.jit(apply)(lambda v: A.T @ v, w)
        np.testing.assert_allclose(found, A.T @ w)
        with self.assertRaisesRegex(ValueError, "3 entries, not n // 2"):
            ax.jit(apply)(lambda v: A.T[:3] @ v, w)

        with self.assertRaisesRegex(ValueError, "2 entries, not"):
            kernel(lambda v: A[:2] @ v, B, x)

    def test_kernel_check(self):
        @ax.spec
        def both(x: X, w: HALF):
            return anp.sum(x) + anp.sum(w)

        @ax.implements(both)
        def swapped(x, w):
            return anp.sum(w) + anp.sum(x)

        checked = check_kernel(swapped, sizes={"n": 4})
        self.assertEqual(checked.status, "UNSUPPORTED")
        self.assertIn("n // 2 + 1", checked.reason)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def check(self, claims, status):
        with ThreadPoolExecutor(4) as pool:
            for fn, report in zip(claims, pool.map(ax.verify, claims), strict=True):
                with self.subTest(fn.__name__):
                    self.assertEqual(report.status, status, report.diagnostics[:2000])

    def test_claims(self):
        self.check(TRUE, "PROVED")

    def test_wrong_claims(self):
        self.check(WRONG, "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
