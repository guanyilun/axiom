"""One matrix per row: stacks of matrices with ax.vmap, also between transforms."""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.backends.exact import evaluate
from axiom.core import (
    COMPLEX,
    REAL,
    At,
    Below,
    Binary,
    Constant,
    Length,
    Let,
    Loop,
    Mask,
    PutAt,
    Stack,
    Tuple,
    Unary,
    Var,
    Vector,
    size_names,
    walk,
)
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.source_contracts import source_contract

BLOCKS, FACTORS = ax.Matrix["f", "d", "d"], ax.Matrix["f", "d", "m"]
ROWS, DATA = ax.Matrix["f", "d"], ax.Matrix["d", "n"]
MAP = ax.Matrix["f", "n"]
SPECTRAL = ax.ComplexMatrix["n // 2 + 1", "d", "d"]
SPECTRAL_FACTORS = ax.ComplexMatrix["n // 2 + 1", "d", "m"]
rfft, irfft = anp.fft.rfft, anp.fft.irfft


def claim(requires=None, *, ensures):
    return ax.verified(requires=requires, ensures=ensures)


def times(B, y):
    return ax.vmap(lambda M, r: M @ r)(B, y)


def filtered(B, x):
    return irfft(times(B, rfft(x).T).T, x.shape[-1])


def low_rank(U, x):
    y = ax.vmap(lambda M, r: M @ (M.T.conj() @ r))(U, rfft(x).T)
    return irfft(y.T, x.shape[-1])


def same(*args):
    return args[-1][0] == args[-1][1]


def positive(*args):
    return args[-1] >= 0


@claim(ensures=lambda B, x, y, c, out: out == times(B, x) + c * times(B, y))
def linear(B: BLOCKS, x: ROWS, y: ROWS, c: ax.Real):
    return ax.vmap(lambda M, r: M @ r)(B, x + c * y)


@claim(ensures=lambda B, C, x, out: out == times(C, times(B, x)))
def composed(B: BLOCKS, C: BLOCKS, x: ROWS):
    return ax.vmap(lambda M, N, r: (N @ M) @ r)(B, C, x)


@claim(ensures=lambda B, C, x, out: out == times(B, times(C, x)))
def wrong_order(B: BLOCKS, C: BLOCKS, x: ROWS):
    return ax.vmap(lambda M, N, r: (N @ M) @ r)(B, C, x)


@claim(ensures=lambda A, x, out: out == x @ A)
def one_matrix(A: ax.Matrix["d", "d"], x: ROWS):
    return ax.vmap(lambda r: r @ A)(x)


@claim(ensures=same)
def transposed(B: BLOCKS, x: ROWS, y: ROWS):
    ahead = ax.vmap(lambda M, r: M @ r)(B, x)
    back = ax.vmap(lambda M, r: M.T @ r)(B, y)
    return anp.sum(y * ahead), anp.sum(back * x)


@claim(ensures=same)
def wrong_transposed(B: BLOCKS, x: ROWS, y: ROWS):
    ahead = ax.vmap(lambda M, r: M @ r)(B, x)
    back = ax.vmap(lambda M, r: M @ r)(B, y)
    return anp.sum(y * ahead), anp.sum(back * x)


@claim(ensures=same)
def symmetric_part(B: BLOCKS, x: ROWS, y: ROWS):
    of_x = ax.vmap(lambda M, r: (M + M.T) @ r)(B, x)
    of_y = ax.vmap(lambda M, r: (M + M.T) @ r)(B, y)
    return anp.sum(y * of_x), anp.sum(of_y * x)


@claim(ensures=same)
def subtracted(U: FACTORS, w: ROWS, x: ROWS, y: ROWS):
    of_x = ax.vmap(lambda M, v, r: v * r - M @ (M.T @ r))(U, w, x)
    of_y = ax.vmap(lambda M, v, r: v * r - M @ (M.T @ r))(U, w, y)
    return anp.sum(y * of_x), anp.sum(of_y * x)


@claim(lambda U, w, x: anp.all(w >= 0), ensures=positive)
def positive_rows(U: FACTORS, w: ROWS, x: ROWS):
    return anp.sum(x * ax.vmap(lambda M, v, r: v * r + M @ (M.T @ r))(U, w, x))


@claim(ensures=positive)
def wrong_weights(U: FACTORS, w: ROWS, x: ROWS):
    return anp.sum(x * ax.vmap(lambda M, v, r: v * r + M @ (M.T @ r))(U, w, x))


@claim(lambda U, s, x: anp.all(s >= 0), ensures=positive)
def weighted_factors(U: FACTORS, s: ax.Matrix["f", "m"], x: ROWS):
    return 2 * anp.sum(x * ax.vmap(lambda M, v, r: M @ (v * (M.T @ r)))(U, s, x))


@claim(ensures=positive)
def through_a_map(U: FACTORS, F: MAP, x: DATA):
    y = ax.vmap(lambda M, r: M @ (M.T @ r))(U, F @ x.T)
    return anp.sum(x * (F.T @ y).T)


@claim(ensures=lambda B, x, y, c, out: out == filtered(B, x) + c * filtered(B, y))
def linear_filter(B: SPECTRAL, x: DATA, y: DATA, c: ax.Real):
    spectrum = rfft(x + c * y).T
    return irfft(ax.vmap(lambda M, r: M @ r)(B, spectrum).T, x.shape[-1])


@claim(ensures=same)
def adjoint_filter(B: SPECTRAL, x: DATA, y: DATA):
    n = x.shape[-1]
    ahead = irfft(ax.vmap(lambda M, r: M @ r)(B, rfft(x).T).T, n)
    back = irfft(ax.vmap(lambda M, r: M.T.conj() @ r)(B, rfft(y).T).T, n)
    return anp.sum(y * ahead), anp.sum(back * x)


@claim(ensures=same)
def wrong_adjoint(B: SPECTRAL, x: DATA, y: DATA):
    """The transpose without the conjugate."""
    n = x.shape[-1]
    ahead = irfft(ax.vmap(lambda M, r: M @ r)(B, rfft(x).T).T, n)
    back = irfft(ax.vmap(lambda M, r: M.T @ r)(B, rfft(y).T).T, n)
    return anp.sum(y * ahead), anp.sum(back * x)


@claim(lambda U, w, x: anp.all(w >= 0), ensures=positive)
def positive_filter(U: SPECTRAL_FACTORS, w: ax.Matrix["n // 2 + 1", "d"], x: DATA):
    y = ax.vmap(lambda M, v, r: v * r + M @ (M.T.conj() @ r))(U, w, rfft(x).T)
    return anp.sum(x * irfft(y.T, x.shape[-1]))


@claim(ensures=positive)
def wrong_sign(U: SPECTRAL_FACTORS, x: DATA):
    """A complex matrix times its transpose can be negative."""
    y = ax.vmap(lambda M, r: M @ (M.T @ r))(U, rfft(x).T)
    return anp.sum(x * irfft(y.T, x.shape[-1]))


@claim(ensures=lambda U, x, y, out: (out[0] == out[1], out[2] >= 0))
def by_column(U: SPECTRAL_FACTORS, x: ax.Matrix["n", "d"], y: ax.Matrix["n", "d"]):
    n = x.shape[0]
    of_x = ax.vmap(lambda M, r: M @ (M.T.conj() @ r))(U, rfft(x, axis=0))
    of_y = ax.vmap(lambda M, r: M @ (M.T.conj() @ r))(U, rfft(y, axis=0))
    x_filtered = irfft(of_x, n, axis=0)
    y_filtered = irfft(of_y, n, axis=0)
    return anp.sum(y * x_filtered), anp.sum(y_filtered * x), anp.sum(x * x_filtered)


@claim(ensures=lambda U, x, y, out: (out[0] == out[1], out[2] >= 0))
def whole_spectrum(U: ax.ComplexMatrix["n", "d", "m"], x: DATA, y: DATA):
    of_x = ax.vmap(lambda M, r: M @ (M.T.conj() @ r))(U, anp.fft.fft(x).T)
    of_y = ax.vmap(lambda M, r: M @ (M.T.conj() @ r))(U, anp.fft.fft(y).T)
    x_filtered = anp.fft.ifft(of_x.T).real
    y_filtered = anp.fft.ifft(of_y.T).real
    return anp.sum(y * x_filtered), anp.sum(y_filtered * x), anp.sum(x * x_filtered)


@claim(ensures=lambda B, x, out: out == anp.sum(times(B, x)))
def loop_total(B: BLOCKS, x: ROWS):
    return lax.fori_loop(0, x.shape[0], lambda k, s: s + anp.sum(B[k] @ x[k]), 0)


@claim(ensures=lambda B, c, out: c**2 >= 0)
def whole_stack(B: BLOCKS, c: ax.Real):
    return lax.cond(c > 0, lambda: B, lambda: B)


def symmetric(B):
    return ax.vmap(lambda M: anp.all(M == M.T))(B)


def hermitian(B):
    return ax.vmap(lambda M: anp.all(M == M.T.conj()))(B)


def inverse(B, C):
    return ax.vmap(lambda M, N: anp.all(M @ N == anp.eye(M.shape[0])))(B, C)


@claim(lambda B, x, y: symmetric(B), ensures=same)
def symmetric_blocks(B: BLOCKS, x: ROWS, y: ROWS):
    of_x = ax.vmap(lambda M, r: M @ r)(B, x)
    of_y = ax.vmap(lambda M, r: M @ r)(B, y)
    return anp.sum(y * of_x), anp.sum(of_y * x)


@claim(lambda B, x, y: ax.vmap(lambda r: anp.all(r >= 0))(x), ensures=same)
def wrong_condition(B: BLOCKS, x: ROWS, y: ROWS):
    of_x = ax.vmap(lambda M, r: M @ r)(B, x)
    of_y = ax.vmap(lambda M, r: M @ r)(B, y)
    return anp.sum(y * of_x), anp.sum(of_y * x)


@claim(
    lambda B, C, x: inverse(B, C),
    ensures=lambda B, C, x, out: (out[0] == x, out[1] == x),
)
def inverse_blocks(B: BLOCKS, C: BLOCKS, x: ROWS):
    """For square matrices, on both sides."""
    first = ax.vmap(lambda M, N, r: M @ (N @ r))(B, C, x)
    return first, ax.vmap(lambda M, N, r: N @ (M @ r))(B, C, x)


@claim(lambda B, C, x: inverse(B, C), ensures=lambda B, C, x, out: out == x)
def wrong_inverse(B: BLOCKS, C: BLOCKS, x: ROWS):
    return ax.vmap(lambda M, r: M @ (M @ r))(C, x)


@claim(lambda B, C, x, y: (inverse(B, C), hermitian(B)), ensures=same)
def hermitian_inverse(B: SPECTRAL, C: SPECTRAL, x: DATA, y: DATA):
    """The inverse of a Hermitian matrix is Hermitian."""
    n = x.shape[-1]
    of_x = irfft(ax.vmap(lambda M, r: M @ r)(C, rfft(x).T).T, n)
    of_y = irfft(ax.vmap(lambda M, r: M @ r)(C, rfft(y).T).T, n)
    return anp.sum(y * of_x), anp.sum(of_y * x)


@claim(lambda B, x, y: symmetric(B), ensures=same)
def wrong_hermitian(B: SPECTRAL, x: DATA, y: DATA):
    """Symmetric complex matrices are not Hermitian."""
    n = x.shape[-1]
    of_x = irfft(ax.vmap(lambda M, r: M @ r)(B, rfft(x).T).T, n)
    of_y = irfft(ax.vmap(lambda M, r: M @ r)(B, rfft(y).T).T, n)
    return anp.sum(y * of_x), anp.sum(of_y * x)


@claim(lambda B, C, x: inverse(B, C), ensures=lambda B, C, x, out: out == x)
def undone_filter(
    B: ax.Matrix["n // 2 + 1", "d", "d"],
    C: ax.Matrix["n // 2 + 1", "d", "d"],
    x: DATA,
):
    n = x.shape[-1]
    y = irfft(ax.vmap(lambda M, r: M @ r)(C, rfft(x).T).T, n)
    return irfft(ax.vmap(lambda M, r: M @ r)(B, rfft(y).T).T, n)


@claim(lambda B, C, x: inverse(B, C), ensures=lambda B, C, x, out: out == x)
def undone_whole_spectrum(
    B: ax.ComplexMatrix["n", "d", "d"],
    C: ax.ComplexMatrix["n", "d", "d"],
    x: ax.ComplexMatrix["d", "n"],
):
    y = anp.fft.ifft(ax.vmap(lambda M, r: M @ r)(C, anp.fft.fft(x).T).T)
    return anp.fft.ifft(ax.vmap(lambda M, r: M @ r)(B, anp.fft.fft(y).T).T)


@claim(lambda B, x: ax.vmap(lambda M: anp.all(M @ M == M))(B), ensures=same)
def projections(B: BLOCKS, x: ROWS):
    twice = ax.vmap(lambda M, r: M @ (M @ r))(B, x)
    return twice, ax.vmap(lambda M, r: M @ r)(B, x)


@claim(lambda B, C, x, k: inverse(B, C), ensures=lambda B, C, x, k, out: out == x)
def undone_in_loop(B: BLOCKS, C: BLOCKS, x: ROWS, k: ax.Vector["k"]):
    def step(i, s):
        return ax.vmap(lambda M, N, r: M @ (N @ r))(B, C, s)

    return lax.fori_loop(0, k.shape[0], step, x)


SQUARE, VECTOR = ax.Matrix["d", "d"], ax.Vector["d"]


@claim(
    lambda M, N, x, y: (anp.all(M @ N == anp.eye(x.shape[0])), anp.all(M == M.T)),
    ensures=lambda M, N, x, y, out: (out[0] == out[1], out[2] == x),
)
def one_inverse(M: SQUARE, N: SQUARE, x: VECTOR, y: VECTOR):
    return y @ (N @ x), (N @ y) @ x, N @ (M @ x)


@claim(lambda F, x: anp.all(F.T @ F == anp.eye(x.shape[0])), ensures=same)
def isometry(F: ax.Matrix["n", "d"], x: VECTOR):
    return anp.sum((F @ x) ** 2), anp.sum(x**2)


@claim(lambda F, x: anp.all(F @ F.T == anp.eye(F.shape[0])), ensures=same)
def wrong_isometry(F: ax.Matrix["n", "d"], x: VECTOR):
    return anp.sum((F @ x) ** 2), anp.sum(x**2)


@claim(ensures=lambda M, x, out: out == M @ x + x)
def identity(M: SQUARE, x: VECTOR):
    return (M + anp.eye(x.shape[0])) @ x


def residual(s, P, U, data, tol, limit):
    """Before each step of ``fit``."""
    return s[2] == low_rank(U, data) @ P - low_rank(U, s[1] @ P.T) @ P


def fits(P, U, data, tol, limit, out):
    rest = low_rank(U, data) @ P - low_rank(U, out[0] @ P.T) @ P
    return (out[1] >= limit) | (anp.sum(rest**2) <= tol)


@claim(ensures=fits)
def fit(
    P: ax.Matrix["n", "p"],
    U: SPECTRAL_FACTORS,
    data: DATA,
    tol: ax.Real,
    limit: ax.Real,
):
    """Steepest descent, with rows that are coupled at every frequency."""
    n = data.shape[-1]

    def step(s):
        i, x, r = s
        y = ax.vmap(lambda M, v: M @ (M.T.conj() @ v))(U, rfft(r @ P.T).T)
        q = irfft(y.T, n) @ P
        curvature = anp.sum(r * q)
        safe = anp.where(curvature > 0, curvature, 1)
        a = anp.where(curvature > 0, anp.sum(r * r) / safe, 0)
        return i + 1, x + a * r, r - a * q

    y = ax.vmap(lambda M, v: M @ (M.T.conj() @ v))(U, rfft(data).T)
    b = irfft(y.T, n) @ P
    i, x, _ = lax.while_loop(
        lambda s: (s[0] < limit) & (anp.sum(s[2] ** 2) > tol),
        step,
        (0, anp.zeros_like(b), b),
    )
    return x, i


INVARIANTS = {fit: residual, undone_in_loop: lambda i, s, B, C, x, k: s == x}
CLAIMS = [
    linear,
    composed,
    one_matrix,
    transposed,
    symmetric_part,
    subtracted,
    positive_rows,
    weighted_factors,
    through_a_map,
    linear_filter,
    adjoint_filter,
    positive_filter,
    by_column,
    whole_spectrum,
    loop_total,
    fit,
    symmetric_blocks,
    inverse_blocks,
    hermitian_inverse,
    undone_filter,
    undone_whole_spectrum,
    projections,
    undone_in_loop,
    one_inverse,
    isometry,
    identity,
]
WRONG = [
    wrong_order,
    wrong_transposed,
    wrong_weights,
    wrong_adjoint,
    wrong_sign,
    wrong_condition,
    wrong_inverse,
    wrong_hermitian,
    wrong_isometry,
]


def symmetric_of(B):
    return ax.vmap(lambda M: anp.all(M == M.T))(B)


def symmetric_entries(B):
    return ax.vmap(lambda M: M == M.T)(B)


class Layers(unittest.TestCase):
    def test_annotation(self):
        self.assertEqual(BLOCKS.sort, Stack("f", "d", "d"))
        self.assertEqual(SPECTRAL.sort, Stack("n // 2 + 1", "d", "d", COMPLEX))
        self.assertEqual(size_names([SPECTRAL_FACTORS.sort]), ("n", "d", "m"))
        for sizes in (("f",), ("f", "d", "d", "d"), (3, 2, 2), ("f", 2, 2), "f"):
            for kind in (ax.Matrix, ax.ComplexMatrix):
                with self.subTest(sizes), self.assertRaises(ValueError):
                    kind[sizes]

    def test_readers(self):
        def f(B, y):
            return ax.vmap(lambda M, r: M @ r)(B, y)

        for reader in (capture, from_source):
            B, y = Var("B", BLOCKS.sort), Var("y", ROWS.sort)
            body = reader(f, (B, y)).body
            self.assertEqual(body.sort, ROWS.sort)
            (loop,) = (e for e in walk(body) if isinstance(e, Loop))
            self.assertEqual(loop.stop.size, "f")

    def test_used_one_matrix_at_a_time(self):
        def add(B):
            return B + B

        def scale(B):
            return 2 * B

        def negative(B):
            return -B

        def total(B):
            return anp.sum(B)

        def transpose(B):
            return B.T

        def product(B):
            return B @ B

        def first(B):
            return B[0]

        def compare(B):
            return anp.where(B > 0, 1, 0)

        def real(B):
            return B.real

        B = Var("B", BLOCKS.sort)
        for reader in (capture, from_source):
            for fn in (
                *(add, scale, negative, total, transpose),
                *(product, first, compare, real),
            ):
                with (
                    self.subTest(fn.__name__, reader=reader.__name__),
                    self.assertRaisesRegex(TypeError, "one matrix at a time"),
                ):
                    reader(fn, (B,))

        def size(B):
            return anp.size(B)

        def columns(B):
            return ax.vmap(lambda M: anp.sum(M), in_axes=1)(B)

        def matrices(B):
            return ax.vmap(lambda M: M + M)(B)

        for reader in (capture, from_source):
            for fn, error in (
                (size, "needs an axis"),
                (columns, "first axis"),
                (matrices, "returns numbers and vectors"),
            ):
                with self.subTest(error), self.assertRaisesRegex(TypeError, error):
                    reader(fn, (B,))
        index = Var("k", Below("f"))
        self.assertEqual(At(B, index).sort, ax.Matrix["d", "d"].sort)
        with self.assertRaisesRegex(TypeError, "a vector or a matrix"):
            PutAt(B, index, At(B, index))
        with self.assertRaises(TypeError):
            Binary("mul", B, Var("x", Vector("f")))

    def test_condition_per_matrix(self):
        B = Var("B", BLOCKS.sort)
        for reader in (capture, from_source):
            found = reader(symmetric_of, (B,)).body
            self.assertEqual(found.sort, Mask("f"))
            with self.assertRaisesRegex(TypeError, "use anp.all"):
                reader(symmetric_entries, (B,))

    def test_size_of_identity(self):
        def literal(x):
            return anp.eye(3) @ x

        def total(x):
            return anp.eye(anp.sum(x)) @ x

        x = Var("x", Vector("d"))
        for reader in (capture, from_source):
            for fn in (literal, total):
                with (
                    self.subTest(fn.__name__, reader=reader.__name__),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    reader(fn, (x,))

    def test_index_stays_in_range(self):
        B, k = Var("B", BLOCKS.sort), Var("k", Below("f"))
        for op in ("add", "sub", "mul"):
            with self.subTest(op), self.assertRaisesRegex(TypeError, "index"):
                At(B, Binary(op, k, k))

    def test_step_without_states(self):
        B, k = Var("B", BLOCKS.sort), Var("k", Below("f"))
        undefined = Binary("div", Constant(1), Constant(0))
        step = Let(Var("u", REAL), undefined, Tuple(()))
        row = Unary("sum", At(B, k))
        Loop(k, (), Length(B), (), Tuple(()), row, each=True)
        with self.assertRaisesRegex(TypeError, "empty step"):
            Loop(k, (), Length(B), (), step, row, each=True)

    def test_exact_values(self):
        contract = source_contract(transposed.__axiom__).implementation
        B = (((1, 2), (3, 4)), ((0, 1), (-1, 0)))
        x, y = ((1, 0), (2, 5)), ((1, 1), (3, -1))
        inputs = dict(zip(contract.inputs, (B, x, y), strict=True))
        self.assertEqual(evaluate(contract.body, inputs), (21, 21))
        inputs[contract.inputs[0]] = ()
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            evaluate(contract.body, inputs)
        for wrong in (((1, 2), (3, 4)), (((1, 2), (3,)),) * 2, 1, (((x,),),) * 2):
            inputs[contract.inputs[0]] = wrong
            with self.subTest(wrong), self.assertRaises((TypeError, ValueError)):
                evaluate(contract.body, inputs)


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class Execution(unittest.TestCase):
    def test_rows(self):
        import numpy as np

        rng = np.random.default_rng(0)
        kernel = ax.jit(composed)
        for f, d in ((3, 2), (1, 4), (0, 3)):
            B, C = rng.standard_normal((2, f, d, d))
            x = rng.standard_normal((f, d))
            expected = np.einsum("fij,fjk,fk->fi", C, B, x)
            valid, found = kernel.checked(B, C, x)
            self.assertTrue(bool(valid))
            np.testing.assert_allclose(found, expected, atol=1e-5)
            if f:
                np.testing.assert_allclose(composed(B, C, x), expected)
        with self.assertRaisesRegex(ValueError, "does not match"):
            kernel(B, C, np.ones((2, 3)))
        with self.assertRaisesRegex(ValueError, "does not match"):
            kernel(np.ones((3, 3)), np.ones((3, 3, 3)), np.ones((3, 3)))
        with self.assertRaisesRegex(TypeError, "only a matrix"):
            kernel(lambda x: x, C, x)

    def test_conditions(self):
        """The same truth values in NumPy, JAX and exact arithmetic."""
        import numpy as np

        @claim(ensures=lambda B, C, out: (out >= 0, out <= 1))
        def each(B: BLOCKS, C: BLOCKS):
            """1 where a matrix is symmetric and has the inverse."""
            both = ax.vmap(
                lambda M, N: anp.all(M == M.T) & anp.all(M @ N == anp.eye(M.shape[0]))
            )(B, C)
            return anp.where(both, 1, 0)

        @claim(ensures=lambda x, out: out >= 0)
        def entries(x: ROWS):
            return anp.where(ax.vmap(lambda r: r > 0)(x), 1, 0)

        swap = ((0, 1), (1, 0))
        B = (swap, ((1, 1), (0, 1)), ((2, 0), (0, 2)))
        C = (swap, ((1, -1), (0, 1)), ((1, 0), (0, 1)))
        x = ((1, -1), (0, 2))
        for fn, args in ((each, (B, C)), (entries, (x,))):
            source = source_contract(fn.__axiom__).implementation
            exact = evaluate(source.body, dict(zip(source.inputs, args, strict=True)))
            arrays = [np.array(a, "float32") for a in args]
            for found in (exact, ax.jit(fn)(*arrays)):
                np.testing.assert_array_equal(found, fn(*arrays))
        self.assertEqual(exact, ((1, 0), (0, 1)))
        empty = np.zeros((0, 2, 2), "float32")
        self.assertEqual(ax.jit(each)(empty, empty).shape, (0,))
        self.assertEqual(ax.jit(entries)(empty[:, 0]).shape, (0, 2))

    def test_condition_as_result(self):
        import numpy as np

        @claim(ensures=lambda x, out: anp.all(anp.where(out, 1, 0) >= 0))
        def positive_entries(x: ROWS):
            return ax.vmap(lambda r: r > 0)(x)

        found = ax.jit(positive_entries)(np.array([[1.0, -1.0], [0.0, 2.0]]))
        self.assertEqual(found.dtype, bool)
        self.assertEqual(found.tolist(), [[True, False], [False, True]])

    def test_identity_operator(self):
        """The identity on a space, whose size is not that of an array."""
        import numpy as np

        X = ax.Space("X")
        A = ax.LinearOperator("A", X, X)
        kernel = ax.capture(lambda A: A + ax.identity(X), A).to_jax()
        found = kernel(np.ones((3, 3)))
        np.testing.assert_allclose(found, np.ones((3, 3)) + np.eye(3))

    def test_identity(self):
        import numpy as np

        M, x = np.arange(9.0).reshape(3, 3), np.arange(3.0)
        np.testing.assert_allclose(identity(M, x), M @ x + x)
        np.testing.assert_allclose(ax.jit(identity)(M, x), M @ x + x)
        self.assertEqual(anp.eye(2).tolist(), [[1, 0], [0, 1]])

    def test_real_kernel(self):
        """The fixed-size builder takes real arrays, so also only real stacks."""
        from axiom.backends.jax_program import build
        from axiom.numerical import ScalarPolicy, lower

        for entry in (REAL, COMPLEX):
            B = Var("B", Stack("f", "d", "d", entry))
            body = capture(lambda B: ax.vmap(lambda M: anp.sum(M))(B), (B,))
            plan = lower(body, ScalarPolicy("float32"), lengths={"f": 1, "d": 1})
            if entry is REAL:
                build(plan, jit=False)
            else:
                with self.assertRaisesRegex(TypeError, "real inputs"):
                    build(plan, jit=False)

    def test_loop_and_whole_stack(self):
        import numpy as np

        rng = np.random.default_rng(0)
        B, x = rng.standard_normal((3, 2, 2)), rng.standard_normal((3, 2))
        total = np.einsum("fij,fj->", B, x)
        np.testing.assert_allclose(ax.jit(loop_total)(B, x), total, atol=1e-5)
        np.testing.assert_allclose(ax.jit(whole_stack)(B, 1.0), B, atol=1e-6)

    def test_fit(self):
        import numpy as np

        rng = np.random.default_rng(0)
        P = np.eye(4, dtype="float32")[rng.integers(0, 4, 33)]
        U = rng.standard_normal((2, 17, 3, 3))
        U = (3 * np.eye(3) + 0.3 * (U[0] + 1j * U[1])).astype("complex64")
        truth = rng.standard_normal((3, 4)).astype("float32")
        x, steps = ax.jit(fit)(P, U, truth @ P.T, 1e-7, 200.0)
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
