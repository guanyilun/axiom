"""Kernels that take a function in place of a matrix."""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import unittest
from importlib.util import find_spec

import axiom as ax
from examples.matrix_free import conjugate_gradients, neighbors

if find_spec("jax"):
    import jax
    import jax.numpy as jnp
    import numpy as np


@ax.spec
def gradient(P: ax.Matrix["m", "n"], d: ax.Vector["m"], x: ax.Vector["n"]):
    return P.T @ (P @ x - d)


@ax.implements(gradient)
def from_both_sides(P, d, x):
    return (P @ x - d) @ P


@ax.implements(gradient)
def from_the_transpose(P, d, x):
    return P.T @ (P @ x - d)


@ax.spec
def doubled(A: ax.Matrix["n", "n"], x: ax.Vector["n"]):
    return (A + A) @ x


@ax.implements(doubled)
def adds_matrices(A, x):
    return (A + A) @ x


X, Y = ax.Space("X"), ax.Space("Y")
A = ax.LinearOperator("A", X, Y)
W = ax.LinearOperator("W", Y, Y)
v = ax.vector("v", X)
M = ax.LinearOperator("M", X, X)


@ax.verified(ensures=lambda A, W, v, r: ax.equal(r, A.T @ (W @ (A @ v))))
def normal(A, W, v):
    return A.T @ (W @ (A @ v))


@ax.verified(ensures=lambda A, W, M, r: ax.equal(r, A.T @ (W @ (A @ M))))
def normal_matrix(A, W, M):
    return A.T @ (W @ (A @ M))


@ax.spec
def product(A: ax.Matrix["n", "n"], B: ax.Matrix["n", "n"], x: ax.Vector["n"]):
    return (A @ B).T @ x


@ax.implements(product)
def transposed_product(A, B, x):
    return (A @ B).T @ x


@ax.spec
def from_the_left(A: ax.Matrix["n", "n"], x: ax.Vector["n"]):
    return x @ A.T


@ax.implements(from_the_left)
def times_the_transpose(A, x):
    return x @ A.T


@ax.spec
def both(A: ax.Matrix["n", "n"], B: ax.Matrix["n", "n"]):
    return A @ B


@ax.implements(both)
def multiplied(A, B):
    return A @ B


Z = ax.LinearOperator("Z", ax.columns(ax.LinearOperator("Q", X, X), A.T).domain, X)


@ax.verified(ensures=lambda M, v, r: ax.equal(r, M @ M))
def multiply_beside(M, v):
    return M @ M


@ax.verified(ensures=lambda A, v, Z, r: ax.equal(r, A @ v))
def beside_a_sum(A, v, Z):
    return A @ v


@ax.verified(
    requires=lambda M, v: ax.invertible(M),
    ensures=lambda M, v, r: ax.equal(M @ r, v),
)
def solution(M, v):
    return ax.solve(M, v)


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class Functions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.p = rng.standard_normal((3, 5)).astype(np.float32)
        self.d = rng.standard_normal(3).astype(np.float32)
        self.x = rng.standard_normal(5).astype(np.float32)

    def same(self, a, b):
        if isinstance(a, tuple):
            for x, y in zip(a, b, strict=True):
                self.same(x, y)
            return
        self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
        np.testing.assert_allclose(a, b, atol=2e-5)

    def times_p(self, v):
        return self.p @ v

    def test_loop(self):
        n = 6
        matrix = np.stack([neighbors(e) for e in np.eye(n, dtype=np.float32)])
        b, steps = np.arange(n, dtype=np.float32), np.zeros(4, np.float32)
        kernel = ax.jit(conjugate_gradients)
        self.same(kernel(neighbors, b, steps), kernel(matrix, b, steps))
        valid, value = kernel.checked(neighbors, b, steps)
        self.assertTrue(valid)
        self.same(value, kernel(neighbors, b, steps))

    def test_transpose_and_shape(self):
        for program in (from_the_transpose, from_both_sides):
            kernel = ax.jit(program)
            expected = kernel(self.p, self.d, self.x)
            self.same(kernel(self.times_p, self.d, self.x), expected)
            self.same(expected, jnp.asarray(self.p.T @ (self.p @ self.x - self.d)))
            with self.assertRaisesRegex(ValueError, "returns 5 entries, not 3"):
                kernel(lambda v: v, self.d, self.x)

    def test_operators(self):
        w = np.float32([1, 2, 3])
        column = self.x[:, None]
        kernel = ax.jit(normal, A, W, v)
        expected = kernel(self.p, np.diag(w), column)
        # The size of Y is only known from the first function.
        self.same(kernel(self.times_p, lambda y: w * y, column), expected)
        self.same(kernel(self.times_p, np.diag(w), column), expected)
        kernel = ax.jit(normal_matrix, A, W, M)
        square = np.outer(self.x, self.x)
        expected = kernel(self.p, np.diag(w), square)
        self.same(kernel(self.times_p, lambda y: w * y, square), expected)

    def test_arrays_in_the_function(self):
        traces = []

        def scale(p, v):
            traces.append(1)
            return p @ v

        kernel = ax.jit(from_both_sides)
        counts = []
        for p in (self.p, 2 * self.p):
            found = kernel(jax.tree_util.Partial(scale, p), self.d, self.x)
            self.same(found, kernel(p, self.d, self.x))
            counts.append(len(traces))
        self.assertEqual(*counts)  # JAX compiled it once.

    def test_products_of_functions(self):
        a, b = self.p[:, :3], self.p[:, 2:]
        kernel = ax.jit(transposed_product)
        found = kernel(lambda v: a @ v, lambda v: b @ v, self.d)
        self.same(found, kernel(a, b, self.d))
        kernel = ax.jit(multiplied)
        self.same(kernel(lambda v: a @ v, b), kernel(a, b))
        self.same(kernel(a, lambda v: b @ v), kernel(a, b))
        with self.assertRaisesRegex(TypeError, "returns a matrix"):
            ax.jit(multiply_beside, M, v)(lambda v: v, self.x[:, None])

    def test_other_precision_and_gradient(self):
        def half(v):
            return (self.p @ v).astype(jnp.float16)

        kernel = ax.jit(from_the_transpose)
        x = np.zeros(5, np.float32)
        expected = kernel(self.p, self.d, x)
        found = kernel(half, self.d, x)
        self.assertEqual(found.dtype, jnp.float32)
        np.testing.assert_allclose(found, expected, atol=1e-2)

        def loss(p):
            return lambda x: jnp.sum(kernel(p, self.d, x) ** 2)

        gradient = jax.grad(loss(self.p))(self.x)
        np.testing.assert_allclose(
            jax.grad(loss(self.times_p))(self.x), gradient, rtol=1e-4
        )
        rows = jnp.stack([self.x, 2 * self.x])
        found = jax.vmap(lambda x: kernel(self.times_p, self.d, x))(rows)
        self.same(found, jax.vmap(lambda x: kernel(self.p, self.d, x))(rows))

    def test_sums_of_spaces(self):
        # Only the function shows the size of Y.
        z = np.zeros((5, 8), np.float32)
        kernel = ax.jit(beside_a_sum, A, v, Z)
        column = self.x[:, None]
        self.same(kernel(self.times_p, column, z), kernel(self.p, column, z))
        with self.assertRaisesRegex(ValueError, "direct sum"):
            kernel(self.times_p, column, z[:, 1:])

    def test_code_outside_jax(self):
        def outside(v):
            def run(v):
                return 4 * v - np.roll(v, 1) - np.roll(v, -1)

            return jax.pure_callback(run, v, v)

        b, steps = np.arange(6, dtype=np.float32), np.zeros(4, np.float32)
        kernel = ax.jit(conjugate_gradients)
        self.same(kernel(outside, b, steps), kernel(neighbors, b, steps))
        # The transpose of the transpose is the function itself.
        self.same(ax.jit(times_the_transpose)(outside, b), neighbors(b))

    def test_what_a_function_cannot_do(self):
        def outside(v):
            shape = jax.ShapeDtypeStruct((3,), v.dtype)
            return jax.pure_callback(lambda v: self.p @ np.asarray(v), shape, v)

        kernel = ax.jit(from_both_sides)
        for wrong in (lambda v: (self.p @ v) ** 2, outside):
            with self.assertRaisesRegex(TypeError, "transpose"):
                kernel(wrong, self.d, self.x)
        with self.assertRaisesRegex(TypeError, "one real vector"):
            kernel(lambda v: (v, v), self.d, self.x)
        with self.assertRaisesRegex(TypeError, "only a matrix"):
            kernel(self.p, lambda v: v, self.x)
        with self.assertRaisesRegex(TypeError, "only in products"):
            ax.jit(adds_matrices)(lambda v: v, self.x)
        with self.assertRaisesRegex(TypeError, "only in products"):
            ax.jit(solution, M, v)(lambda v: v, self.x[:, None])
        with self.assertRaisesRegex(ValueError, "no array shows"):
            ax.jit(normal, A, W, v)(self.times_p, lambda y: y, lambda y: y)


if __name__ == "__main__":
    unittest.main()
