"""Vectors and matrices whose sizes are names, such as Matrix["m", "n"]."""

import os
import unittest

import axiom as ax
import axiom.numpy as anp
from axiom.backends.exact import evaluate
from axiom.backends.lean import render
from axiom.core import (
    BOOL,
    REAL,
    Binary,
    Constant,
    Length,
    Mask,
    Matrix,
    Transpose,
    Unary,
    Var,
    Vector,
    condition,
    named,
    size_names,
)
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from axiom.numerical import ScalarPolicy, lower

from .claims import Claims, F, function, load

INPUTS = (
    Var("A", Matrix("m", "n")),
    Var("B", Matrix("n", "p")),
    Var("C", Matrix("m", "n")),
    Var("x", Vector("n")),
    Var("y", Vector("m")),
    Var("c", REAL),
)


def matrix(*rows):
    return tuple(tuple(map(F, row)) for row in rows)


POINTS = (
    (
        matrix((1, 2, 3), (4, 5, 7)),
        matrix((1, 2), (1, 3), (2, 1)),
        matrix((2, 1, 1), (3, 1, 5)),
        (F(1), F(2), F(4)),
        (F(3), F(5)),
        F(2),
    ),
    (
        matrix((1, -2), (0, 5), (2, 2)),
        matrix((1,), (-3,)),
        matrix((0, 1), (3, -1), (1, 1)),
        (F(-1), F(2)),
        (F(3), F(0), F(-5)),
        F(0),
    ),
)

ENTRIES = """
lax.fori_loop(0, A.shape[0], lambda i, s:
    s + lax.fori_loop(0, A.shape[1], lambda j, t: t + A[i, j], 0), 0)
""".replace("\n", " ").strip()
CLAIMS = (
    # Products.
    ("transposed", "B.T @ A.T", "(A @ B).T", None, True),
    ("gram", "(A.T @ C).T", "C.T @ A", None, True),
    ("gram_wrong", "A.T @ C", "C.T @ A", None, False),
    ("associative", "A @ (B @ (B.T @ x))", "(A @ B) @ (B.T @ x)", None, True),
    ("commuted", "(A.T @ A) @ (A.T @ C)", "(A.T @ C) @ (A.T @ A)", None, False),
    ("distributes", "A @ B + C @ B", "(A + C) @ B", None, True),
    ("distributes_wrong", "A @ B - C @ B", "(A + C) @ B", None, False),
    ("scaled", "c * (A @ x) - C @ x", "(A * c - C) @ x", None, True),
    ("row_vector", "y @ A", "A.T @ y", None, True),
    ("across_dot", "y @ (A @ x)", "(A.T @ y) @ x", None, True),
    ("across_dot_swapped", "y @ (A @ x)", "x @ (y @ A)", None, True),
    (
        "least_squares",
        "anp.sum((A @ x - y) ** 2)",
        "x @ (A.T @ (A @ x)) - 2 * (y @ (A @ x)) + y @ y",
        None,
        True,
    ),
    (
        "least_squares_wrong",
        "anp.sum((A @ x - y) ** 2)",
        "x @ (A.T @ (A @ x)) - y @ (A @ x) + y @ y",
        None,
        False,
    ),
    ("transposed_sum", "(c * A - C).T @ y", "c * (y @ A) - C.T @ y", None, True),
    # Entries.
    ("sum_transposed", "anp.sum(A)", "anp.sum(A.T)", None, True),
    ("frobenius", "anp.sum(A * C)", "anp.sum(C.T * A.T)", None, True),
    ("entries", "anp.sum(A + C)", "anp.sum(A) + anp.sum(C)", None, True),
    ("mean", "anp.mean(A)", "anp.sum(A) / anp.size(A)", "anp.size(A) > 0", True),
    ("mean_empty", "anp.mean(A)", "anp.sum(A) / anp.size(A)", None, False),
    ("log", "A", "anp.exp(anp.log(A))", "anp.all(A > 0)", True),
    ("log_negative", "A", "anp.exp(anp.log(A))", None, False),
    ("quotient", "A", "A / C * C", "anp.all(C != 0)", True),
    ("quotient_other", "A", "A / C * C", "anp.all(A != 0)", False),
    ("where", "anp.abs(A)", "anp.where(A < 0, -A, A)", None, True),
    # Sizes.
    ("shape", "A.shape[0] * A.shape[1]", "anp.size(y) * x.shape[0]", None, True),
    ("shape_swapped", "A.shape[0]", "A.shape[1]", None, False),
    ("two_lengths", "anp.sum(x) + anp.sum(y)", "anp.sum(y) + anp.sum(x)", None, True),
    # Loops.
    ("entry_loop", "anp.sum(A)", ENTRIES, None, True),
    (
        "row_loop",
        "y @ (A @ x)",
        "lax.fori_loop(0, y.shape[0], lambda i, s: s + y[i] * (A[i] @ x), 0)",
        None,
        True,
    ),
    (
        "matvec_scan",
        "A @ x",
        "lax.scan(lambda s, row: (s, row @ x), 0, A)[1]",
        None,
        True,
    ),
    (
        "matvec_scan_wrong",
        "A @ x",
        "lax.scan(lambda s, row: (s + row @ x, s + row @ x), 0, A)[1]",
        None,
        False,
    ),
    (
        "running_mean",
        "anp.mean(y)",
        "lax.fori_loop(0, y.shape[0], lambda i, s: s + (y[i] - s) / (i + 1), 0)",
        "y.shape[0] > 0",
        True,
    ),
    (
        "running_mean_guard",
        "anp.mean(y)",
        "lax.fori_loop(0, y.shape[0], lambda i, s: s + (y[i] - s) / (i + 1), 0)",
        "x.shape[0] > 0",
        False,
    ),
)


class Core(unittest.TestCase):
    A, B, _, x, y, c = INPUTS

    def test_sorts(self):
        product = Binary("matmul", self.A, self.B)
        self.assertEqual(product.sort, Matrix("m", "p"))
        self.assertEqual(Transpose(self.A).sort, Matrix("n", "m"))
        self.assertEqual(Binary("matmul", self.A, self.x).sort, Vector("m"))
        self.assertEqual(condition("lt", self.A, self.c).sort, Mask("m", "n"))
        self.assertIs(Unary("all", condition("lt", self.A, self.c)).sort, BOOL)
        self.assertEqual(Length(self.A, 1).size, "n")
        self.assertEqual(size_names((self.A.sort, self.B.sort)), ("m", "n", "p"))
        self.assertTrue(named(self.x.sort) and not named(Vector(2)))
        for wrong in (
            lambda: Binary("add", self.x, self.y),
            lambda: Binary("add", self.A, self.B),
            lambda: Binary("add", self.A, self.x),
            lambda: condition("lt", self.x, self.y),
            lambda: Length(self.x, 1),
            lambda: Matrix("m", 2),
            lambda: Vector("a b"),
            lambda: Vector(""),
        ):
            with self.assertRaises(TypeError):
                wrong()
        for left, right in ((self.A, self.A), (self.x, self.A), (self.A, self.y)):
            with self.assertRaises(ValueError):
                Binary("matmul", left, right)

    def test_exact_sizes(self):
        point = dict(zip(INPUTS, POINTS[0], strict=True))
        with self.assertRaises(ValueError):
            evaluate(self.c, {**point, self.x: (F(1),)})
        with self.assertRaises(ValueError):
            evaluate(self.c, {**point, self.A: ((F(1), F(2)), (F(3),))})
        with self.assertRaises(TypeError):
            evaluate(self.c, {**point, self.A: (F(1), F(2))})
        # Without rows, only another input can tell the number of columns.
        columns = Length(self.A, 1)
        self.assertEqual(evaluate(columns, {self.A: (), self.x: (F(1),) * 3}), 3)
        with self.assertRaises(ValueError):
            evaluate(columns, {self.A: ()})

    def test_lowering(self):
        program = capture(lambda A, x: A @ x, (self.A, self.x))
        plan = lower(program, ScalarPolicy(), n=3, lengths={"m": 2})
        self.assertEqual(plan.shapes, ((2, 3), (3,)))
        plan.validate()
        for lengths in ({}, {"m": -1}, {"m": 2, "p": 1}):
            with self.assertRaises(ValueError):
                lower(program, ScalarPolicy(), n=3, lengths=lengths)
        self.assertIs(Constant(1).sort, REAL)


class Rejections(unittest.TestCase):
    def test_unsupported(self):
        for text in (
            "x @ y",
            "A @ y",
            "A @ A",
            "A + A.T",
            "A * x",
            "A.shape[2]",
            "A[1:]",
            "lax.fori_loop(0, A.shape[1], lambda j, t: t + y[j], 0)",
            "lax.fori_loop(0, A.shape[1], lambda j, t: t + A[j] @ x, 0)",
            "lax.fori_loop(0, A.shape[0], lambda i, t: t + A[i, i], 0)",
            "lax.fori_loop(0, A.shape[0], lambda i, t: t + y[i, i], 0)",
            "lax.fori_loop(0, A.shape[0], lambda i, t: t + A[i], 0)",
            "lax.fori_loop(0, anp.size(A), lambda i, t: t, 0)",
            "lax.scan(lambda s, a: (s + a[0] * a[1], None), 0, (x, y))[0]",
        ):
            f = function("bad", text, INPUTS)
            for read in (capture, from_source):
                with (
                    self.subTest(text=text, read=read.__name__),
                    self.assertRaises((TypeError, ValueError, IndexError)),
                ):
                    read(f, INPUTS)

    def test_annotations(self):
        for shape in (
            lambda: ax.Matrix["m", 2],
            lambda: ax.Vector["a b"],
            lambda: ax.SymmetricMatrix["n"],
        ):
            with self.assertRaises(ValueError):
                shape()

    def test_sizes(self):
        import importlib.util

        if importlib.util.find_spec("jax") is None:
            self.skipTest("requires JAX")
        kernel = ax.jit(
            load(
                "product",
                """
@ax.spec
def reference(A: ax.Matrix["m", "n"], x: ax.Vector["n"]):
    return A @ x

@ax.implements(reference)
def implementation(A, x):
    return A @ x
""",
            )["implementation"]
        )
        self.assertEqual(kernel([[1.0, 2.0]], [3.0, 4.0]).tolist(), [11.0])
        with self.assertRaises(ValueError):
            kernel([[1.0, 2.0]], [3.0])
        with self.assertRaises(ValueError):
            kernel([1.0, 2.0], [3.0, 4.0])


class Sizes(Claims, unittest.TestCase):
    CLAIMS = CLAIMS
    INPUTS = INPUTS
    POINTS = POINTS

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_meaning(self):
        """The Lean terms compute the values of the exact evaluator."""
        A, x, y = INPUTS[0], INPUTS[3], INPUTS[4]
        inputs = (A, x, y)
        point = {A: POINTS[0][0], x: POINTS[0][3], y: POINTS[0][4]}
        body = capture(
            lambda A, x, y: y @ (A @ x) + anp.sum(A.T) + A.shape[0] * 10, inputs
        ).body
        value = evaluate(body, point)
        self.assertEqual(value, 3 * 17 + 5 * 42 + 22 + 20)
        for shown, sign in ((value, "="), (value + 1, "≠")):
            source = f"""{render(body, inputs)}
theorem meaning :
    result 2 3 ![![1, 2, 3], ![4, 5, 7]] ![1, 2, 4] ![3, 5] {sign} ({shown} : ℝ) := by
  norm_num [result, AxiomMatrix.mulVec, AxiomMatrix.T, Fin.sum_univ_succ, Matrix.cons_val]
#print axioms meaning
"""
            report = run_lean(source, "meaning")
            self.assertEqual(report.status, "PROVED", report.diagnostics[-1500:])


if __name__ == "__main__":
    unittest.main()
