"""Claims about operators that follow from the form of their expressions."""

# ruff: noqa: F821  "n" names a size.

import os
import re
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import sympy as sp

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.core import ONE
from axiom.lean import matrix_library
from axiom.operator_algebra import Premise, combination, tactics

X, Y = ax.Space("X"), ax.Space("Y")
A, B, H, K = (ax.LinearOperator(n, X, X) for n in ("A", "B", "H", "K"))
C, Ci, W = (ax.LinearOperator(n, Y, Y) for n in ("C", "Ci", "W"))
U = ax.LinearOperator("U", Y, X)
P = ax.LinearOperator("P", X, Y)
x, y, z = (ax.vector(n, X) for n in ("x", "y", "z"))
c = ax.vector("c", ONE)
equal, solve, inv, invertible = ax.equal, ax.solve, ax.inv, ax.invertible
definite, semidefinite = ax.positive_definite, ax.positive_semidefinite
one = ax.identity(X)

# Name, result, premises, conclusions about the result r.
TRUE = {
    "expand": (
        (A - H) @ (x + y),
        (),
        lambda r: equal(r, A @ x + A @ y - H @ x - H @ y),
    ),
    "symmetric": (
        A - U @ C @ U.T,
        (equal(A.T, A), equal(C.T, C)),
        lambda r: equal(r.T, r),
    ),
    "woodbury": (
        inv(A) - inv(A) @ U @ inv(Ci + U.T @ inv(A) @ U) @ U.T @ inv(A),
        (
            invertible(A),
            equal(C @ Ci, ax.identity(Y)),
            invertible(Ci + U.T @ inv(A) @ U),
        ),
        lambda r: equal((A + U @ C @ U.T) @ r, one),
    ),
    "push_through": (
        inv(one + A @ B) @ A,
        (invertible(one + A @ B), invertible(one + B @ A)),
        lambda r: equal(r, A @ inv(one + B @ A)),
    ),
    "resolvent": (
        inv(A) - inv(B),
        (invertible(A), invertible(B)),
        lambda r: equal(r, inv(A) @ (B - A) @ inv(B)),
    ),
    "completed_square": (
        (x - solve(A, y)).T @ A @ (x - solve(A, y)),
        (equal(A.T, A), invertible(A)),
        lambda r: equal(r, x.T @ A @ x - 2 * (x.T @ y) + y.T @ solve(A, y)),
    ),
    "precision": (
        P.T @ W @ P + K,
        (semidefinite(W), definite(K)),
        lambda r: (definite(r), invertible(r), equal(r.T, r)),
    ),
    "gram": (P @ P.T, (), semidefinite),
    "injective": (P.T @ (W @ P), (definite(W), ax.injective(P)), definite),
    "orthonormal": (P.T @ W @ P, (definite(W), equal(one, P.T @ P)), definite),
    "left_inverse": (P.T @ P, (equal(A @ (U @ P), one),), definite),
    "damped": (
        A + ax.scalar(c) * ax.identity(X),
        (semidefinite(A), ax.scalar(c) > 0),
        definite,
    ),
    "scaled": (
        (2 * A) @ x - A @ (x * Fraction(1, 2)),
        (),
        lambda r: equal(r, Fraction(3, 2) * (A @ x)),
    ),
    "nonnegative": (
        ax.scalar(x.T @ solve(H + K, x)),
        (semidefinite(H), definite(K)),
        lambda r: r >= 0,
    ),
    "nonnegative_solution": (
        ax.scalar(solve(H + K, x).T @ H @ solve(H + K, x)),
        (semidefinite(H), definite(K)),
        lambda r: r >= 0,
    ),
    "gap": (
        ax.scalar(x.T @ y),
        (equal(ax.scalar(x.T @ y), ax.scalar(x.T @ z + y.T @ K @ y)), definite(K)),
        lambda r: ax.scalar(x.T @ z) <= r,
    ),
    "equal_entries": (
        x @ (y.T @ z),
        (equal(ax.scalar(y.T @ z), ax.scalar(y.T @ x)),),
        lambda r: equal(r, x @ (y.T @ x)),
    ),
    "gap_in_goal": (
        ax.scalar(x.T @ y + x.T @ H @ x),
        (semidefinite(H),),
        lambda r: r >= ax.scalar(y.T @ x),
    ),
    "transitive": (
        ax.scalar(x.T @ y),
        (ax.scalar(x.T @ y) <= ax.scalar(x.T @ z), ax.scalar(z.T @ x) < 1),
        lambda r: r <= 1,
    ),
    "transposed_number": (
        ax.scalar(x.T @ A @ y),
        (),
        lambda r: equal(r, ax.scalar(y.T @ A.T @ x)),
    ),
    "cancelled": (x, (invertible(A), equal(A @ x, A @ y)), lambda r: equal(r, y)),
    "normal_matrix": (
        H + K,
        (semidefinite(W), definite(K), equal(P.T @ W @ P, H)),
        definite,
    ),
    "inverse_premise": (
        H @ x,
        (invertible(A), equal(H, inv(A))),
        lambda r: equal(A @ r, x),
    ),
}
FALSE = {
    "woodbury_sign": (
        inv(A) + inv(A) @ U @ inv(Ci + U.T @ inv(A) @ U) @ U.T @ inv(A),
        *TRUE["woodbury"][1:],
    ),
    "asymmetric": (TRUE["symmetric"][0], (equal(A.T, A),), TRUE["symmetric"][2]),
    "resolvent_order": (
        inv(A) - inv(B),
        (invertible(A), invertible(B)),
        lambda r: equal(r, inv(A) @ (A - B) @ inv(B)),
    ),
    "not_cancelled": (x, (equal(A @ x, A @ y),), lambda r: equal(r, y)),
    "circular": (H, (equal(H, A), equal(A, H)), semidefinite),
    "order": (A @ H, (), lambda r: equal(r, H @ A)),
    "precision_singular": (
        P.T @ W @ P + K,
        (semidefinite(W), semidefinite(K)),
        invertible,
    ),
    "not_injective": (P.T @ W @ P, (definite(W),), definite),
    "right_inverse": (
        P.T @ W @ P,
        (definite(W), equal(P @ P.T, ax.identity(Y))),
        definite,
    ),
    "difference": (H - K, (definite(H), definite(K)), semidefinite),
    "damped_zero": (
        A + ax.scalar(c) * ax.identity(X),
        (semidefinite(A), ax.scalar(c) >= 0),
        definite,
    ),
    "negative_scale": (-1 * A, (definite(A),), semidefinite),
    "gap_sign": (
        ax.scalar(x.T @ y),
        (equal(ax.scalar(x.T @ y), ax.scalar(x.T @ z + y.T @ K @ y)), definite(K)),
        lambda r: r <= ax.scalar(x.T @ z),
    ),
    "unordered": (
        ax.scalar(x.T @ y),
        (ax.scalar(x.T @ y) <= ax.scalar(x.T @ z), ax.scalar(y.T @ z) <= 1),
        lambda r: r <= 1,
    ),
    "negative": (
        ax.scalar(x.T @ (H - K) @ x),
        (semidefinite(H), definite(K)),
        lambda r: r >= 0,
    ),
}
INPUTS = (A, B, H, K, C, Ci, W, U, P, x, y, z, c)


def query(claim):
    result, requires, ensures = claim
    used = {
        node
        for part in (result, *requires, *_tuple(ensures(result)))
        for node in ax.walk(part)
    }
    inputs = [i for i in INPUTS if i in used]
    return ax.contract(
        lambda *_: result,
        *inputs,
        requires=(lambda *_: requires) if requires else None,
        ensures=lambda *args: ensures(args[-1]),
    )


def _tuple(value):
    return value if isinstance(value, tuple) else (value,)


@ax.spec
def nothing_left(A: ax.Matrix["n", "n"], b: ax.Vector["n"], c: ax.Vector["k"]):
    return anp.zeros_like(b)


@ax.implements(nothing_left)
def conjugate_gradients(A, b, c):
    def body(i, state):
        x, r, p = state
        q = A @ p
        curvature, old = p @ q, r @ r
        step = anp.where(curvature > 0, old / anp.where(curvature > 0, curvature, 1), 0)
        after = r - step * q
        ratio = anp.where(old > 0, (after @ after) / anp.where(old > 0, old, 1), 0)
        return x + step * p, after, after + ratio * p

    x, r, _ = lax.fori_loop(0, c.shape[0], body, (anp.zeros_like(b), b, b))
    return r - (b - A @ x)


@ax.implements(nothing_left)
def descent_with_wrong_sign(A, b, c):
    def body(i, state):
        x, r = state
        return x + c[i] * r, r + c[i] * (A @ r)

    x, r = lax.fori_loop(0, c.shape[0], body, (anp.zeros_like(b), b))
    return r - (b - A @ x)


def tracks_residual(i, state, A, b, c):
    return state[1] == b - A @ state[0]


class Search(unittest.TestCase):
    def test_combination(self):
        inverse = inv(A)
        premises = [Premise(A @ inverse, one, ""), Premise(inverse @ A, one, "")]
        self.assertEqual(len(combination(A @ inverse @ x, x, premises)), 1)
        self.assertEqual(combination(A @ (x + y), A @ y + A @ x, []), [])
        self.assertIsNone(combination(A @ H, H @ A, premises))

    def test_search_ends(self):
        # A @ H @ A = H @ A @ H has no finite completion of short products.
        premises = [Premise(A @ H @ A, H @ A @ H, "")]
        self.assertIsNone(combination(A @ H, B, premises))

    def test_long_proofs(self):
        # Each sum doubles the proof. The comparison needs none of them.
        sums = [ax.LinearOperator(f"S{i}", X, X) for i in range(41)]
        facts = [semidefinite(sums[0])]
        facts += [equal(b, a + a) for a, b in pairwise(sums)]
        facts += [ax.scalar(x.T @ y) <= ax.scalar(x.T @ z)]
        names = {p: f"h{i}" for i, p in enumerate(facts)}
        self.assertEqual(tactics(names, [semidefinite(sums[-1])], str), [])
        goal = ax.scalar(y.T @ x) <= ax.scalar(x.T @ z)
        self.assertEqual(len(tactics(names, [goal], str)), 1)

    def test_large_expressions(self):
        sums, products = A, A + H
        for _ in range(40):
            sums, products = sums + ax.identity(X), products @ (A + H)
        for result, conclusion in (
            (sums, definite),
            (products, lambda r: equal(r, r)),
            (ax.scalar(x.T @ products @ x), lambda r: equal(r, r)),
        ):
            self.assertIn("theorem", query((result, (), conclusion)).lean())
        large = 10**2200
        claim = (
            large * (large * A),
            (equal(A, ax.zero(X, X)),),
            lambda r: equal(r, ax.zero(X, X)),
        )
        self.assertIn("theorem", query(claim).lean())


class Setup(unittest.TestCase):
    def test_modules_are_downloaded(self):
        root = Path(__file__).parents[1]
        used = re.findall(r"^import (Mathlib\S+)", matrix_library(), re.MULTILINE)
        for page in ("LIBRARY.md", ".github/workflows/checks.yml"):
            text = (root / page).read_text("utf-8")
            command = text[text.index("lake exe cache get") :].split("ops.all")[0]
            self.assertEqual(set(used) - set(command.split()), set(), page)


class Scalars(unittest.TestCase):
    def test_numbers_are_exact(self):
        for wrong in (0.1, "0.1", "1 - 1", "2/4", None):
            with self.assertRaises((TypeError, ValueError)):
                ax.core.Operator("number", (), ONE, ONE, wrong)

    def test_scaling(self):
        self.assertEqual(2 * A, A * 2)
        env = {"A": sp.Matrix([[2]]), "c": sp.Matrix([[3]])}
        value = ax.evaluate(ax.scalar(c) * (A * Fraction(1, 2)), env, {"X": 1})
        self.assertEqual(value, sp.Matrix([[3]]))
        for wrong in (0.5, "2", x):
            with self.assertRaises(TypeError):
                A * wrong
        with self.assertRaises(TypeError):
            _ = ax.scalar(c) >= 0.5

    def test_semidefinite(self):
        claim = ax.contract(lambda a: a, A, ensures=lambda a, r: semidefinite(r))
        for matrix, status in (
            ([[1, 1], [1, 1]], "CHECKED"),
            ([[1, 0], [0, -1]], "REFUTED"),
            ([[1, 1], [0, 1]], "REFUTED"),
        ):
            self.assertEqual(claim.check({"A": sp.Matrix(matrix)}, {"X": 2}), status)

    def test_inverse_in_preconditions(self):
        def ask(*requires):
            return ax.contract(
                lambda a, h: h,
                A,
                H,
                requires=lambda a, h: requires,
                ensures=lambda a, h, r: equal(a @ r, ax.identity(X)),
            )

        claim = ask(invertible(A), equal(H, inv(A)))
        one = sp.Matrix([[1]])
        self.assertEqual(claim.check({"A": one, "H": one}, {"X": 1}), "CHECKED")
        self.assertEqual(
            claim.check({"A": 0 * one, "H": one}, {"X": 1}), "OUTSIDE_PRECONDITION"
        )
        for wrong in (
            (equal(H, inv(A)),),
            (equal(H, inv(A)), invertible(A)),
            (invertible(H), equal(H, inv(A))),
        ):
            with self.assertRaisesRegex(ValueError, "total"):
                ask(*wrong)

        def unused(a):
            inv(a)
            return equal(a, a)

        with self.assertRaisesRegex(ValueError, "total"):
            ax.contract(lambda a: a, A, requires=unused, ensures=equal)

    def test_jax(self):
        import numpy as np

        program = ax.capture(lambda a, x, c: ax.scalar(c) * (3 * a @ x), A, x, c)
        a = np.array([[1.0, 2.0], [0.0, 1.0]])
        result = program.to_jax()(a, np.ones((2, 1)), np.array([[0.5]]))
        np.testing.assert_allclose(result, 1.5 * a @ np.ones((2, 1)))


@unittest.skipUnless(os.environ.get("AXIOM_LEAN") == "1", "requires Lean")
class Proofs(unittest.TestCase):
    def check(self, claims, proved):
        with ThreadPoolExecutor(8) as pool:
            reports = pool.map(lambda c: ax.verify(query(c)), claims.values())
            for name, report in zip(claims, reports, strict=True):
                with self.subTest(name):
                    self.assertEqual(report.status == "PROVED", proved, report.status)

    def test_true(self):
        self.check(TRUE, True)

    def test_false(self):
        self.check(FALSE, False)

    def test_loop_through_a_matrix(self):
        report = ax.verify(conjugate_gradients, invariant=tracks_residual)
        self.assertEqual(report.status, "PROVED")
        report = ax.verify(
            conjugate_gradients,
            invariant=lambda i, s, A, b, c: anp.all(s[1] == b - A @ s[0]),
        )
        self.assertEqual(report.status, "PROVED")
        report = ax.verify(descent_with_wrong_sign, invariant=tracks_residual)
        self.assertEqual(report.status, "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
