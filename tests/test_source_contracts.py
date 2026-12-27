"""Claims about what a function on arrays returns."""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.source_contracts import source_contract
from examples.matrix_free import before_each_step, conjugate_gradients, solved


@ax.verified(
    requires=lambda x, c: (c > 0, anp.size(x) > 0),
    ensures=lambda x, c, y: y > anp.max(x),
)
def above(x: ax.Vector["n"], c: ax.Real):
    return anp.max(x) + c


@ax.verified(ensures=lambda A, w, out: (out[1] == anp.sum(w), out[0] == A * anp.sum(w)))
def scaled(A: ax.Matrix["m", "n"], w: ax.Vector["k"]):
    total = anp.sum(w)
    return total * A, total


@ax.verified(requires=lambda s: s >= 1, ensures=lambda s, out: out <= 1)
def countdown(s: ax.Real):
    return lax.while_loop(lambda s: s > 1, lambda s: s - 1 / 2, s)


@ax.verified(ensures=lambda x, out: out[0] == x)
def undefined_output(x: ax.Real):
    return x, 1 / x


@ax.verified(ensures=lambda x, out: out == x)
def undefined_step(x: ax.Real):
    unused = 1 / x  # noqa: F841 -- It must be defined all the same.
    return x


@ax.verified(ensures=lambda x, out: out / x == 1)
def undefined_condition(x: ax.Real):
    return x


@ax.verified(ensures=lambda x, out: (0 * (1 / x) == 0, out == x)[1])
def undefined_unused(x: ax.Real):
    # The condition computes 1 / x without using it.
    return x


@ax.verified(ensures=lambda out, y: y == out)
def named_out(out: ax.Real):
    return out


@ax.verified(ensures=lambda x, out: out == x)
def wrong(x: ax.Vector["n"]):
    return 0 * x


@ax.verified(ensures=lambda A, b, steps, out: out[1] == b)
def postponed(A: 'ax.Matrix["n", "n"]', b: 'ax.Vector["n"]', steps: "ax.Real"):
    return A @ b, b


def weighted_residual(s, P, w, d, tol, limit):
    return s[2] == P.T @ (w * d) - P.T @ (w * (P @ s[1]))


@ax.verified(
    ensures=lambda P, w, d, tol, limit, out: (
        (out[1] >= limit)
        | (anp.sum((P.T @ (w * d) - P.T @ (w * (P @ out[0]))) ** 2) <= tol)
    )
)
def weighted(
    P: ax.Matrix["m", "n"],
    w: ax.Vector["m"],
    d: ax.Vector["m"],
    tol: ax.Real,
    limit: ax.Real,
):
    """Steepest descent for weighted least squares."""

    def step(s):
        i, x, r = s
        q = P.T @ (w * (P @ r))
        size = anp.where(r @ q > 0, (r @ r) / anp.where(r @ q > 0, r @ q, 1), 0)
        return i + 1, x + size * r, r - size * q

    b = P.T @ (w * d)
    i, x, _ = lax.while_loop(
        lambda s: (s[0] < limit) & (s[2] @ s[2] > tol), step, (0, anp.zeros_like(b), b)
    )
    return x, i


@ax.verified(
    requires=lambda X, Y, F, W: anp.all(W >= 0),
    ensures=lambda X, Y, F, W, out: (
        out[0] == out[1],
        out[2] >= 0,
        out[2] == anp.sum(W * (X @ F.T) ** 2),
    ),
)
def filtered(
    X: ax.Matrix["d", "n"],
    Y: ax.Matrix["d", "n"],
    F: ax.Matrix["f", "n"],
    W: ax.Matrix["d", "f"],
):
    """A filter with weights for each row is symmetric and never negative."""
    of_x, of_y = ((X @ F.T) * W) @ F, ((Y @ F.T) * W) @ F
    return anp.sum(Y * of_x), anp.sum(of_y * X), anp.sum(X * of_x)


@ax.verified(ensures=lambda X, F, W, out: (out[0] == out[1], out[2] == X @ F.T))
def by_row(X: ax.Matrix["d", "n"], F: ax.Matrix["f", "n"], W: ax.Matrix["d", "f"]):
    rows = ax.vmap(lambda x, w: F.T @ (w * (F @ x)))(X, W)
    return rows, ((X @ F.T) * W) @ F, ax.vmap(lambda x: x @ F.T)(X)


@ax.verified(requires=lambda x, F: F.T @ F @ x == x, ensures=lambda x, F, out: out == x)
def round_trip(x: ax.Vector["n"], F: ax.Matrix["f", "n"]):
    return F.T @ (F @ x)


def filtered_residual(s, P, F, W, D, tol, limit):
    b = (((D @ F.T) * W) @ F) @ P
    return s[2] == b - ((((s[1] @ P.T) @ F.T) * W) @ F) @ P


@ax.verified(
    ensures=lambda P, F, W, D, tol, limit, out: (
        (out[1] >= limit)
        | (
            anp.sum(
                ((((D @ F.T) * W) @ F) @ P - ((((out[0] @ P.T) @ F.T) * W) @ F) @ P)
                ** 2
            )
            <= tol
        )
    )
)
def filtered_fit(
    P: ax.Matrix["t", "n"],
    F: ax.Matrix["f", "t"],
    W: ax.Matrix["d", "f"],
    D: ax.Matrix["d", "t"],
    tol: ax.Real,
    limit: ax.Real,
):
    """Steepest descent for one fit per row, with weights after a transform."""

    def step(s):
        i, x, r = s
        q = ((((r @ P.T) @ F.T) * W) @ F) @ P
        curve = anp.sum(r * q)
        size = anp.where(curve > 0, anp.sum(r * r) / anp.where(curve > 0, curve, 1), 0)
        return i + 1, x + size * r, r - size * q

    b = (((D @ F.T) * W) @ F) @ P
    i, x, _ = lax.while_loop(
        lambda s: (s[0] < limit) & (anp.sum(s[2] * s[2]) > tol),
        step,
        (0, anp.zeros_like(b), b),
    )
    return x, i


@ax.verified(requires=lambda x, c: c > 0, ensures=lambda x, c, y: anp.sum(y**2) <= c)
def shrinking(x: ax.Vector["n"], c: ax.Real):
    return lax.while_loop(lambda s: anp.sum(s**2) > c, lambda s: s / 2, x)


def trivial(A):
    return ax.Lemma(ax.equal(A.T.T, A))


def solver(ensures):
    return conjugate_gradients, {"ensures": ensures, "invariant": before_each_step}


CLAIMS = {
    "guard": (above, {}, "PROVED"),
    "no guard": (above, {"requires": lambda x, c: c > 0}, "UNKNOWN"),
    "two sizes": (scaled, {}, "PROVED"),
    "strings": (postponed, {}, "PROVED"),
    "while": (countdown, {"decreases": lambda s, start: 2 * s}, "PROVED"),
    "output": (undefined_output, {}, "UNKNOWN"),
    "step": (undefined_step, {}, "UNKNOWN"),
    "condition": (undefined_condition, {}, "UNKNOWN"),
    "unused condition": (undefined_unused, {}, "UNKNOWN"),
    "name": (named_out, {}, "PROVED"),
    "wrong": (wrong, {}, "UNKNOWN"),
    "solver": (
        *solver(
            lambda A, b, tol, limit, out: (
                *solved(A, b, tol, limit, out),
                anp.sum(out[1] ** 2) >= 0,
                anp.sum(out[1] ** 2) == anp.sum((b - A @ out[0]) ** 2),
            )
        ),
        "PROVED",
    ),
    "one wrong condition": (
        *solver(lambda A, b, tol, limit, out: (out[1] == b - A @ out[0], out[1] == b)),
        "UNKNOWN",
    ),
    "always solved": (
        *solver(lambda A, b, tol, limit, out: solved(A, b, tol, limit + 1, out)[1]),
        "UNKNOWN",
    ),
    "weighted": (weighted, {"invariant": weighted_residual}, "PROVED"),
    "filtered": (filtered, {}, "PROVED"),
    "filtered, any sign": (
        filtered,
        {
            "requires": lambda X, Y, F, W: anp.all(W <= 1),
            "ensures": lambda X, Y, F, W, out: out[2] >= 0,
        },
        "UNKNOWN",
    ),
    "filtered, wrong form": (
        filtered,
        {"ensures": lambda X, Y, F, W, out: out[0] == out[2]},
        "UNKNOWN",
    ),
    "by row": (by_row, {}, "PROVED"),
    "round trip": (round_trip, {}, "PROVED"),
    "round trip, not orthonormal": (
        round_trip,
        {"requires": lambda x, F: anp.sum(x) == 0},
        "UNKNOWN",
    ),
    "filtered fit": (filtered_fit, {"invariant": filtered_residual}, "PROVED"),
    "filtered fit, wrong sign": (
        filtered_fit,
        {
            "invariant": lambda s, P, F, W, D, tol, limit: (
                s[2] == (((D @ F.T) * W) @ F) @ P + s[1]
            )
        },
        "UNKNOWN",
    ),
    "shrinking": (
        shrinking,
        {"decreases": lambda s, x, c: 4 * anp.sum(s**2) / (3 * c)},
        "PROVED",
    ),
    "shrinking, too fast": (
        shrinking,
        {"decreases": lambda s, x, c: anp.sum(s**2) / c},
        "UNKNOWN",
    ),
    "wrong invariant": (
        conjugate_gradients,
        {"invariant": lambda s, A, b, tol, limit: s[2] == b + A @ s[1]},
        "UNKNOWN",
    ),
}


class Reading(unittest.TestCase):
    def test_contract(self):
        contract = source_contract(scaled.__axiom__)
        self.assertEqual(len(contract.outputs), 2)
        self.assertEqual(len(contract.conditions), 2)
        self.assertIsNone(contract.guard)

    def test_python_calls(self):
        self.assertEqual(undefined_output(2.0), (2.0, 0.5))

    def test_integer_functions_stay_as_they_are(self):
        @ax.verified(ensures=lambda n, r: r >= n)
        def more(n: int):
            return n + 1

        from axiom.source_contracts import is_source_contract

        self.assertFalse(is_source_contract(more))
        self.assertTrue(is_source_contract(above))

    def test_unsupported(self):
        @ax.verified(ensures=lambda x, y, r: r == x)
        def partly(x: ax.Real, y):
            return x

        @ax.verified(ensures=lambda x, r: r == x)
        def fixed(x: ax.Vector[3]):
            return x

        @ax.verified(ensures=lambda x, r: r[0] == x)
        def nested(x: ax.Real):
            return x, (x, x)

        @ax.verified(ensures=lambda x, r: r)
        def no_condition(x: ax.Real):
            return x

        @ax.verified
        def no_claim(x: ax.Real):
            return x

        for fn, error, message in (
            (partly, TypeError, "annotate the input y too"),
            (fixed, ValueError, "named sizes"),
            (nested, ValueError, "one result or a tuple"),
            (no_condition, TypeError, "expected a condition"),
            (no_claim, ValueError, "needs a postcondition"),
        ):
            with self.subTest(fn.__name__), self.assertRaisesRegex(error, message):
                ax.verify(fn)
        # Even if no condition uses the value that is undefined at c = 0.
        with self.assertRaisesRegex(ValueError, "defined for all inputs"):
            ax.verify(above, requires=lambda x, c: (1 / c > 0, c > 0)[1])
        with self.assertRaisesRegex(TypeError, "annotations"):
            ax.verify(above, ax.Int("x"))


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class Kernels(unittest.TestCase):
    def test_outputs(self):
        import jax
        import numpy as np

        kernel = ax.jit(scaled)
        a, w = np.ones((2, 3), np.float32), np.float32([1, 2])
        for matrix, total in (kernel(a, w), kernel.checked(a, w)[1]):
            np.testing.assert_array_equal(matrix, 3 * a)
            self.assertEqual((float(total), matrix.dtype), (3, np.float32))
        self.assertTrue(kernel.checked(a, w)[0])
        self.assertFalse(ax.jit(undefined_output).checked(0.0)[0])
        A, b = np.diag(np.float32([1, 2, 4])), np.ones(3, np.float32)
        solve = ax.jit(conjugate_gradients)
        for matrix in (A, lambda v: A @ v):
            x, _, steps = solve(matrix, b, 1e-8, 50.0)
            np.testing.assert_allclose(x, [1, 0.5, 0.25], rtol=1e-3)
            self.assertLess(steps, 10)
        self.assertEqual(solve(A, b, 1e-8, 2.0)[2], 2)
        self.assertTrue(solve.checked(A, b, 1e-8, 50.0)[0])
        # A value that is not finite ends the loop.
        self.assertFalse(solve.checked(A, b * np.nan, 1e-8, 50.0)[0])
        gradient = jax.grad(lambda w: kernel(a, w)[1])(w)
        np.testing.assert_array_equal(gradient, [1, 1])

    def test_what_needs_a_reference(self):
        with self.assertRaisesRegex(TypeError, "check_against"):
            ax.jit(countdown).audit([(3.0,)])
        with self.assertRaisesRegex(TypeError, "no such options"):
            ax.jit(countdown, optimize=True)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_claims(self):
        def run(claim):
            fn, options, _ = claim
            return ax.verify(fn, **options)

        with ThreadPoolExecutor(4) as pool:
            reports = dict(zip(CLAIMS, pool.map(run, CLAIMS.values()), strict=True))
        for name, (_, _, status) in CLAIMS.items():
            with self.subTest(name):
                self.assertEqual(reports[name].status, status)
        found = [g.status for g in reports["one wrong condition"].obligations]
        self.assertEqual(found, ["PROVED", "UNKNOWN"])
        self.assertEqual(len(reports["one wrong condition"].unsolved), 1)
        self.assertIn("out_", reports["name"].obligations[0].expression)
        goal = reports["guard"].obligations[0]
        self.assertIn("out", goal.expression)
        self.assertIn("c", goal.assumptions[0])
        record = json.loads(json.dumps(ax.evidence(reports["solver"])))
        self.assertEqual((record["status"], len(record["steps"])), ("PROVED", 4))
        self.assertTrue(all(s["replay"] for s in record["steps"]))

    def test_session_and_kernel(self):
        package = ax.Package("transposes")
        A = ax.LinearOperator("A", ax.Space("X"), ax.Space("Y"))
        package.lemma(A)(trivial)
        with ax.Session(using=[package]) as session:
            self.assertRaisesRegex(
                TypeError, "packages support", session.verify, scaled
            )
        with ax.Session() as session:
            self.assertFalse(session.verify(scaled).reused)
            self.assertTrue(session.verify(scaled).reused)
        with self.assertRaisesRegex(ValueError, "verification required"):
            ax.jit(wrong, verify=True)


if __name__ == "__main__":
    unittest.main()
