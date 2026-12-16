import os
import unittest

import sympy as sp

import axiom as ax


def reverse(i, n):
    return n - 1 - i


def bounds(i, n):
    return 0 <= i, i < n


def reversal(i, n, j):
    return 0 <= j, j < n, ax.equal(i + j, n - 1)


i, n = ax.Int("i"), ax.Int("n")
x, y = ax.Space("X"), ax.Space("Y")
a = ax.LinearOperator("A", x, x)
b = ax.LinearOperator("B", y, x)


class Contracts(unittest.TestCase):
    def test_bounds_only_are_insufficient(self):
        weak = ax.contract(
            lambda i, n: i, i, n, requires=bounds, ensures=lambda i, n, j: bounds(j, n)
        )
        self.assertIsNone(weak.find_counterexample())
        bad = ax.contract(lambda i, n: i, i, n, requires=bounds, ensures=reversal)
        self.assertEqual(bad.find_counterexample(), {"i": 0, "n": 2})
        self.assertEqual(bad.check({"i": -1, "n": 2}), "OUTSIDE_PRECONDITION")
        self.assertEqual(bad.check({"i": 0, "n": 2}), "REFUTED")
        self.assertEqual(bad.check({"i": 0, "n": 1}), "CHECKED")

    def test_definedness_even_if_result_ignored(self):
        c = ax.contract(ax.inv, a, ensures=lambda a, out: ax.equal(a, a))
        self.assertEqual(c.defined, (ax.invertible(a),))
        self.assertEqual(c.check({"A": sp.zeros(2)}, {"X": 2}), "UNDEFINED")
        self.assertIn("IsUnit x0", c.lean())

    def test_invalid_contracts(self):
        with self.assertRaises(TypeError):
            ax.contract(reverse, i, n, ensures=lambda i, n, j: j == i)
        with self.assertRaises(ValueError):
            ax.contract(lambda i: i, i, ensures=lambda i, j: j < n)
        with self.assertRaises(TypeError):
            ax.contract(lambda i: i, i, ensures=lambda i, j: j < i < j)
        with self.assertRaises(ValueError):
            ax.contract(
                ax.inv,
                a,
                requires=lambda a: ax.invertible(ax.inv(a)),
                ensures=lambda a, b: ax.equal(b, b),
            )

    def test_solve(self):
        c = ax.contract(
            ax.solve,
            a,
            b,
            requires=lambda a, b: ax.invertible(a),
            ensures=lambda a, b, x: ax.equal(a @ x, b),
        )
        env = {"A": sp.eye(2), "B": sp.Matrix([1, 2])}
        self.assertEqual(c.check(env, {"X": 2, "Y": 1}), "CHECKED")
        env["A"] = sp.zeros(2)
        self.assertEqual(c.check(env, {"X": 2, "Y": 1}), "OUTSIDE_PRECONDITION")


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "set AXIOM_LEAN=1 to run Lean")
class Proofs(unittest.TestCase):
    def test_index(self):
        for fn, status in [(reverse, "PROVED"), (lambda i, n: i, "UNKNOWN")]:
            report = ax.verify(fn, i, n, requires=bounds, ensures=reversal)
            self.assertEqual(report.status, status, report.diagnostics[:500])

    def test_inverse_obligation(self):
        for pre, status in [
            (lambda a, b: ax.invertible(a), "PROVED"),
            (None, "UNKNOWN"),
        ]:
            report = ax.verify(
                ax.solve, a, b, requires=pre, ensures=lambda a, b, x: ax.equal(a @ x, b)
            )
            self.assertEqual(report.status, status, report.diagnostics[:500])

    def test_symmetry(self):
        report = ax.verify(lambda b: b.T @ b, b, ensures=lambda b, g: ax.equal(g.T, g))
        self.assertEqual(report.status, "PROVED", report.diagnostics[:500])
