import os
import unittest

import sympy as sp

import axiom as ax
from examples.mapmaker import P, W, admissible, d, m, mapmaker, objective, optimal


class MapMaker(unittest.TestCase):
    def setUp(self):
        self.contract = ax.contract(
            mapmaker, d, P, W, requires=admissible, ensures=optimal, forall=(m,)
        )
        self.dims = {"Map": 2, "Data": 3}
        self.env = {
            "P": sp.Matrix([[1, 0], [0, 1], [1, 1]]),
            "W": sp.diag(1, 2, 3),
            "d": sp.Matrix([1, 2, 4]),
            "m": sp.Matrix([0, 0]),
        }

    def test_optimality(self):
        c = self.contract
        self.assertEqual(c.defined, (ax.invertible(P.T @ W @ P),))
        self.assertEqual(c.check(self.env, self.dims), "CHECKED")
        estimate = ax.evaluate(c.output, self.env, self.dims)
        self.assertEqual(estimate, sp.Matrix([17, 25]) / 11)
        self.assertEqual(c.check(dict(self.env, m=estimate), self.dims), "CHECKED")
        self.assertEqual(
            ax.evaluate(objective(c.output, d, P, W), self.env, self.dims),
            sp.Rational(6, 11),
        )
        self.assertIn("Matrix (Fin d0) (Fin 1)", c.lean())

    def test_invalid_inputs(self):
        for change in (
            {"W": sp.Matrix([[2, 1, 0], [-1, 2, 0], [0, 0, 1]])},
            {"W": sp.diag(1, -1, 1)},
            {"P": sp.ones(3, 2)},
        ):
            with self.subTest(change=change):
                self.assertEqual(
                    self.contract.check(dict(self.env, **change), self.dims),
                    "OUTSIDE_PRECONDITION",
                )

    def test_shapes_and_scope(self):
        with self.assertRaises(TypeError):
            ax.scalar(P.T @ P)
        with self.assertRaises(TypeError):
            objective(d, d, P, W)
        with self.assertRaises(ValueError):
            ax.contract(
                lambda d: m, d, ensures=lambda d, x, m: ax.equal(x, m), forall=(m,)
            )
        with self.assertRaises(ValueError):
            ax.contract(
                mapmaker, d, P, W, ensures=lambda d, P, W, x: optimal(d, P, W, x, m)
            )

    def test_nested_quantified_contract_requires_explicit_support(self):
        @ax.verified(requires=admissible, ensures=optimal)
        def wrapper(d, P, W):
            return mapmaker(d, P, W)

        with self.assertRaisesRegex(TypeError, "nested"):
            ax.verify(wrapper, d, P, W, forall=(m,))
        self.assertEqual(mapmaker(d, P, W), self.contract.output)

    def test_scalar_obligations(self):
        c = ax.contract(
            lambda d, W: ax.scalar(d.T @ ax.inv(W) @ d),
            d,
            W,
            ensures=lambda d, W, x: ax.equal(x, x),
        )
        self.assertEqual(c.defined, (ax.invertible(W),))
        self.assertEqual(c.check(dict(self.env, W=sp.zeros(3)), self.dims), "UNDEFINED")


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class MapMakerLean(unittest.TestCase):
    def test_optimality(self):
        session = ax.Session()
        report = session.verify(mapmaker, d, P, W, forall=(m,))
        self.assertFalse(report.reused)
        self.assertTrue(session.verify(mapmaker, d, P, W, forall=(m,)).reused)
        self.assertEqual(report.status, "PROVED", report.diagnostics[:1000])

    def test_independent_congruence(self):
        report = ax.verify(
            lambda P, W: P.T @ W @ P,
            P,
            W,
            requires=lambda P, W: (ax.injective(P), ax.positive_definite(W)),
            ensures=lambda P, W, A: ax.positive_definite(A),
        )
        self.assertEqual(report.status, "PROVED", report.diagnostics[:1000])

    def test_wrong_implementation(self):
        def wrong(d, P, W):
            return ax.solve(P.T @ W @ P, P.T @ d)

        report = ax.verify(
            wrong, d, P, W, requires=admissible, ensures=optimal, forall=(m,)
        )
        self.assertEqual(report.status, "UNKNOWN")
        c = ax.contract(
            wrong, d, P, W, requires=admissible, ensures=optimal, forall=(m,)
        )
        env = {
            "P": sp.ones(2, 1),
            "d": sp.Matrix([0, 3]),
            "W": sp.diag(1, 2),
            "m": sp.Matrix([2]),
        }
        self.assertEqual(c.check(env, {"Data": 2, "Map": 1}), "REFUTED")

    def test_missing_hypotheses(self):
        for pre in (
            lambda d, P, W: ax.positive_definite(W),
            lambda d, P, W: ax.injective(P),
        ):
            report = ax.verify(
                mapmaker, d, P, W, requires=pre, ensures=optimal, forall=(m,)
            )
            self.assertEqual(report.status, "UNKNOWN", report.diagnostics[:1000])
