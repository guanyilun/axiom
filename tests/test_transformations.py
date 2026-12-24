import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import sympy as sp

import axiom as ax
from axiom.contracts import walk
from axiom.tools.transformations import Plan, plan
from examples.diagonal_mapmaker import P, d, m, mapmaker, w


class Transformations(unittest.TestCase):
    def test_both_sides_and_vector_chain(self):
        W = ax.diagonal(w)
        env = {
            "P": sp.Matrix([[1, 0], [0, 1], [1, 1]]),
            "w": sp.Matrix([1, 2, 3]),
            "m": sp.Matrix([2, 3]),
        }
        for original in (
            W @ P,
            P.T @ W,
            P.T @ W @ P @ m,
            ax.scalar(m.T @ P.T @ W @ P @ m),
        ):
            candidate = plan((P, w, m), original)
            self.assertNotIn("diagonal", [x.op for x in walk(candidate.output)])
            self.assertEqual(
                candidate.certificate.check(env, {"Map": 2, "Data": 3}), "CHECKED"
            )

    def test_invalid_weights(self):
        with self.assertRaises(TypeError):
            ax.diagonal(P)
        with self.assertRaises(TypeError):
            ax.positive_entries(P)
        c = ax.contract(
            lambda w: ax.diagonal(w),
            w,
            requires=ax.positive_entries,
            ensures=lambda w, W: ax.positive_definite(W),
        )
        for weights, expected in (
            ([1, 2], "CHECKED"),
            ([1, 0], "OUTSIDE_PRECONDITION"),
            ([-1, 2], "OUTSIDE_PRECONDITION"),
        ):
            self.assertEqual(c.check({"w": sp.Matrix(weights)}, {"Data": 2}), expected)

    def test_no_dense_reordering_when_result_is_matrix(self):
        original = P.T @ P
        self.assertEqual(plan((P,), original).rules, ())


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class CompiledPlan(unittest.TestCase):
    def test_no_quadratic_weight_allocation(self):
        import numpy as np

        args = (
            np.arange(7, dtype=np.float32)[:, None],
            np.arange(14, dtype=np.float32).reshape(7, 2) % 5,
            np.arange(1, 8, dtype=np.float32)[:, None],
        )
        baseline = ax.jit(mapmaker, d, P, w, forall=(m,))
        kernel = ax.jit(mapmaker, d, P, w, forall=(m,), optimize=True)
        self.assertIsNone(baseline.plan)
        self.assertEqual(kernel.rewrite_proof.status, "NOT_CHECKED")
        self.assertEqual(
            kernel.plan.rules, ("scale_cols", "associate_vector", "scale_rows")
        )
        self.assertEqual(len(kernel.plan.certificate.defined), 1)
        self.assertIn("tensor<7x7xf32>", baseline.lower(*args).as_text())
        self.assertNotIn("tensor<7x7xf32>", kernel.lower(*args).as_text())
        np.testing.assert_allclose(kernel(*args), baseline(*args), rtol=1e-5, atol=1e-6)

    def test_gate_rejects_unproved_rewrite(self):
        with (
            patch(
                "axiom.tools.compilation.Session._verify_operators",
                return_value=ax.Report("PROVED", "", ""),
            ),
            patch.object(Plan, "verify", return_value=ax.Report("UNKNOWN", "", "")),
            self.assertRaisesRegex(ValueError, "rewrite verification failed"),
        ):
            ax.jit(mapmaker, d, P, w, forall=(m,), verify=True, optimize=True)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_mapmaker(self):
        import numpy as np

        kernel = ax.jit(mapmaker, d, P, w, forall=(m,), optimize=True, verify=True)
        self.assertEqual(kernel.proof.status, "PROVED")
        self.assertEqual(kernel.rewrite_proof.status, "PROVED")
        self.assertIn("IsUnit", kernel.rewrite_proof.source)
        args = (
            np.array([[1.0], [2.0], [4.0]]),
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([[1.0], [2.0], [3.0]]),
        )
        report = kernel.audit([args], rtol=1e-6)
        self.assertEqual(report.numerical.status, "PASSED")
        self.assertEqual(report.rewrite.status, "PROVED")
        self.assertEqual(
            kernel.audit([(*args[:2], -args[2])]).numerical.status, "OUT_OF_DOMAIN"
        )
