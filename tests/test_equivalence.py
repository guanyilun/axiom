from __future__ import annotations

import os
import unittest
from importlib.util import find_spec

import axiom as ax
from examples.quadratic import expanded, general_power, missing_factor, power


@ax.spec
def square(x: ax.Real):
    return x**2


@ax.implements(square)
def product(y):
    return y * y


@ax.spec
def transpose_pair(a, b):
    return (a @ b).T


@ax.implements(transpose_pair)
def reverse_pair(a, b):
    return b.T @ a.T


class Equivalence(unittest.TestCase):
    def test_concrete_calls_are_unchanged(self):
        self.assertEqual(product(5), square(5))
        self.assertEqual(product.__name__, "product")

    def test_reject_control_flow_without_running(self):
        @ax.implements(square)
        def branch(x):
            if x:
                raise AssertionError("must never execute")
            return x

        self.assertEqual(ax.verify(branch).status, "UNSUPPORTED")

    def test_invalid_shapes(self):
        for args in [(), (ax.Matrix[2, 3], ax.Matrix[4, 5])]:
            self.assertEqual(ax.verify(reverse_pair, *args).status, "UNSUPPORTED")
        self.assertEqual(
            ax.verify(expanded, ax.Vector[3], ax.Matrix[3, 3]).status, "UNSUPPORTED"
        )
        with self.assertRaises(ValueError):
            ax.Vector[-1]

    def test_reject_index_and_result_mismatch(self):
        @ax.implements(power)
        def index(x, m):
            return x[3]

        @ax.implements(power)
        def vector(x, m):
            return m @ x

        for fn in (index, vector):
            self.assertEqual(ax.verify(fn).status, "UNSUPPORTED")

    def test_reject_ambiguous_contracts(self):
        with self.assertRaises(TypeError):
            ax.verify(product, requires=lambda x: x > 0)
        with self.assertRaises(TypeError):
            ax.verify(product, against=product)
        with self.assertRaises(TypeError):
            ax.implements(product)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_fixed_shapes(self):
        for report in (
            ax.verify(product),
            ax.verify(reverse_pair, ax.Matrix[2, 3], ax.Matrix[3, 4]),
            ax.verify(expanded),
        ):
            self.assertEqual(report.status, "PROVED", report.diagnostics)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_counterexamples(self):
        for result in (
            ax.verify(missing_factor),
            ax.verify(expanded, against=general_power),
        ):
            self.assertEqual(result.status, "REFUTED", result.diagnostics)
            self.assertIsNotNone(result.counterexample)
        D = result.counterexample["D"]
        self.assertNotEqual(D[0][1], D[1][0])


@ax.spec
def trace_times_first(h: ax.SymmetricMatrix[3], n: ax.Vector[3]):
    return (h[0, 0] + h[1, 1] + h[2, 2]) * n[0]


def traceless(h):
    return h[0, 0] + h[1, 1] + h[2, 2] == 0


@ax.implements(trace_times_first, requires=traceless)
def trace_times_first_tt(h, n):
    """A precondition may take a prefix of the implementation inputs."""
    return 0 * n[0]


@ax.spec
def sum_of_squares(x: ax.Real, y: ax.Real, z: ax.Real):
    return x * x + y * y + z * z


def z_is_negated_sum(x, y, z):
    return x + y + z == 0


@ax.implements(sum_of_squares, requires=z_is_negated_sum)
def sum_of_squares_on_plane(x, y, z):
    """Nonlinear identity that needs the hypothesis (closed by grind)."""
    return 2 * (x * x + x * y + y * y)


class Nonlinear(unittest.TestCase):
    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_precondition_takes_prefix(self):
        report = ax.verify(trace_times_first_tt)
        self.assertEqual(report.status, "PROVED", report.diagnostics)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_nonlinear_identity_with_hypothesis(self):
        report = ax.verify(sum_of_squares_on_plane)
        self.assertEqual(report.status, "PROVED", report.diagnostics)


class GuardPrefix(unittest.TestCase):
    def test_excess_guard_arguments(self):
        def excess(h, n, unused):
            return n[0] > 0

        @ax.implements(trace_times_first, requires=excess)
        def invalid(h, n):
            return n[0]

        self.assertEqual(ax.verify(invalid).status, "UNSUPPORTED")

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_numerical_domain(self):
        import numpy as np

        for h, status in (
            (np.diag([1.0, 0.0, -1.0]), "PASSED"),
            (np.eye(3), "OUT_OF_DOMAIN"),
        ):
            result = ax.check_numerics(trace_times_first_tt, h, np.ones(3))
            self.assertEqual(result.status, status)

    @unittest.skipUnless(
        find_spec("jax") and os.getenv("AXIOM_LEAN"), "requires JAX and Lean"
    )
    def test_jax_audit_domain(self):
        import numpy as np

        kernel = ax.jit(trace_times_first_tt, verify=True)
        cases = [(np.diag([1.0, 0.0, -1.0]), np.ones(3)), (np.eye(3), np.ones(3))]
        result = kernel.audit(cases)
        self.assertEqual(result.checked, 2)
        self.assertEqual(result.numerical.status, "OUT_OF_DOMAIN")
        self.assertEqual(ax.evidence(result)["executions"][0]["backend"], "jax")
