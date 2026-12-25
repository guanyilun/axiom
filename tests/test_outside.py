"""Tests of code that Axiom cannot read."""

import json
import unittest
from fractions import Fraction
from importlib.util import find_spec

import axiom as ax
from examples.first_check import expanded, squared_difference

if find_spec("numpy"):
    import numpy as np

    from examples.outside_code import fast, matrix, on_cases, shifted, solution


def fast_values(N, d):
    return fast(d)


X, Y = ax.Space("X"), ax.Space("Y")
A = ax.LinearOperator("A", X, Y)
x, y = ax.vector("x", X), ax.vector("y", X)
product = ax.capture(lambda A, x: A @ x, A, x)
dot = ax.capture(lambda x, y: ax.scalar(x.T @ y), x, y)


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class Compare(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 0.1]])
        self.v = np.array([1.0, 0.5, 3.0])

    def test_solver(self):
        cases = [(matrix(n), np.arange(n) - 2.0) for n in (4, 5)]
        good = ax.check_against(on_cases(fast), solution, cases, atol=1e-14)
        self.assertEqual((good.status, good.checked, good.exact), ("PASSED", 2, True))
        self.assertGreater(good.largest_error, 0)
        bad = ax.check_against(on_cases(shifted), solution, cases, atol=1e-14)
        self.assertEqual((bad.status, bad.checked), ("FAILED", 1))
        self.assertIn("shifted", str(bad))
        self.assertIn("expected", str(bad))

    def test_exact_errors(self):
        # 0.1 is not a tenth, and the exact product is known.
        def off(a, v):
            return a @ v + np.array([0, 2.0**-40])

        report = ax.check_against(off, product, [(self.a, self.v)], atol=2**-41, rtol=0)
        self.assertEqual(report.status, "FAILED")
        self.assertEqual(report.failure.index, (1,))
        expected = 3 * Fraction(0.1) - Fraction(1, 2)
        self.assertEqual(report.failure.expected, expected)
        self.assertAlmostEqual(float(report.largest_error), 2.0**-40, delta=1e-16)
        passed = ax.check_against(off, product, [(self.a, self.v)], atol=2**-39, rtol=0)
        self.assertEqual(passed.status, "PASSED")

    def test_scale(self):
        # The second entry should be 0. Its error is small next to the first.
        def noisy(a, v):
            return np.array([1.0, 1e-13])

        cases = [(np.eye(2), np.array([1.0, 0.0]))]
        for scale, status, relative in (
            ("entry", "FAILED", float("inf")),
            ("array", "PASSED", 1e-13),
        ):
            for reference in (product, np.matmul):
                r = ax.check_against(noisy, reference, cases, scale=scale, rtol=1e-12)
                self.assertEqual(r.status, status)
                self.assertAlmostEqual(float(r.largest_relative_error), relative)

    def test_shapes(self):
        column = self.v[:, None]
        for v in (self.v, column):
            for fn in (np.matmul, lambda a, v: (a @ v).ravel()):
                report = ax.check_against(fn, product, [(self.a, v)])
                self.assertEqual(report.status, "PASSED", report)
        self.assertEqual(
            ax.check_against(np.vdot, dot, [(self.v, column)]).status, "PASSED"
        )
        report = ax.check_against(lambda a, v: a.T, product, [(self.a, self.v)])
        self.assertIn("Shape (3, 2)", str(report))

    def test_references(self):
        cases = [(4.0, 3.0), (100_000_001.0, 100_000_000.0)]

        good = ax.check_against(lambda a, b: (a - b) ** 2, squared_difference, cases)
        self.assertEqual(good.status, "PASSED")
        bad = ax.check_against(expanded, squared_difference, cases)
        self.assertEqual((bad.status, bad.checked), ("FAILED", 2))
        code = ax.check_against(expanded, lambda a, b: (a - b) ** 2, cases)
        self.assertEqual((code.status, code.exact), ("FAILED", False))
        with self.assertRaises(TypeError):
            ax.check_against(expanded, 3, cases)

    def test_outside_the_domain(self):
        report = ax.check_against(
            on_cases(fast), solution, [(-matrix(4), np.ones(4))], atol=1
        )
        self.assertEqual(report.status, "OUT_OF_DOMAIN")
        self.assertIn("does not apply", str(report))

    def test_results_that_are_no_numbers(self):
        def divides(a, v):
            return 1 / 0

        for fn in (lambda a, v: a @ v * np.nan, lambda a, v: a @ v * 1j, divides):
            report = ax.check_against(fn, product, [(self.a, self.v)], atol=1e9)
            self.assertEqual(report.status, "FAILED")

    def test_inputs_stay_as_they_are(self):
        def careless(a, v):
            v *= 2
            return a @ v

        before = self.v.copy()
        report = ax.check_against(careless, product, [(self.a, self.v)])
        self.assertEqual(report.status, "FAILED")
        np.testing.assert_array_equal(self.v, before)

    def test_a_shared_buffer(self):
        buffer = np.empty(3)

        def copied(v):
            np.copyto(buffer, v)
            return buffer

        def zeros(v):
            buffer.fill(0)
            return buffer

        self.assertEqual(ax.check_against(zeros, copied, [self.v]).status, "FAILED")

    def test_columns_from_the_code(self):
        report = ax.check_against(lambda v: v[:, None], lambda v: v, [self.v])
        self.assertEqual(report.status, "PASSED")

    def test_exact_values_beyond_floats(self):
        v = np.array([1e200])
        report = ax.check_against(lambda x, y: 0.0, dot, [(v, v)])
        self.assertIn("expected inf", str(report))

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_jax_arrays(self):
        import jax.numpy as jnp

        @ax.spec
        def double(x: ax.Vector[2]):
            return 2 * x

        v = jnp.array([1.0, 2.0])
        for reference in (double, lambda x: x + x):
            report = ax.check_against(lambda x: 2 * x, reference, [v])
            self.assertEqual(report.status, "PASSED")

    def test_arguments(self):
        case = [(self.a, self.v)]
        for kwargs in ({"rtol": -1}, {"atol": float("nan")}, {"scale": "row"}):
            with self.assertRaises(ValueError):
                ax.check_against(np.matmul, product, case, **kwargs)
        with self.assertRaisesRegex(ValueError, "at least one"):
            ax.check_against(np.matmul, product, [])


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class CheckOperator(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.a = rng.standard_normal((5, 8))
        self.square = self.a.T @ self.a
        self.x = np.zeros(8)

    def failed(self, *args, **kwargs):
        report = ax.check_operator(*args, **kwargs)
        failed = [p.name for p in report.properties if p.status == "FAILED"]
        self.assertEqual(report.status, "FAILED" if failed else "PASSED")
        return failed

    def test_matrices(self):
        both = {"symmetric": True, "semidefinite": True}
        self.assertEqual(self.failed(lambda x: self.square @ x, self.x, **both), [])
        self.assertEqual(
            self.failed(lambda x: -self.square @ x, self.x, **both), ["semidefinite"]
        )
        tilted = self.square + np.triu(np.full((8, 8), 1e-6))
        self.assertEqual(
            self.failed(lambda x: tilted @ x, self.x, **both), ["symmetric"]
        )

    def test_adjoint(self):
        def forward(x):
            return self.a @ x

        for factor, failed in ((1, []), (1 + 1e-6, ["adjoint"])):
            found = self.failed(
                forward, self.x, adjoint=lambda y, c=factor: c * (self.a.T @ y)
            )
            self.assertEqual(found, failed)

    def test_nonlinear(self):
        for fn in (
            np.abs,
            lambda x: x + 1e-3,
            lambda x: np.clip(x, -50, 50),
            lambda x: np.where(np.abs(x) > 1e-2, x, 0),
            lambda x: x * np.nan,
        ):
            self.assertEqual(self.failed(fn, np.zeros((4, 50))), ["linear"])

    def test_extreme_units(self):
        for unit in (1e-200, 1e200):
            both = {"symmetric": True, "semidefinite": True}
            self.assertEqual(self.failed(lambda x, u=unit: u * x, self.x, **both), [])
            self.assertEqual(
                self.failed(lambda x, u=unit: u * np.abs(x), self.x), ["linear"]
            )

    def test_a_mistake_looks_the_same_at_every_size(self):
        errors = []
        for n in (100, 100_000):
            report = ax.check_operator(shifted, np.zeros(n), symmetric=True)
            errors.append(report.properties[1].error)
        self.assertGreater(min(errors), 0.1)

    def test_single_precision(self):
        a = self.square.astype(np.float32)
        x = self.x.astype(np.float32)
        report = ax.check_operator(lambda x: a @ x, x, rtol=1e-5, symmetric=True)
        self.assertEqual((report.status, report.dtype), ("PASSED", "float32"))
        self.assertEqual(self.failed(lambda x: a @ x, x), ["linear"])

    def test_arguments(self):
        with self.assertRaisesRegex(ValueError, "keeps the shape"):
            ax.check_operator(lambda x: self.a @ x, self.x, symmetric=True)
        with self.assertRaisesRegex(ValueError, "expected"):
            ax.check_operator(lambda x: x, self.x, adjoint=lambda y: y[:3])
        with self.assertRaises(TypeError):
            ax.check_operator(np.fft.fft, self.x)
        for example in (np.zeros(3, int), np.zeros(0)):
            with self.assertRaises(TypeError):
                ax.check_operator(lambda x: x, example)

    def test_evidence(self):
        reports = (
            ax.check_operator(shifted, np.zeros(9), symmetric=True),
            # A shift does not change a constant.
            ax.check_against(on_cases(shifted), fast_values, [(matrix(4), np.ones(4))]),
            ax.check_against(
                on_cases(shifted), solution, [(matrix(4), np.arange(4.0))]
            ),
        )
        kinds = []
        for report in reports:
            record = json.loads(json.dumps(ax.evidence(report), allow_nan=False))
            kinds.append((record["kind"], record["status"]))
        self.assertEqual(
            kinds,
            [
                ("operator_check", "FAILED"),
                ("comparison", "PASSED"),
                ("comparison", "FAILED"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
