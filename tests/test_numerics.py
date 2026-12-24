import unittest
from fractions import Fraction
from importlib.util import find_spec
from unittest.mock import patch

import axiom as ax
from axiom.lean import Report
from examples.least_squares import fast_objective, fit


@ax.spec
def third(x: ax.Real):
    return x / 3


@ax.implements(third)
def rounded(x):
    return x / 3


@unittest.skipUnless(find_spec("numpy"), "optional NumPy")
class NumericalChecks(unittest.TestCase):
    def test_cancellation(self):
        from examples.numerical_audit import cases, residual_objective

        with patch(
            "axiom.tools.numerics.verify", return_value=Report("PROVED", "", "")
        ) as prove:
            report = ax.audit(fast_objective, cases())
            prove.assert_called_once_with(fast_objective)
            self.assertEqual(report.checked, 9)
            r = report.numerical
            self.assertEqual(r.status, "FAILED")
            self.assertEqual((r.expected, r.computed, r.relative_error), (2, 0, 1))
            self.assertEqual(
                ax.check_numerics(residual_objective, *r.inputs).status, "PASSED"
            )
            self.assertEqual(ax.audit(residual_objective, cases()).checked, 13)
            with self.assertRaises(ValueError):
                ax.audit(fast_objective, [])

    def test_exact_division(self):
        r = ax.check_numerics(rounded, 1.0, rtol=0)
        self.assertEqual(r.expected, Fraction(1, 3))
        self.assertGreater(r.absolute_error, 0)
        self.assertEqual(ax.check_numerics(rounded, 1.0).status, "PASSED")
        with self.assertRaises(ValueError):
            ax.check_numerics(rounded, 1.0, atol=-1)

    def test_contract(self):
        import numpy as np

        x = np.ones(3)
        self.assertEqual(ax.check_numerics(fit, x, x, x).status, "PASSED")
        self.assertEqual(ax.check_numerics(fit, 0 * x, x, x).status, "OUT_OF_DOMAIN")
        with self.assertRaises(ValueError):
            ax.check_numerics(fit, x, x[:1], x)
        with self.assertRaises(ValueError):
            ax.check_numerics(rounded, float("nan"))

    def test_array_output_and_absolute_tolerance(self):
        import numpy as np

        @ax.spec
        def difference(x: ax.Vector[2]):
            return (x + 0.5) - x - 0.5

        @ax.implements(difference)
        def literal(x):
            return (x + 0.5) - x - 0.5

        x = np.array([1.0, 1e20])
        r = ax.check_numerics(literal, x)
        self.assertEqual(r.index, (1,))
        self.assertEqual(r.expected, 0)
        self.assertIsNone(r.relative_error)
        self.assertEqual(ax.check_numerics(literal, x, atol=0.5).status, "PASSED")

    def test_overflow(self):
        @ax.spec
        def square(x: ax.Real):
            return x * x

        @ax.implements(square)
        def product(x):
            return x * x

        self.assertEqual(ax.check_numerics(product, 1e300).status, "FAILED")

    def test_matrix(self):
        import numpy as np

        @ax.spec
        def reference(x: ax.SymmetricMatrix[2]):
            return x.T @ x

        @ax.implements(reference)
        def implementation(x):
            return x @ x

        self.assertEqual(ax.check_numerics(implementation, np.eye(2)).status, "PASSED")
        with self.assertRaises(ValueError):
            ax.check_numerics(implementation, np.array([[1, 2], [3, 4]]))
