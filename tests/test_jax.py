import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import axiom as ax
import axiom.numpy as anp
from examples.least_squares import fast_objective, fit
from examples.mapmaker import P, W, d, m, mapmaker
from examples.quadratic import expanded, missing_factor


@ax.spec
def energy(x: ax.Vector["n"]):  # noqa: F821
    return anp.sum(x**2)


@ax.implements(energy)
def dot(x):
    return x @ x


@unittest.skipUnless(find_spec("jax"), "optional JAX")
class JaxTests(unittest.TestCase):
    def test_transformations(self):
        import jax
        import jax.numpy as jnp
        import numpy as np

        f = ax.jit(dot)
        x = jnp.arange(4.0)
        self.assertEqual(float(jax.jit(f)(x)), 14)
        np.testing.assert_array_equal(jax.grad(f)(x), 2 * x)
        np.testing.assert_array_equal(jax.vmap(f)(jnp.stack([x, x * 2])), [14, 56])
        self.assertEqual(f.proof.status, "NOT_CHECKED")
        self.assertEqual(float(f.lower(x).compile()(x)), 14)
        with self.assertRaises(ValueError):
            f(jnp.eye(2))

    def test_shared_and_discarded_array_statements(self):
        import numpy as np

        @ax.spec
        def twice(x: ax.Real):
            return x + x

        @ax.implements(twice)
        def apply(x):
            unused = 1 / x  # noqa: F841
            shared = x + 0
            return shared + shared

        f = ax.jit(apply)
        graph = f.ir.programs[apply, False]
        self.assertIs(graph.expression.left, graph.expression.right)
        self.assertIs(graph.expression.left, graph.statements[1])
        self.assertEqual(graph.statements[0].sort, ax.Sort("real"))
        self.assertEqual(float(f(np.array(3.0))), 6)
        if os.getenv("AXIOM_LEAN"):
            self.assertNotEqual(ax.verify(apply).status, "PROVED")

    def test_snapshot(self):
        import numpy as np

        @ax.implements(energy)
        def caller(x):
            return helper(x)

        helper = dot
        compiled = ax.jit(caller)
        helper = None
        self.assertEqual(float(compiled(np.ones(4))), 4)
        self.assertEqual(float(compiled(np.ones(3))), 3)

    def test_arrays(self):
        import numpy as np

        x = np.arange(3.0)
        self.assertEqual(float(ax.jit(expanded)(x, np.eye(3))), 5)
        self.assertEqual(float(ax.jit(fit)(x, 2 * x, x)), 2)
        with self.assertRaises(ValueError):
            ax.jit(fast_objective)(x, x[:2], x, 1.0)

    def test_precision(self):
        import jax

        if not jax.config.x64_enabled:
            with self.assertRaisesRegex(ValueError, "float64"):
                ax.jit(dot, dtype="float64")
        with self.assertRaises(TypeError):
            ax.jit(dot, dtype="int32")

    def test_checked_kernels(self):
        import numpy as np

        f = ax.jit(fit)
        x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        valid, value = f.checked(x, 2 * x, x)
        self.assertTrue(bool(valid))
        self.assertEqual(float(value), float(f(x, 2 * x, x)))
        # A zero denominator and a non-finite input are both reported.
        self.assertFalse(bool(f.checked(x, 2 * x, 0 * x)[0]))
        self.assertFalse(bool(f.checked(x * np.inf, x, x)[0]))
        g = ax.jit(mapmaker, d, P, W, forall=(m,))
        a = np.ones((3, 1), dtype=np.float32)
        valid, value = g.checked(a, a, np.eye(3, dtype=np.float32))
        self.assertTrue(bool(valid))
        np.testing.assert_allclose(value, [[1]])
        self.assertFalse(bool(g.checked(a * np.nan, a, np.eye(3))[0]))

    def test_operator_solve(self):
        import numpy as np

        f = ax.jit(mapmaker, d, P, W, forall=(m,))
        self.assertEqual(f.ir.contract.output.op, "solve")
        a = np.ones((3, 1))
        np.testing.assert_allclose(f(a, a, np.eye(3)), [[1]])
        with self.assertRaises(ValueError):
            f(a, a, np.eye(2))

    def test_gate(self):
        with (
            patch(
                "axiom.tools.compilation.check_tasks",
                return_value=ax.Report("UNKNOWN", "", ""),
            ),
            self.assertRaisesRegex(ValueError, "UNKNOWN"),
        ):
            ax.jit(dot, verify=True)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_verified_decorator_and_reduction(self):
        import numpy as np

        @ax.jit(verify=True)
        @ax.implements(energy)
        def squared(x):
            return anp.sum(x * x)

        self.assertEqual(squared.proof.status, "PROVED")
        self.assertEqual(float(squared(np.arange(4.0))), 14)
        self.assertEqual(squared.audit([(np.arange(4.0),)]).numerical.status, "PASSED")
        with self.assertRaisesRegex(ValueError, "REFUTED"):
            ax.jit(missing_factor, verify=True)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_audit(self):
        import numpy as np

        from examples.numerical_audit import cases, residual_objective

        report = ax.audit(
            residual_objective,
            list(cases())[:6],
            backend="jax",
            jit=True,
            dtype="float32",
        )
        self.assertEqual(report.formal.status, "PROVED")
        self.assertEqual(report.numerical.status, "PASSED")
        self.assertEqual(report.executions[0].dtype, "float32")
        self.assertTrue(report.executions[0].devices)
        f = ax.jit(mapmaker, d, P, W, forall=(m,), verify=True)
        a = np.ones((3, 1))
        self.assertEqual(f.audit([(a, a, np.eye(3))]).numerical.status, "PASSED")
        self.assertEqual(
            f.audit([(a, 0 * a, np.eye(3))]).numerical.status, "OUT_OF_DOMAIN"
        )

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_matrix_free(self):
        import numpy as np

        from examples.jax_normal import apply_normal

        kernel = ax.jit(apply_normal, P, W, m, verify=True)
        args = (
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.diag([1.0, 2.0, 3.0]),
            np.array([[1.0], [2.0]]),
        )
        np.testing.assert_allclose(kernel(*args), [[10], [13]])
        self.assertEqual(kernel.audit([args]).numerical.status, "PASSED")

    def test_audit_detects_loss_of_precision(self):
        import numpy as np

        with patch(
            "axiom.tools.compilation.check_tasks",
            return_value=ax.Report("PROVED", "", ""),
        ):
            f = ax.jit(dot, dtype="float32", verify=True)
            report = f.audit([(np.array([1.0 + 2**-30]),)], rtol=0)
        self.assertEqual(report.numerical.status, "FAILED")
        self.assertGreater(report.numerical.absolute_error, 0)
