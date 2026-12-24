"""Scalar lowering is independent of JAX. Kernel tests use the optional extra."""

import unittest
from fractions import Fraction
from importlib.util import find_spec

from axiom.backends.jax_program import build
from axiom.core import REAL, Binary, Constant, Quantifier, Var, Vector
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.numerical import ScalarPolicy, lower
from axiom.program import Program
from axiom.transforms import simplify


class Lowering(unittest.TestCase):
    def test_strict_slots(self):
        def f(x):
            _ignored = 1 / x
            y = x * x
            return y + y

        p = lower(capture(f, (Var("x", REAL),)), ScalarPolicy())
        self.assertEqual(
            [i.op for i in p.instructions], ["literal", "div", "mul", "add"]
        )
        self.assertEqual(p.instructions[-1].args, (3, 3))
        self.assertEqual(p.output, 4)

    def test_unsupported(self):
        x = Var("x", REAL)
        v = Var("v", Vector(2))
        with self.assertRaises(ValueError):
            ScalarPolicy("float16")
        self.assertEqual(lower(Program((v,), v), ScalarPolicy()).shapes, ((2,),))
        with self.assertRaises(TypeError):
            lower(
                Program((), Quantifier("forall", x, Binary("eq", x, x))), ScalarPolicy()
            )
        for k in (10**100, Fraction(1, 10**50)):
            with self.assertRaises((ValueError, OverflowError)):
                lower(Program((), Constant(k)), ScalarPolicy())


@unittest.skipIf(find_spec("jax") is not None, "requires environment without JAX")
class OptionalImport(unittest.TestCase):
    def test_missing_extra(self):
        with self.assertRaisesRegex(ImportError, "extra"):
            build(lower(Program((), Constant(1)), ScalarPolicy()))


@unittest.skipUnless(find_spec("jax"), "optional JAX backend")
class Kernels(unittest.TestCase):
    def setUp(self):
        import jax.numpy as jnp

        self.jnp = jnp
        self.x = Var("x", REAL)
        self.y = Var("y", REAL)

    def test_unchecked_kernels_carry_no_validity_flag(self):
        import jax

        from axiom.backends.jax_program import run

        from .claims import function

        for body in (
            "lax.fori_loop(0, len(x), lambda i, s: s + x[i], c)",
            "ax.vmap(lambda v: v * v)(x)",
            "lax.while_loop(lambda s: s < d, lambda s: s + 1, c)",
            "lax.cond(c < d, lambda: c, lambda: d)",
        ):
            with self.subTest(body):
                inputs = (Var("x", Vector("n")), Var("c", REAL), Var("d", REAL))
                program = from_source(function("kernel", body, inputs), inputs)
                plan = lower(program, ScalarPolicy(), n=3)
                args = [jax.ShapeDtypeStruct(s, "float32") for s in plan.shapes]
                texts = [
                    str(
                        jax.make_jaxpr(lambda *a, c=c, p=plan: run(p, a, check=c))(
                            *args
                        )
                    )
                    for c in (False, True)
                ]
                self.assertNotIn("True:bool", texts[0])
                self.assertNotIn(" and ", texts[0])
                self.assertIn("bool", texts[1])

    def kernels(self, p, policy=None):
        plan = lower(p, policy or ScalarPolicy())
        for jit in (False, True):
            yield build(plan, jit=jit)

    def test_two_inputs(self):
        calls = []

        def f(a, b):
            calls.append(1)
            return -((a - b) ** 2) + 3 / b

        p = capture(f, (self.x, self.y))
        f32 = self.jnp.float32
        for kernel in self.kernels(p):
            for a, b in ((2, 1), (-2, 2), (0, -4)):
                valid, value = kernel(f32(a), f32(b))
                self.assertTrue(valid)
                self.assertEqual(float(value), -((a - b) ** 2) + 3 / b)
            self.assertFalse(kernel(f32(1), f32(0))[0])
        self.assertEqual(calls, [1])

    def test_guard_survives_simplification(self):
        p = capture(lambda x: x / x, (self.x,))
        simplified = Program(p.inputs, simplify(p.body))
        for program in (p, simplified):
            for kernel in self.kernels(program):
                for arg in (0, -0.0, float("inf"), float("nan"), 1e-40):
                    self.assertFalse(kernel(self.jnp.float32(arg))[0])
                valid, value = kernel(self.jnp.float32(-2))
                self.assertTrue(valid)
                self.assertEqual(float(value), 1)

    def test_discarded_operations(self):
        def discard(x):
            _unused = x * x
            return 1

        for kernel in self.kernels(capture(discard, (self.x,))):
            for arg in (1e30, 1e-30):
                self.assertFalse(kernel(self.jnp.float32(arg))[0])
            self.assertTrue(kernel(self.jnp.float32(0))[0])

    def test_underflow_vs_exact_cancellation(self):
        f32 = self.jnp.float32
        smallest = f32(2**-126)
        adjacent = f32(2**-126 + 2**-149)
        for kernel in self.kernels(capture(lambda x, y: x - y, (self.x, self.y))):
            self.assertTrue(kernel(smallest, smallest)[0])
            self.assertFalse(kernel(adjacent, smallest)[0])
        for fn in (lambda x: x**2, lambda x: x / 4):
            for kernel in self.kernels(capture(fn, (self.x,))):
                self.assertFalse(kernel(smallest)[0])
                self.assertTrue(kernel(f32(0))[0])

    def test_jax_transformations(self):
        import jax

        p = capture(lambda x: 1 / x, (self.x,))
        kernel = build(lower(p, ScalarPolicy()), jit=False)
        batch = jax.jit(jax.vmap(kernel))
        valid, values = batch(self.jnp.array([2, 0, -4], dtype=self.jnp.float32))
        self.assertEqual(valid.tolist(), [True, False, True])
        self.assertEqual(float(values[0]), 0.5)
        self.assertEqual(float(values[2]), -0.25)
        gradient = jax.grad(lambda x: kernel(x)[1])
        self.assertEqual(float(gradient(self.jnp.float32(2))), -0.25)

    def test_identity_and_predicate(self):
        for kernel in self.kernels(capture(lambda x: x < 2, (self.x,))):
            valid, value = kernel(self.jnp.float32(3))
            self.assertTrue(valid)
            self.assertFalse(value)
        for kernel in self.kernels(Program((self.x,), self.x)):
            self.assertEqual(float(kernel(self.jnp.float32(3))[1]), 3)
            for args in ((), (self.jnp.ones(2),), (self.jnp.int32(1),), (1.0,)):
                with self.assertRaises(TypeError):
                    kernel(*args)

    def test_x64_policy(self):
        import jax

        p = capture(lambda x: x + 1, (self.x,))
        policy = ScalarPolicy("float64")
        if not jax.config.x64_enabled:
            with self.assertRaisesRegex(ValueError, "X64"):
                build(lower(p, policy))
            return
        for kernel in self.kernels(p, policy):
            valid, value = kernel(self.jnp.float64(2**35))
            self.assertTrue(valid)
            self.assertEqual(float(value), 2**35 + 1)
            with self.assertRaises(TypeError):
                kernel(self.jnp.float32(1))
