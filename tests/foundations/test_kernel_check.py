"""The check of a compiled kernel must accept right kernels and no wrong ones.

The reader is compared with the exact value of the program that was compiled, on
random programs. Kernels that are wrong at some input, also only because one
operation is undefined there, must never be PROVED.
"""
# ruff: noqa: F821  "n" names a size.

import os
import random
import unittest
from collections import Counter
from importlib.util import find_spec
from unittest.mock import patch

import axiom as ax
import axiom.numpy as anp
from axiom import numerical
from axiom.backends.exact import DomainError, evaluate
from axiom.core import shape_of
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from axiom.tools import kernel_check

from . import kernel_claims
from .random_programs import INPUTS, Generator, programs
from .test_random_programs import BROKEN_KERNELS, change, defined, read

HAS_JAX = find_spec("numpy") is not None and find_spec("jax") is not None
HAS_LEAN = os.environ.get("AXIOM_LEAN") == "1"
UNDEFINED = "undefined"


@ax.spec
def itself(x: ax.Real):
    return x


@ax.implements(itself)
def identity(x):
    return x


def is_nonzero(x):
    return x != 0


def is_positive(x):
    return x > 0


def is_negative(x):
    return x < 0


@ax.implements(itself, requires=is_nonzero)
def nonzero_identity(x):
    return x


@ax.implements(itself, requires=is_positive)
def positive_identity(x):
    return x


@ax.implements(itself, requires=is_negative)
def negative_identity(x):
    return x


@ax.spec
def total(x: ax.Vector["n"]):
    return anp.sum(x)


@ax.implements(total)
def add_up(x):
    return anp.sum(x)


@ax.spec
def step_spec(x: ax.Vector["n"]):
    return anp.where(x < 0, 0, 1)


@ax.implements(step_spec)
def step(x):
    return anp.where(x < 0, 0, 1)


@ax.spec
def difference_spec(a: ax.Real, b: ax.Real):
    return a - b


@ax.implements(difference_spec)
def difference(a, b):
    return a - b


def check(claim, kernel=None, **options):
    """Check this JAX function in place of the one Axiom compiles."""
    if kernel is None:
        return kernel_check.check_kernel(claim, **options)
    with patch.object(kernel_check, "jit", lambda *_, **__: kernel):
        return kernel_check.check_kernel(claim, **options)


def reader_mismatches(seed, count):
    """Kernels whose program, as read, differs from the one compiled."""
    import jax

    from axiom.backends import jax_program
    from axiom.tools import jaxpr_reader

    sizes, policy = {"n": 3, "m": 2}, numerical.ScalarPolicy("float32")
    shapes = [tuple(sizes[d] for d in shape_of(v.sort)) for v in INPUTS]
    signature = [jax.ShapeDtypeStruct(shape, "float32") for shape in shapes]
    found, checked = [], Counter()

    def value(program, point):
        if not defined(program, point):
            return UNDEFINED
        try:
            return evaluate(program.body, point)
        except DomainError:
            return UNDEFINED

    for source in programs(seed, count):
        program = read(source, capture)
        if program is None:
            continue

        def kernel(*args, program=program):
            plan = numerical.lower(program, policy, n=3, lengths={"m": 2})
            return jax_program.run(plan, args, check=False)

        try:
            jaxpr = jax.make_jaxpr(kernel)(*signature)
        except ValueError:
            continue
        try:
            again = jaxpr_reader.read(jaxpr, INPUTS, sizes, "float32")
        except jaxpr_reader.Unsupported:
            checked["refused"] += 1
            continue
        checked["read"] += 1
        generator = Generator(random.Random(source))
        for _ in range(4):
            point = dict(zip(INPUTS, generator.point(3, 2), strict=True))
            want, got = value(program, point), value(again, point)
            checked["undefined" if want == UNDEFINED else "compared"] += 1
            if want != got:
                found.append((source, point, want, got))
    return found, checked


@unittest.skipUnless(HAS_JAX, "requires JAX")
class Reader(unittest.TestCase):
    def test_reads_what_was_compiled(self):
        found, checked = reader_mismatches("reader", 250)
        self.assertEqual(found, [])
        self.assertGreater(checked["compared"], 300)
        self.assertGreater(checked["undefined"], 10)

    def test_another_primitive_of_the_same_name(self):
        from jax.extend.core import Primitive

        # The rule for JAX's stop_gradient would read this as x.
        other = Primitive("stop_gradient")
        other.def_impl(lambda x: x + 1)
        other.def_abstract_eval(lambda x: x)
        from jax.interpreters import mlir

        mlir.register_lowering(other, mlir.lower_fun(lambda x: (x + 1,)))
        found = check(identity, lambda x: other.bind(x))
        self.assertEqual(found.status, "UNSUPPORTED")
        self.assertIn("not JAX's own", found.reason)

    def test_every_rule_names_a_primitive_of_jax(self):
        from jax import lax
        from jax.extend.core import primitives

        from axiom.tools import jaxpr_reader as reader

        for name in (
            *reader._CALLS,
            *reader._ENTRYWISE,
            *reader._COMPARISONS,
            *reader._CONNECTIVES,
            *reader._REDUCTIONS,
        ):
            # Older versions of JAX, such as 0.10, do not have it.
            if name == "log2":
                continue
            with self.subTest(name):
                self.assertTrue(any(hasattr(m, f"{name}_p") for m in (primitives, lax)))

    def test_axes(self):
        """Transposes, broadcasts and reductions agree with JAX at every shape,
        square ones and single rows included."""
        import jax
        import jax.numpy as jnp
        import numpy as np

        from axiom.tools import jaxpr_reader

        self.enterContext(jax.enable_x64(True))
        inputs = INPUTS[3], INPUTS[0], INPUTS[2], INPUTS[4]
        kernels = (
            lambda A, x, u, c: A.T.T,
            lambda A, x, u, c: A.T - c,
            lambda A, x, u, c: (A.T + A.T * c).T,
            lambda A, x, u, c: x @ A.T,
            lambda A, x, u, c: u @ A,
            lambda A, x, u, c: A @ A.T,
            lambda A, x, u, c: jnp.einsum("ij,kj->ki", A, A),
            lambda A, x, u, c: jnp.einsum("ij,ik->kj", A, A),
            lambda A, x, u, c: jnp.einsum("i,ij,j->", u, A, x),
            lambda A, x, u, c: jnp.sum(A.T, axis=0),
            lambda A, x, u, c: jnp.max(A.T, axis=1),
            lambda A, x, u, c: jnp.min(A),
            lambda A, x, u, c: jnp.cumsum(A.T, axis=0).T,
            lambda A, x, u, c: jnp.cumprod(A, axis=1),
            lambda A, x, u, c: jnp.squeeze(jnp.sum(A, axis=1, keepdims=True), 1),
            lambda A, x, u, c: jnp.full_like(A, c),
            lambda A, x, u, c: jnp.prod(jnp.broadcast_to(c, x.shape)),
            lambda A, x, u, c: jnp.sum(jnp.broadcast_to(x, A.shape), axis=0),
            lambda A, x, u, c: jnp.sum(jnp.broadcast_to(x, A.shape), axis=1),
            lambda A, x, u, c: jnp.where(A.T > 0, A.T, c),
            lambda A, x, u, c: jnp.where(jnp.all(A > c), x, 2 * x),
            lambda A, x, u, c: jnp.where(~((x > c) & (x != 1)) | (x <= -1), x, 0),
            lambda A, x, u, c: jax.lax.clamp(-1.0, x, 1.0),
            lambda A, x, u, c: jax.lax.rem(x, -2.0),
            lambda A, x, u, c: jax.lax.round(x),
            lambda A, x, u, c: jax.vmap(jnp.sum, in_axes=1)(A),
            lambda A, x, u, c: jax.grad(lambda x: jnp.sum((A @ x - u) ** 2))(x),
        )
        generator, checked = Generator(random.Random(1)), 0
        for m, n in ((2, 3), (3, 3), (1, 3), (3, 1), (1, 1)):
            sizes = {"m": m, "n": n}
            shapes = [tuple(sizes[d] for d in shape_of(v.sort)) for v in inputs]
            signature = [jax.ShapeDtypeStruct(s, "float64") for s in shapes]
            for k, kernel in enumerate(kernels):
                try:
                    program = jaxpr_reader.read(
                        jax.make_jaxpr(kernel)(*signature), inputs, sizes, "float64"
                    )
                except jaxpr_reader.Unsupported:
                    # An axis of size 1 or two equal sizes can be ambiguous.
                    self.assertNotEqual((m, n), (2, 3), k)
                    continue
                for _ in range(3):
                    x, _y, u, A, c, _d = generator.point(n, m)
                    point = dict(zip(inputs, (A, x, u, c), strict=True))
                    args = [
                        np.array(value, dtype=float).reshape(shape)
                        for value, shape in zip((A, x, u, c), shapes, strict=True)
                    ]
                    got = np.array(evaluate(program.body, point), dtype=float)
                    np.testing.assert_allclose(got, kernel(*args), 1e-12, 1e-12)
                    checked += 1
        self.assertGreater(checked, 300)

    def test_mistakes_in_compiling_are_seen(self):
        for name in ("operands of - swapped", "other axis", "running sum reduced"):
            with self.subTest(name), BROKEN_KERNELS[name]():
                self.assertTrue(reader_mismatches(name, 60)[0])

    def test_unknown_parts_are_refused(self):
        import jax
        import jax.numpy as jnp
        from jax import lax

        entry = {
            "an unknown function": lax.erf,
            "a random number": lambda x: x + jax.random.uniform(jax.random.key(0)),
            "infinity": lambda x: jnp.minimum(x, jnp.inf),
            "an integer": lambda x: x.astype("int32").astype("float32"),
            "less precision": lambda x: x.astype("float16").astype("float32"),
            "rounded precision": lambda x: lax.reduce_precision(x, 5, 10),
            "rounding halves to even": jnp.round,
            "a branch": lambda x: lax.cond(x > 0, lambda: x, lambda: x),
            "two results": lambda x: (x, x),
            "a tuple": lambda x: (x,),
            "a dictionary": lambda x: {"answer": x},
            # No entry satisfies the condition, so this is x + 1.
            "no entries": lambda x: jnp.where(
                jnp.any(jnp.broadcast_to(x * x >= 0, (0,))), x, x + 1
            ),
        }
        for name, kernel in entry.items():
            with self.subTest(name):
                self.assertEqual(check(identity, kernel).status, "UNSUPPORTED")
        array = {
            "an index": lambda x: x[0],
            "a slice past the end": lambda x: jnp.sum(lax.dynamic_slice(x, (2,), (3,))),
            "a promise": lambda x: jnp.sum(
                x.at[jnp.array([0, 0])].get(unique_indices=True)
            ),
            "a captured array": lambda x: jnp.sum(x * jnp.arange(3.0)),
            "a loop": lambda x: lax.fori_loop(0, 3, lambda i, s: s + x[i], 0.0),
            "moved entries": lambda x: jnp.sum(x[::-1]),
            "a sum in reverse": lambda x: jnp.sum(lax.cumsum(x, reverse=True)),
        }
        for name, kernel in array.items():
            with self.subTest(name):
                found = check(add_up, kernel, sizes={"n": 3})
                self.assertEqual(found.status, "UNSUPPORTED")


@unittest.skipUnless(HAS_JAX, "requires JAX")
class Executable(unittest.TestCase):
    def setUp(self):
        # What runs does not depend on Lean's answer.
        report = ax.Report("UNKNOWN", "", "")
        self.enterContext(
            patch.object(kernel_check, "run_lean", lambda *_, **__: report)
        )

    def test_runs_only_what_was_traced(self):
        import jax.numpy as jnp

        traced = []

        def kernel(x):
            traced.append(x)
            return jnp.sum(x)

        found = check(add_up, kernel, sizes={"n": 3})
        x = jnp.array([1.0, 2.0, 4.0], dtype="float32")
        self.assertEqual(found(x), 7)
        self.assertEqual(len(traced), 1)
        self.assertEqual((found.sizes, found.dtype), ((("n", 3),), "float32"))
        for wrong in ((x, x), (x[:2],), (x.astype("int32"),), (1.0,)):
            with self.assertRaises(TypeError):
                found(*wrong)

    def test_arguments_keep_their_order(self):
        import jax.numpy as jnp

        found = check(difference)
        a, b = jnp.float32(7), jnp.float32(2)
        self.assertEqual((found(a, b), found(b, a)), (5, -5))

    def test_sizes(self):
        for sizes in ({}, {"m": 3}, {"n": 0}, {"n": 2.0}, {"n": 2, "m": 2}):
            with self.assertRaises(ValueError):
                check(add_up, sizes=sizes)


@unittest.skipUnless(HAS_JAX and HAS_LEAN, "set AXIOM_LEAN=1")
class Proofs(unittest.TestCase):
    def status(self, *args, **options):
        found = check(*args, **options)
        return found.status, found.reason

    def test_ordinary_kernels(self):
        claims, sizes = kernel_claims.SCOPE, kernel_claims.SIZES
        cases = {
            "variance": ("n",),
            "gaussian": ("n",),
            "gradient": ("n", "m"),
            "softmax": ("n",),
        }
        for name, names in cases.items():
            with self.subTest(name):
                status = self.status(claims[name], sizes={k: sizes[k] for k in names})
                self.assertEqual(status, ("PROVED", ""))

    def test_rounded_constant(self):
        import jax

        tenth, sizes = kernel_claims.SCOPE["tenth"], {"n": 2000}
        with jax.enable_x64(True):
            for dtype, status in (("float32", "UNKNOWN"), ("float64", "PROVED")):
                found = check(tenth, dtype=dtype, sizes=sizes)
                self.assertEqual(found.status, status)

    def test_the_theorem_says_what_is_claimed(self):
        # Written by hand, so a weaker theorem of that name does not fit.
        found = check(add_up, sizes={"n": 5})
        self.assertEqual(found.status, "PROVED")
        statement = """
theorem expected (n : ℕ) (x : Fin n → ℝ) (size : n = 5) :
    Kernel.defined n x ∧ Kernel.result n x = P1.result n x ∧
      P1.result n x = ∑ i, x i := by
  have h := kernelCorrect n x trivial size
  exact ⟨h.1, h.2, rfl⟩
#print axioms expected
"""
        proof = run_lean(found.report.source + statement, "expected")
        self.assertEqual(proof.status, "PROVED", proof.diagnostics)

    def test_equal_sizes(self):
        residual = kernel_claims.SCOPE["residual"]
        self.assertEqual(self.status(residual, sizes={"n": 7, "m": 7}), ("PROVED", ""))


class _Wrong(unittest.TestCase):
    def refused(self, *args, **options):
        found = check(*args, **options)
        # Not because the claim itself failed, or the statement has an error.
        self.assertEqual(found.status, "UNKNOWN", found.reason)
        self.assertIn("the kernel equals", found.reason)
        for mistake in ("unexpected token", "nknown identifier", "nknown constant"):
            self.assertNotIn(mistake, found.report.diagnostics)


@unittest.skipUnless(HAS_JAX and HAS_LEAN, "set AXIOM_LEAN=1")
class BrokenCompiler(_Wrong):
    def test_mistakes(self):
        claims, n = kernel_claims.SCOPE, {"n": 2000}
        wrong_length = change("literal", literal=lambda v: 1999.0 if v == 2000 else v)
        cases = {
            "< compiled as <=": (step, n, None),
            "operands of - swapped": (difference, {}, None),
            "square dropped": (claims["rms"], n, None),
            "running sum reduced": (claims["scaled_running_sum"], n, None),
            "constant changed": (claims["relu"], n, None),
            "wrong length": (claims["variance"], n, wrong_length),
        }
        for name, (claim, sizes, broken) in cases.items():
            with self.subTest(name), broken or BROKEN_KERNELS[name]():
                self.refused(claim, sizes=sizes)


@unittest.skipUnless(HAS_JAX and HAS_LEAN, "set AXIOM_LEAN=1")
class UndefinedOperations(_Wrong):
    def test_kernels_with_the_right_value_elsewhere(self):
        import jax.numpy as jnp

        cases = {
            "an unused quotient": lambda x: (1 / x, x)[1],
            "a quotient that is not selected": lambda x: jnp.where(
                x == 0, x, x / x * x
            ),
            "a quotient that cancels": lambda x: x + (1 / x - 1 / x),
            "a negative power": lambda x: x**-1 * x * x,
            "a square root": lambda x: jnp.where(x < 0, x, jnp.sqrt(x) ** 2),
        }
        for name, kernel in cases.items():
            with self.subTest(name):
                self.refused(identity, kernel)

    def test_guards(self):
        def cancels(x):
            return x + (1 / x - 1 / x)

        self.assertEqual(check(nonzero_identity, cancels).status, "PROVED")
        self.assertEqual(check(positive_identity, abs).status, "PROVED")
        self.refused(negative_identity, abs)

    def test_right_kernels_written_differently(self):
        cases = {
            "an unused quotient": lambda x: (x / 2, x)[1],
            "an unused product": lambda x: (x * x, x)[1],
            "terms that cancel": lambda x: x + (x - x),
        }
        for name, kernel in cases.items():
            with self.subTest(name):
                self.assertEqual(check(identity, kernel).status, "PROVED")

    def test_wrong_at_one_size_only(self):
        import jax.numpy as jnp

        # Right for 3 entries, so it must be proved there and nowhere else.
        def kernel(x):
            return jnp.sum(x) * (x.shape[0] / 3)

        self.assertEqual(check(add_up, kernel, sizes={"n": 3}).status, "PROVED")
        self.refused(add_up, kernel, sizes={"n": 6})


if __name__ == "__main__":
    unittest.main()
