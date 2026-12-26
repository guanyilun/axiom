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
from fractions import Fraction
from importlib.util import find_spec
from unittest.mock import patch

import axiom as ax
import axiom.numpy as anp
from axiom import lax, numerical
from axiom.backends.exact import DomainError, evaluate
from axiom.core import REAL, Var, Vector, shape_of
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


def some(x, c):
    return len(x) > 0


@ax.spec
def last_set_spec(x: ax.Vector["n"], c: ax.Real):
    return x.at[-1].set(c)


@ax.implements(last_set_spec, requires=some)
def last_set(x, c):
    return x.at[-1].set(2 * c - c)


@ax.spec
def last_spec(x: ax.Vector["n"], c: ax.Real):
    return x[-1]


@ax.implements(last_spec, requires=some)
def last(x, c):
    return x[-1]


@ax.spec
def row_sums_spec(A: ax.Matrix["n", "n"]):
    return anp.sum(A, axis=1)


@ax.implements(row_sums_spec)
def row_sums(A):
    return ax.vmap(anp.sum)(A)


@ax.spec
def scaled_rows_spec(A: ax.Matrix["n", "n"], w: ax.Vector["n"]):
    return ax.vmap(lambda a, k: a * k)(A, w)


@ax.implements(scaled_rows_spec)
def scaled_rows(A, w):
    return ax.vmap(lambda a, k: k * a)(A, w)


def all_nonzero(A, w):
    return anp.all(w != 0)


@ax.implements(scaled_rows_spec, requires=all_nonzero)
def scaled_rows_by_nonzero(A, w):
    return ax.vmap(lambda a, k: k * a)(A, w)


@ax.spec
def names_spec(x: ax.Vector["n"], r0: ax.Real, m0: ax.Vector["n"]):
    return anp.sum(x)


@ax.implements(names_spec)
def names(x, r0, m0):
    return anp.sum(x)


@ax.spec
def scaled_spec(x: ax.Vector["n"], c: ax.Real):
    return c * x


@ax.implements(scaled_spec)
def scaled(x, c):
    return lax.fori_loop(
        0, x.shape[0], lambda i, s: s.at[i].set(c * x[i]), anp.zeros_like(x)
    )


@ax.spec
def same_matrix_spec(A: ax.Matrix["m", "n"]):
    return A


@ax.implements(same_matrix_spec)
def same_matrix(A):
    return A


@ax.spec
def ten_spec(c: ax.Real):
    return 10


@ax.implements(ten_spec)
def ten(c):
    return lax.while_loop(lambda s: s < 10, lambda s: s + 1, 0)


@ax.spec
def tenfold_spec(x: ax.Vector["n"]):
    return 10 * x


@ax.implements(tenfold_spec)
def tenfold(x):
    def step(s):
        return s[0] + 1, s[1] + x

    return lax.while_loop(lambda s: s[0] < 10, step, (0, anp.zeros_like(x)))[1]


@ax.implements(tenfold_spec)
def ninefold(x):
    def step(s):
        return s[0] + 1, s[1] + x

    return lax.while_loop(lambda s: s[0] < 9, step, (0, anp.zeros_like(x)))[1]


def linear(s, x):
    return s[1] == s[0] * x


@ax.implements(row_sums_spec)
def sum_of_rows(A):
    def total(row):
        return lax.fori_loop(0, row.shape[0], lambda i, s: s + row[i], 0)

    return ax.vmap(total)(A)


def positive(x, c):
    return anp.all(x > 0)


@ax.implements(scaled_spec, requires=positive)
def unused_outputs(x, c):
    return c * x + lax.scan(lambda s, a: (s, 1 / a), 0, x)[0]


@ax.spec
def quotient_or_zero_spec(x: ax.Real):
    return lax.cond(x != 0, lambda: 1 / x, lambda: 0)


@ax.implements(quotient_or_zero_spec)
def quotient_or_zero(x):
    return lax.cond(x == 0, lambda: 0, lambda: 1 / x)


@ax.spec
def scaled_if_positive_spec(x: ax.Vector["n"], c: ax.Real):
    return lax.cond(c > 0, lambda: c * x, lambda: x)


@ax.implements(scaled_if_positive_spec)
def scaled_if_positive(x, c):
    return lax.cond(c > 0, lambda: x * c, lambda: x)


@ax.spec
def positive_entries_spec(x: ax.Vector["n"]):
    return anp.maximum(x, 0)


@ax.implements(positive_entries_spec)
def positive_entries(x):
    return ax.vmap(lambda a: lax.cond(a > 0, lambda: a, lambda: 0))(x)


@ax.spec
def chosen_rows_spec(A: ax.Matrix["n", "n"], w: ax.Vector["n"]):
    return ax.vmap(lambda a, k: a * anp.maximum(k, 0))(A, w)


@ax.implements(chosen_rows_spec)
def chosen_rows(A, w):
    return ax.vmap(lambda a, k: anp.where(k > 0, a * k, 0 * a))(A, w)


def steps(count, body, init):
    """A loop as Axiom compiles it: JAX's own fori_loop also counts in a state."""
    import jax
    import jax.numpy as jnp

    return jax.lax.scan(lambda s, k: (body(k, s), None), init, jnp.arange(count))[0]


def repeat(condition, body, *init):
    """A loop as Axiom compiles it, which carries its condition."""
    import jax

    def advance(states):
        after = body(*states[:-1])
        return *after, condition(*after)

    start = *init, condition(*init)
    return jax.lax.while_loop(lambda states: states[-1], advance, start)[:-1]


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

    def test_other_loops_are_refused(self):
        import jax.numpy as jnp
        from jax import lax

        def flagged(start, next_, step=lambda s, on: s + 1):
            def body(states):
                s, on = states
                after = step(s, on)
                return after, next_(s, after)

            return lambda c: lax.while_loop(lambda q: q[1], body, (c, start(c)))[0]

        def below(s, *_):
            return s < 10

        cases = {
            "starts with another": flagged(
                lambda s: s < 5, lambda s, after: after < 10
            ),
            "not one of its states": flagged(below, below),
            "step uses": flagged(
                below,
                lambda s, after: after < 10,
                lambda s, on: jnp.where(on, s + 1, 0),
            ),
            "not its last state": lambda c: lax.while_loop(
                lambda s: s < 10, lambda s: s + 1, c
            ),
        }
        for reason, kernel in cases.items():
            with self.subTest(reason):
                found = check(ten, kernel)
                self.assertEqual(found.status, "UNSUPPORTED")
                self.assertIn(reason, found.reason)

        def over(positions, **options):
            return lambda x: lax.scan(
                lambda s, k: (s + x[k], None), 0.0, positions, **options
            )[0]

        three = jnp.arange(3)
        for kernel in (over(three - 1 + 1, reverse=True), over(three[::-1])):
            found = check(add_up, kernel, sizes={"n": 3})
            self.assertEqual(found.status, "UNSUPPORTED")

    def test_a_loop_of_one_step(self):
        import jax.numpy as jnp
        from jax import lax

        # The index is always 0, but the entries of the sum differ.
        def kernel(A):
            def body(_, k):
                index = lax.broadcast_in_dim(k, (2,), ())
                positions = lax.iota(jnp.int32, 2)
                different = positions + index if swapped else index + positions
                return None, different.astype(A.dtype)

            return A + lax.scan(body, None, lax.iota(jnp.int32, 1))[1]

        for swapped in (False, True):
            found = check(same_matrix, kernel, sizes={"m": 1, "n": 2})
            self.assertEqual(found.status, "UNSUPPORTED")
            self.assertIn("depends on a loop's index", found.reason)

    def test_loops_are_defined_where_their_operations_are(self):
        """Also where nothing uses a value, and without steps that do not run."""
        import jax
        import jax.numpy as jnp

        from axiom.tools import jaxpr_reader

        def up(s):
            return (s + 1,)

        def emitted(x, c):
            each = jax.lax.scan(lambda s, i: (s + x[i], 1 / x[i]), c, jnp.arange(2))
            return each[0]

        x, c = Var("x", Vector("n")), Var("c", REAL)
        # A kernel, and the values of c or x[1] where it is undefined.
        cases = {
            "the start": (lambda x, c: repeat(lambda s: s < 0, up, 0 / c), {0}),
            "the first condition": (
                lambda x, c: repeat(lambda s: 1 / s < 0, up, c),
                {0, -1, -2},
            ),
            "the next condition": (
                lambda x, c: repeat(lambda s: 1 / (s - 2) < 0, up, c),
                {-2, -1, 0, 1, 2},
            ),
            "a step": (
                lambda x, c: repeat(lambda s: s < 1, lambda s: (s + 1 + 0 / s,), c),
                {-2, -1, 0},
            ),
            "an output": (emitted, {0}),
        }
        shapes = [jax.ShapeDtypeStruct(shape, "float32") for shape in ((2,), ())]
        for name, (kernel, undefined) in cases.items():

            def unused(x, c, kernel=kernel):
                return (kernel(x, c), c)[1]

            program = jaxpr_reader.read(
                jax.make_jaxpr(unused)(*shapes), (x, c), {"n": 2}, "float32"
            )
            for value in range(-2, 4):
                point = {x: (Fraction(1), Fraction(value)), c: Fraction(value)}
                with self.subTest(name, value=value):
                    self.assertEqual(defined(program, point), value not in undefined)

    def test_branches_are_defined_where_the_selected_one_is(self):
        import jax
        import jax.numpy as jnp
        from jax import lax

        from axiom.tools import jaxpr_reader

        def sums(q):
            return 1 / q, 1 / (q - 1)

        c = Var("c", REAL)
        # A kernel, and the values of c where it is undefined.
        cases = {
            "the first": (
                lambda c: lax.cond(c > 0, lambda: 1 / (c - 1), lambda: 1.0),
                {1},
            ),
            "the second": (
                lambda c: lax.cond(c > 0, lambda: 1.0, lambda: 1 / (c + 1)),
                {-1},
            ),
            "not the other": (lambda c: lax.cond(c != 0, lambda: 1 / c, lambda: c), {}),
            "an operand": (
                lambda c: lax.cond(c > 0, lambda q: 1.0, lambda q: 2.0, 1 / c),
                {0},
            ),
            "the condition": (
                lambda c: lax.cond(1 / c > 0, lambda: 1.0, lambda: 2.0),
                {0},
            ),
            "unused inside": (
                lambda c: lax.cond(c > 0, lambda: (1 / (c - 2), c)[1], lambda: c),
                {2},
            ),
            "several results": (
                lambda c: lax.cond(c < 1, sums, lambda q: (q, q), c)[0],
                {0},
            ),
            "no results": (
                lambda c: lax.cond(c > 0, lambda: (1 / (c - 1), None)[1], lambda: None),
                {1},
            ),
            "every entry": (
                lambda c: jax.vmap(
                    lambda a: lax.cond(a > 0, lambda: 1 / (a - 1), lambda: a)
                )(jnp.broadcast_to(c, (2,)))[0],
                {1},
            ),
        }
        for name, (kernel, undefined) in cases.items():

            def unused(c, kernel=kernel):
                return (kernel(c), c)[1]

            jaxpr = jax.make_jaxpr(unused)(jax.ShapeDtypeStruct((), "float32"))
            program = jaxpr_reader.read(jaxpr, (c,), {}, "float32")
            for value in range(-2, 4):
                with self.subTest(name, value=value):
                    self.assertEqual(
                        defined(program, {c: Fraction(value)}), value not in undefined
                    )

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
        from jax import lax

        from axiom.tools import jaxpr_reader

        def rows(count, f):
            return jax.vmap(f)(jnp.arange(count))

        def row(A, i):
            return jax.lax.dynamic_slice(A, (i, 0), (1, A.shape[1]))[0]

        def column(A, j):
            return jax.lax.dynamic_slice(A, (0, j), (A.shape[0], 1))[:, 0]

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
            lambda A, x, u, c: x[-1] * A[0],
            lambda A, x, u, c: A.T[-1],
            lambda A, x, u, c: A[-1, 0],
            lambda A, x, u, c: x.at[-1].set(c),
            lambda A, x, u, c: A.at[0].set(x),
            lambda A, x, u, c: A.T.at[-1].set(c).T,
            lambda A, x, u, c: jnp.full_like(x, c).at[0].set(1),
            lambda A, x, u, c: jnp.broadcast_to(x, A.shape).at[0].set(2 * x),
            lambda A, x, u, c: rows(A.shape[0], lambda i: row(A, i)),
            lambda A, x, u, c: rows(A.shape[0], lambda i: jnp.sum(x * row(A, i))),
            lambda A, x, u, c: rows(x.shape[0], lambda j: column(A, j)),
            lambda A, x, u, c: rows(x.shape[0], lambda j: column(A, j)).T,
            lambda A, x, u, c: rows(x.shape[0], lambda j: jnp.cumsum(column(A, j))),
            lambda A, x, u, c: A - u[:, None],
            lambda A, x, u, c: A.T * u,
            lambda A, x, u, c: x[:, None] - u,
            lambda A, x, u, c: A - jnp.max(A, axis=1, keepdims=True),
            lambda A, x, u, c: jnp.broadcast_to(u, A.T.shape),
            lambda A, x, u, c: jnp.broadcast_to(x[:, None], A.T.shape),
            lambda A, x, u, c: steps(x.shape[0], lambda i, s: s + x[i], c),
            lambda A, x, u, c: steps(x.shape[0], lambda i, s: s + i * x[i], c),
            lambda A, x, u, c: steps(
                x.shape[0], lambda i, s: s.at[i].set(s[0] + c * x[i]), x
            ),
            lambda A, x, u, c: steps(
                x.shape[0], lambda i, s: s.T.at[i].set(u * x[i]).T, A
            ),
            lambda A, x, u, c: steps(x.shape[0], lambda i, s: s + A[:, i], u),
            lambda A, x, u, c: steps(u.shape[0], lambda i, s: (s[1], s[0]), (x, 2 * x))[
                0
            ],
            lambda A, x, u, c: steps(
                u.shape[0], lambda i, s: (s[1], s[0] + u[i]), (c, 1.0)
            )[1],
            lambda A, x, u, c: steps(
                u.shape[0],
                lambda i, s: steps(x.shape[0], lambda j, t: t + A[i, j] * s, s) / 2,
                c,
            ),
            lambda A, x, u, c: jax.lax.scan(
                lambda s, k: (s + x[k], 2 * s), c, jnp.arange(x.shape[0])
            )[1],
            lambda A, x, u, c: jax.lax.scan(
                lambda s, k: (None, A[k] * u[k]), None, jnp.arange(u.shape[0])
            )[1],
            lambda A, x, u, c: repeat(lambda s: s * s < 9, lambda s: (s + 2,), c)[0],
            lambda A, x, u, c: repeat(
                lambda s, t: s + 2 * t < 20, lambda s, t: (t + 1, s + 2), c, c + 1
            )[0],
            lambda A, x, u, c: repeat(
                lambda s, t: s < t, lambda s, t: (t, s), c, c + 1
            )[0],
            lambda A, x, u, c: repeat(
                lambda s, t: s < 2, lambda s, t: (s + 1,) * 2, c, c + 1
            )[0],
            lambda A, x, u, c: repeat(
                lambda s, t: s < t, lambda s, t: (s + 1, t), c, c + 2
            )[0],
            lambda A, x, u, c: lax.cond(c > 0, lambda: x, lambda: 2 * x),
            lambda A, x, u, c: lax.cond(c > 0, lambda: A.T, lambda: A.T * c),
            lambda A, x, u, c: lax.cond(c > 0, lambda: x, lambda: 0 * x + c),
            lambda A, x, u, c: jnp.where(
                lax.cond(c > 0, lambda: (A > 0).T, lambda: (A < 0).T).T, A, 0
            ),
            lambda A, x, u, c: lax.cond(
                c > 0, lambda: jnp.broadcast_to(c, x.shape), lambda: x
            ),
            lambda A, x, u, c: lax.cond(
                c > 0, lambda: A, lambda: jnp.broadcast_to(x, A.shape)
            ),
            lambda A, x, u, c: lax.cond(
                jnp.all(x > c), lambda q: (q, x @ x), lambda q: (q * q, q), c
            )[1],
            lambda A, x, u, c: lax.cond(
                lax.cond(c > 0, lambda: x[0] > 0, lambda: x[0] <= 1),
                lambda: lax.cond(c > 1, lambda: x[0], lambda: c),
                lambda: x[-1],
            ),
            lambda A, x, u, c: jax.vmap(
                lambda a: lax.cond(a > c, lambda: a * c, lambda: a - 1)
            )(x),
            lambda A, x, u, c: jax.vmap(
                lambda r, w: lax.cond(w > c, lambda: r * w, lambda: r - 1)
            )(A, u),
            lambda A, x, u, c: steps(
                x.shape[0],
                lambda i, s: lax.cond(x[i] > s, lambda: x[i], lambda: s + 1),
                c,
            ),
            lambda A, x, u, c: lax.cond(
                c > 0,
                lambda: steps(x.shape[0], lambda i, s: s + x[i], c),
                lambda: repeat(lambda s: s < 3, lambda s: (s + 2,), c)[0],
            ),
            lambda A, x, u, c: jnp.where((x > c).astype("int32") == 0, x, 1),
            lambda A, x, u, c: jnp.where(1 == (x > c).astype("int64"), x, 1),
            lambda A, x, u, c: x * (x > c).astype("int32").astype(x.dtype),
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
                    want = kernel(*map(jnp.array, args))
                    self.assertEqual(got.shape, want.shape)
                    np.testing.assert_allclose(got, want, 1e-12, 1e-12)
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
            "one of three branches": lambda x: lax.switch(
                (x > 0).astype("int32"), [lambda: x] * 3
            ),
            "three cases": lambda x: lax.select_n_p.bind(
                (x > 0).astype("int32"), x, x, x
            ),
            "a branch by a sum": lambda x: lax.cond(
                (x > 0).astype("int32") + 1 == 1, lambda: x, lambda: x
            ),
            "a condition as 2": lambda x: jnp.where((x > 0).astype("int32") == 2, 1, x),
            "a condition as a result": lambda x: (x > 0).astype("int32"),
            "a branch that returns an integer": lambda x: (
                x + lax.cond(x > 0, lambda: 1, lambda: 1)
            ),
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

    def test_other_positions_are_refused(self):
        import jax
        import jax.numpy as jnp
        from jax import lax

        def windows(x, starts):
            """The sum of one entry from each start, which JAX moves into range."""
            return jnp.sum(jax.vmap(lambda i: lax.dynamic_slice(x, (i,), (1,)))(starts))

        top = 2**31 - 1
        cases = {
            "a position out of range": lambda x: jnp.sum(x.at[3].set(0.0)),
            "scatter-add": lambda x: jnp.sum(x.at[0].add(1.0)),
            "argmax": lambda x: x[jnp.argmax(x)],
            "a part of an axis": lambda x: jnp.sum(x[1:]),
            "a slice with steps": lambda x: jnp.sum(x[::2]),
            # The last window, the only one, and the first one repeated.
            "all rows in order": lambda x: windows(x, jnp.arange(3) + 1),
            "gather of other": lambda x: windows(x, jnp.arange(1)),
            "than all rows": lambda x: windows(x, jnp.zeros(3, "int32")),
            # The entries on the diagonal of a square matrix.
            "gather of other than rows": lambda x: jnp.sum(
                jax.vmap(lambda i: lax.dynamic_slice(x * x[:, None], (i, i), (1, 1)))(
                    jnp.arange(3)
                )
            ),
            # The positions wrap around to 0, 1 and 2.
            "may not hold": lambda x: windows(x, jnp.arange(3) + top + top + 2),
        }
        for reason, kernel in cases.items():
            with self.subTest(reason):
                found = check(add_up, kernel, sizes={"n": 3})
                self.assertEqual(found.status, "UNSUPPORTED")
                self.assertIn(reason, found.reason)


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
            "first_twice": ("n", "m"),
            "rows": ("n", "m"),
            "loop_sum": ("n",),
            "branch": (),
        }
        for name, names in cases.items():
            with self.subTest(name):
                status = self.status(claims[name], sizes={k: sizes[k] for k in names})
                self.assertEqual(status, ("PROVED", ""))

    def test_positions_and_rows(self):
        for n in (1, 2, 3, 2000):
            for claim in (last, last_set, row_sums, scaled_rows):
                with self.subTest(claim.__name__, n=n):
                    self.assertEqual(self.status(claim, sizes={"n": n}), ("PROVED", ""))

    def test_loops(self):
        for claim, sizes in (
            (scaled, {"n": 1}),
            (scaled, {"n": 2000}),
            (ten, {}),
            (sum_of_rows, {"n": 3}),
            (unused_outputs, {"n": 3}),
        ):
            with self.subTest(claim.__name__, sizes=sizes):
                self.assertEqual(self.status(claim, sizes=sizes), ("PROVED", ""))

    def test_arrays_in_a_loop_with_a_condition(self):
        options = {"sizes": {"n": 3}, "invariant": linear}
        self.assertEqual(self.status(tenfold, **options), ("PROVED", ""))
        self.assertEqual(check(tenfold, ax.jit(ninefold), **options).status, "UNKNOWN")

    def test_branches(self):
        for claim, sizes in (
            (quotient_or_zero, {}),
            (scaled_if_positive, {"n": 2000}),
            (positive_entries, {"n": 3}),
            (chosen_rows, {"n": 3}),
        ):
            with self.subTest(claim.__name__):
                self.assertEqual(self.status(claim, sizes=sizes), ("PROVED", ""))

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
            "branches swapped": (claims["branch"], {}, None),
            "index shifted": (claims["first_twice"], {**n, "m": 300}, None),
        }
        for name, (claim, sizes, broken) in cases.items():
            with self.subTest(name), broken or BROKEN_KERNELS[name]():
                self.refused(claim, sizes=sizes)


@unittest.skipUnless(HAS_JAX and HAS_LEAN, "set AXIOM_LEAN=1")
class WrongPositions(_Wrong):
    def test_entries(self):
        cases = {
            "the first entry": (last, lambda x, c: x[0]),
            "the entry before": (last, lambda x, c: x[-2]),
            "another entry set": (last_set, lambda x, c: x.at[0].set(c)),
            "two entries set": (last_set, lambda x, c: x.at[0].set(c).at[-1].set(c)),
            "nothing set": (last_set, lambda x, c: x),
        }
        for name, (claim, kernel) in cases.items():
            with self.subTest(name):
                self.refused(claim, kernel, sizes={"n": 3})

    def test_rows(self):
        import jax.numpy as jnp

        cases = {
            "columns summed": (row_sums, lambda A: jnp.sum(A, axis=0)),
            "columns scaled": (scaled_rows, lambda A, w: A * w),
            "the transpose scaled": (scaled_rows, lambda A, w: A.T * w),
            "one row set": (scaled_rows, lambda A, w: A.at[0].set(A[0] * w[0])),
        }
        for name, (claim, kernel) in cases.items():
            with self.subTest(name):
                self.refused(claim, kernel, sizes={"n": 3})

    def test_inputs_named_like_the_readers_variables(self):
        import jax.numpy as jnp

        def kernel(x, r0, m0):
            return (jnp.sum(x), r0)[1]

        def rows(x, r0, m0):
            return jnp.sum((x[:, None] * m0)[0])

        for wrong in (kernel, rows):
            with self.subTest(wrong.__name__):
                self.refused(names, wrong, sizes={"n": 3})

    def test_right_kernels_written_differently(self):
        import jax.numpy as jnp

        cases = {
            "the only entry": (last, {"n": 1}, lambda x, c: x[0]),
            "columns of the transpose": (
                scaled_rows,
                {"n": 3},
                lambda A, w: (A.T * w).T,
            ),
            "a column of factors": (scaled_rows, {"n": 3}, lambda A, w: A * w[:, None]),
            "sums of columns": (row_sums, {"n": 3}, lambda A: jnp.sum(A.T, axis=0)),
        }
        for name, (claim, sizes, kernel) in cases.items():
            with self.subTest(name):
                self.assertEqual(check(claim, kernel, sizes=sizes).status, "PROVED")


@unittest.skipUnless(HAS_JAX and HAS_LEAN, "set AXIOM_LEAN=1")
class WrongLoops(_Wrong):
    def test_steps(self):
        import jax.numpy as jnp

        loop_sum = kernel_claims.SCOPE["loop_sum"]
        cases = {
            "another start": lambda x: steps(3, lambda i, s: s + x[i], 1.0),
            "one entry always": lambda x: steps(3, lambda i, s: s + x[0], 0.0),
            "the state dropped": lambda x: steps(3, lambda i, s: x[i], 0.0),
            "an undefined step": lambda x: steps(
                3, lambda i, s: (1 / x[i], s + x[i])[1], 0.0
            ),
            "undefined and unused": lambda x: (
                steps(3, lambda i, s: s / x[i], 0.0),
                steps(3, lambda i, s: s + x[i], 0.0),
            )[1],
        }
        for name, kernel in cases.items():
            with self.subTest(name):
                self.refused(loop_sum, kernel, sizes={"n": 3})
        with self.subTest("entries not scaled"):
            self.refused(
                scaled,
                lambda x, c: steps(3, lambda i, s: s.at[i].set(c), jnp.zeros_like(x)),
                sizes={"n": 3},
            )

    def test_conditions(self):
        import jax.numpy as jnp
        from jax import lax

        def up(s):
            return (s + 1,)

        def down(states):
            after = states[0] - 1
            return after, after < 2

        cases = {
            "one step more": (ten, lambda c: repeat(lambda s: s <= 10, up, 0 * c)[0]),
            "steps of 4": (
                ten,
                lambda c: repeat(lambda s: s < 10, lambda s: (s + 4,), 0 * c)[0],
            ),
            "never stops": (
                identity,
                lambda x: (repeat(lambda s: s < 10, lambda s: (s - 1,), 0 * x), x)[1],
            ),
            "never stops, and only its condition is used": (
                identity,
                lambda x: jnp.where(
                    lax.while_loop(
                        lambda q: q[1],
                        down,
                        (0 * x, 0 * x < 2),
                    )[1],
                    x + 1,
                    x,
                ),
            ),
            "an undefined condition": (
                identity,
                lambda x: (repeat(lambda s: 1 / (s - 9) < 1, up, 0 * x), x)[1],
            ),
            "an undefined step": (
                identity,
                lambda x: (
                    repeat(lambda s: s < 10, lambda s: (s + 1 + 0 / s,), 0 * x),
                    x,
                )[1],
            ),
        }

        for name, (claim, kernel) in cases.items():
            with self.subTest(name):
                self.refused(claim, kernel)


@unittest.skipUnless(HAS_JAX and HAS_LEAN, "set AXIOM_LEAN=1")
class WrongBranches(_Wrong):
    def test_branches(self):
        import jax
        import jax.numpy as jnp
        from jax import lax

        def rows(kernel):
            return lambda x: jax.vmap(kernel)(x)

        quotient, entries = quotient_or_zero, positive_entries
        cases = {
            "the other way around": (
                quotient,
                lambda x: lax.cond(x == 0, lambda: 1 / x, lambda: 0 * x),
            ),
            "another condition": (
                quotient,
                lambda x: lax.cond(x > 0, lambda: 1 / x, lambda: 0 * x),
            ),
            "another value in one branch": (
                quotient,
                lambda x: lax.cond(x != 0, lambda: 1 / x, lambda: 0 * x + 1),
            ),
            "both evaluated": (
                quotient,
                lambda x: lax.cond(x != 0, lambda q: q, lambda q: 0 * q, 1 / x),
            ),
            "undefined and unused": (
                identity,
                lambda x: lax.cond(x > 0, lambda: (1 / (x - 1), x)[1], lambda: x),
            ),
            "an undefined condition": (
                identity,
                lambda x: lax.cond(1 / x > 0, lambda: x, lambda: x),
            ),
            "another condition in every row": (
                entries,
                rows(lambda a: lax.cond(a > 1, lambda: a, lambda: 0 * a)),
            ),
            "the first condition for every row": (
                entries,
                lambda x: lax.cond(x[0] > 0, lambda: x, lambda: 0 * x),
            ),
            "undefined in some rows": (
                entries,
                rows(lambda a: lax.cond(a > 0, lambda: a * a / a, lambda: 0 * a)),
            ),
        }
        for name, (claim, kernel) in cases.items():
            with self.subTest(name):
                sizes = {"n": 3} if claim is entries else {}
                self.refused(claim, kernel, sizes=sizes)

        def otherwise(x):
            return lax.cond(x == 0, lambda: 0 * x, lambda: 1 / x)

        def selected(x):
            return jnp.where(x > 0, x, 0)

        self.assertEqual(check(quotient, otherwise).status, "PROVED")
        self.assertEqual(check(entries, selected, sizes={"n": 3}).status, "PROVED")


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

    def test_rows(self):
        def scaled(A, w):
            return A * w[:, None]

        def undefined_row(A, w):
            return (A / w[:, None], scaled(A, w))[1]

        def undefined_in_two_loops(A, w):
            return (A / w[:, None] + w[None, :], scaled(A, w))[1]

        for kernel in (undefined_row, undefined_in_two_loops):
            with self.subTest(kernel.__name__):
                self.refused(scaled_rows, kernel, sizes={"n": 3})
                found = check(scaled_rows_by_nonzero, kernel, sizes={"n": 3})
                self.assertEqual(found.status, "PROVED", found.reason)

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
