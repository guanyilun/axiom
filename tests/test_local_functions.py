"""Calls of functions defined inside a program, in place of repeated code."""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.backends.exact import evaluate
from axiom.core import REAL, Binary, Var, Vector, walk
from axiom.equivalence import _lower
from axiom.frontends.python import from_source, outputs_from_source
from axiom.frontends.tracing import capture


def twice_twice(x, y, c):
    def twice(v):
        return 2 * v

    return twice(twice(x)) + y


def by_lambda(x, y, c):
    scaled = lambda v, k: k * v
    return scaled(x, c) + scaled(y, 3)


def with_assignments(x, y, c):
    def shifted(v):
        # The names in here are not those outside.
        x = v + c
        y = x * x
        return y - x

    return shifted(y) + x


def two_results(x, y, c):
    def both(a, b):
        return a + b, a - b

    p, q = both(x, c * y)
    return p * q + both(p, q)[1]


def in_a_loop(x, y, c):
    def add(s, v):
        return s + c * v

    def step(i, s):
        return add(s, x[i])

    return y * lax.fori_loop(0, x.shape[0], step, 0)


def index_as_argument(x, y, c):
    def term(i, v):
        return v[i] * c

    return y * lax.fori_loop(0, x.shape[0], lambda i, s: s + term(i, x), 0)


def in_a_branch(x, y, c):
    def larger(v):
        return v + 1

    return lax.cond(c > 0, lambda v: larger(v), lambda v: v, x) + y


def in_a_condition(x, y, c):
    def above(v, k):
        return v > k

    return anp.where(above(x, c), x, y)


def in_a_row(x, y, c):
    def product(a, b):
        return a * b

    return ax.vmap(lambda a, b: product(a, b) + product(b, c))(x, y)


def function_as_argument(x, y, c):
    def repeated(f, v):
        return f(f(v))

    def shifted(v):
        return v + y

    return repeated(shifted, x) + repeated(lambda v: c * v, y)


def latest_value(x, y, c):
    # Python looks k up when it calls scaled.
    k = c

    def scaled(v):
        return k * v

    before = scaled(x)
    k = c + 1
    return before + scaled(y)


def lengths_as_arguments(x, y, c):
    def mean(v, size):
        return anp.sum(v) / (size + 1)

    n = x.shape[0]
    return mean(x, n) * y + mean(y, y.shape[0])


def through_a_function(x, y, c):
    def same(v):
        return v

    n = same(x.shape[0])
    return y * lax.fori_loop(0, n, lambda i, s: s + x[i], 0)


def called_at_once(x, y, c):
    return (lambda v: v + y)(c * x)  # noqa: PLC3002


READ = [
    twice_twice,
    by_lambda,
    with_assignments,
    two_results,
    in_a_loop,
    index_as_argument,
    in_a_branch,
    in_a_condition,
    in_a_row,
    function_as_argument,
    latest_value,
    lengths_as_arguments,
    through_a_function,
    called_at_once,
]


def outside(x):
    return x + 1


def calls_outside(x):
    return outside(x)


def recursive(x):
    def f(v):
        return f(v)

    return f(x)


def each_other(x):
    def f(v, g):
        return g(v, f)

    return f(x, lambda v, h: h(v, h))


def before_definition(x):
    y = f(x)

    def f(v):
        return v

    return y


def keyword(x):
    def f(v):
        return v

    return f(v=x)


def default(x):
    def f(v, k=2):
        return k * v

    return f(x)


def starred(x):
    def f(v):
        return v

    return f(*(x,))


def too_few(x):
    def f(v, w):
        return v

    return f(x)


def function_in_a_result(x):
    def f(v):
        return v, f

    return f(x)[0]


def made_by_a_call(x):
    def make(v):
        return lambda i, s: s

    return lax.fori_loop(0, 0, make(1 / x), x)


def index_of_none(x):
    def f():
        return None

    return f()[0]


def without_value(x):
    def f(v):
        _unused = 1 / v
        return None  # noqa: RET501, PLR1711

    return x + f(x)


REJECTED = [
    (recursive, "recursive"),
    (each_other, "recursive"),
    (before_definition, "unbound local"),
    (keyword, "positional"),
    (default, "positional"),
    (starred, "positional"),
    (too_few, "expects 2 operands"),
    (function_in_a_result, "one value"),
    (made_by_a_call, "is a call"),
    (without_value, "no value"),
]


@ax.spec
def second_power(x: ax.Vector["n"], c: ax.Real):
    return c * c * x


@ax.implements(second_power)
def by_calls(x, c):
    def scaled(v):
        return c * v

    return scaled(scaled(x))


@ax.implements(second_power)
def undefined_argument(x, c):
    def first(a, b):
        return a

    # The second argument is computed although nothing uses it.
    return first(c * c * x, 1 / c)


@ax.implements(second_power)
def undefined_assignment(x, c):
    def scaled(v):
        _unused = 1 / c
        return c * v

    return c * scaled(x)


@ax.implements(second_power)
def undefined_result(x, c):
    return (lambda v: (c * v, 1 / c))(c * x)[0]  # noqa: PLC3002


@ax.spec
def fixed(x: ax.Vector[3], c: ax.Real):
    return (x[0] + x[1] + x[2]) * c + x[1] * x[2]


@ax.implements(fixed)
def fixed_calls(x, c):
    k = 1

    def entry(v, k):
        return v[k]

    def product(a, b):
        k = 2
        return entry(a, k) * b

    total = lax.fori_loop(0, 3, lambda i, s: s + entry(x, i), 0)
    return product(x, x[k]) + (lambda t: t * c)(total)  # noqa: PLC3002


@ax.implements(fixed)
def fixed_undefined(x, c):
    def first(a, b):
        return a

    return first((x[0] + x[1] + x[2]) * c + x[1] * x[2], 1 / c)


@ax.verified(ensures=lambda A, x, y, out: (out[0] == out[1], out[2] >= 0))
def normal(A: ax.Matrix["m", "n"], x: ax.Vector["n"], y: ax.Vector["n"]):
    """The same operator, applied where a claim needs it."""

    def applied(v):
        return A.T @ (A @ v)

    return x @ applied(y), applied(x) @ y, x @ applied(x)


@ax.implements(fixed)
def fixed_scopes(x, c):
    k = 1

    def pick():
        return x[k]

    def caller(k):
        return pick() * x[k]

    def ends(v):
        return v, (v[0], v[2])

    def same(v):
        return v

    total = same(x)[0] + x[k] + ends(x)[1][1]
    return caller(2) + lax.fori_loop(0, 2, lambda i, s: s, c * x)[1] * 0 + total * c


def unused_length(x, c):
    return lax.fori_loop(0, len(x / c), lambda i, s: x[0], x[0])


def unused_start(x, c):
    return lax.fori_loop(0, 1, lambda i, s: x[0], 1 / c)


def unused_carry(x, c):
    last, _ = lax.scan(lambda s, v: (x[0], v), 1 / c, x)
    return last


def unused_rows(x, c):
    return anp.sum(ax.vmap(lambda v: 1)(x / c))


class Reading(unittest.TestCase):
    def test_unused_values_are_kept(self):
        """A fixed-size program computes what a loop or vmap does not use."""
        for fn in (unused_length, unused_start, unused_carry, unused_rows):
            with self.subTest(fn.__name__):
                programs = {}
                values = ("x0", "x1", "x2"), "c"
                _lower(fn, values, None, [], [], programs=programs)
                nodes = list(walk(programs[fn, False].body))
                self.assertTrue(
                    any(isinstance(e, Binary) and e.op == "div" for e in nodes)
                )

    def test_values(self):
        x, y, c = (1, -2, 3), (4, 5, -6), 2
        inputs = Var("x", Vector("n")), Var("y", Vector("n")), Var("c", REAL)
        for fn in READ:
            with self.subTest(fn.__name__):
                found = [
                    evaluate(reader(fn, inputs).body, dict(zip(inputs, (x, y, c))))
                    for reader in (from_source, capture)
                ]
                self.assertEqual(*found)

    def test_outside_needs_a_claim(self):
        """Programs that are compared with a specification call only their own."""
        with self.assertRaisesRegex(ValueError, "inside the program"):
            from_source(calls_outside, (Var("x", REAL),))

    def test_index_of_no_value(self):
        with self.assertRaisesRegex(ValueError, "no value"):
            _lower(index_of_none, (("x0", "x1", "x2"),), None, [], [])

    def test_argument_is_computed_once(self):
        def f(x):
            def product(v):
                return v * v * v

            return product(x / 3)

        x = Var("x", Vector("n"))
        nodes = list(walk(from_source(f, (x,)).body))
        divisions = [e for e in nodes if isinstance(e, Binary) and e.op == "div"]
        self.assertEqual(len(divisions), 1)

    def test_rejected(self):
        for fn, message in REJECTED:
            for reader in (from_source, outputs_from_source):
                with (
                    self.subTest(fn.__name__),
                    self.assertRaisesRegex((TypeError, ValueError), message),
                ):
                    reader(fn, (Var("x", REAL),))

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_compiled(self):
        import jax
        import numpy as np

        with jax.enable_x64(True):
            A = np.arange(6.0).reshape(2, 3)
            x, y = np.array([1.0, -2, 3]), np.array([4.0, 5, -6])
            found = ax.jit(normal)(A, x, y)
            want = x @ A.T @ A @ y, x @ A.T @ A @ y, x @ A.T @ A @ x
            np.testing.assert_allclose([float(v) for v in found], want)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_status(self):
        proved = [by_calls, fixed_calls, normal]
        wrong = [
            undefined_argument,
            undefined_assignment,
            undefined_result,
            fixed_undefined,
        ]
        with ThreadPoolExecutor(4) as pool:
            reports = list(pool.map(ax.verify, proved + wrong))
        for fn, report in zip(proved + wrong, reports, strict=True):
            with self.subTest(fn.__name__):
                if fn in proved:
                    self.assertEqual(report.status, "PROVED")
                else:
                    self.assertIn(report.status, ("UNKNOWN", "REFUTED"))


if __name__ == "__main__":
    unittest.main()
