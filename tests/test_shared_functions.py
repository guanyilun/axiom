"""Functions outside a kernel that the kernel and its claims both call."""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import functools
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.backends.exact import evaluate
from axiom.core import REAL, Binary, Var, Vector, walk
from axiom.frontends.python import from_source, outputs_from_source
from axiom.frontends.tracing import capture

sys.path.insert(0, str(Path(__file__).parent))
import shared_steps
from shared_steps import uses_a_constant, weighted


def weight(c):
    return 5 * c


def normal(A, v):
    return A.T @ (A @ v)


def both(a, b):
    return a + b, a - b


def add_entry(i, s):
    return s + i


def applied(f, v):
    return f(f(v))


def made(k):
    """A function with a name from the function around it."""

    def inner(v):
        return weight(v) + helper(v)

    def helper(v):
        return v * v

    return inner


inner = made(2)


def other_module(x, y, c):
    # weighted uses the weight of its own module.
    return weighted(x, c) + weight(c) * y


def by_module(x, y, c):
    return shared_steps.weighted(x, c) * shared_steps.total(y)


def tuples(x, y, c):
    p, q = both(x, y)
    return p * both(q, c * x)[1]


def as_arguments(x, y, c):
    def shifted(v):
        # This c is the one of as_arguments.
        return v + c

    return applied(shifted, x) + applied(weight, y)


def in_loops(x, y, c):
    total = lax.fori_loop(0, x.shape[0], add_entry, c)
    return ax.vmap(both)(x, y)[0] * total


def in_a_branch(x, y, c):
    return lax.cond(c > 0, weight, lambda v: v, x) + y


def with_closure(x, y, c):
    return inner(x) + y


def shadowed(x, y, c):
    def weight(v):
        return v

    return weight(x) + weighted(y, c)


READ = [
    other_module,
    by_module,
    tuples,
    as_arguments,
    in_loops,
    in_a_branch,
    with_closure,
    shadowed,
]


def itself(x):
    return itself(x)


def one(x):
    return other(x)


def other(x):
    return one(x)


def unread(x):
    y = x
    y += 1
    return y


def with_default(x, k=2):
    return k * x


@functools.lru_cache
def cached(x):
    return x


def passed_on(f):
    return f


@passed_on
def decorated(x):
    return x


exec("def without_source(x):\n    return x", globals())  # noqa: S102

REJECTED = [
    (itself, "itself: recursive call: itself"),
    (one, "one: other: recursive call: one"),
    (unread, "unread: .*line 3"),
    (with_default, "cannot read with_default: .*defaults"),
    (cached, "unsupported expression"),
    (decorated, "cannot read decorated: it has a decorator"),
    (without_source, "cannot read without_source"),
    (uses_a_constant, "uses_a_constant: unsupported"),
    (both, "both expects 2 operands"),
]


def calling(f):
    def kernel(x):
        return f(x)

    return kernel


@ax.verified(ensures=lambda A, x, y, out: (out[0] == x @ normal(A, y), out[1] >= 0))
def symmetric(A: ax.Matrix["m", "n"], x: ax.Vector["n"], y: ax.Vector["n"]):
    return normal(A, x) @ y, x @ normal(A, x)


def close(A, d, tol, limit, result):
    x, steps = result
    return (steps >= limit) | (anp.sum((A.T @ d - normal(A, x)) ** 2) <= tol)


@ax.verified(ensures=close)
def descend(A: ax.Matrix["m", "n"], d: ax.Vector["m"], tol: ax.Real, limit: ax.Real):
    def step(state):
        i, x, r = state
        q = normal(A, r)
        curvature = r @ q
        a = r @ r / anp.where(curvature > 0, curvature, 1)
        return i + 1, x + a * r, r - a * q

    x = A.T @ d
    start = 0, x, A.T @ d - normal(A, x)
    i, x, _ = lax.while_loop(
        lambda s: (s[0] < limit) & (s[2] @ s[2] > tol), step, start
    )
    return x, i


def residual(state, A, d, tol, limit):
    _, x, r = state
    return r == A.T @ d - normal(A, x)


def ignoring(v, c):
    _unused = 1 / c
    return v


@ax.verified(ensures=lambda x, c, out: out == x)
def undefined_in_function(x: ax.Vector["n"], c: ax.Real):
    return ignoring(x, c)


@ax.verified(ensures=lambda x, c, out: out == weight(c) * x)
def other_weight(x: ax.Vector["n"], c: ax.Real):
    # This is 2 * c, and the claim says 5 * c.
    return weighted(x, c)


class Reading(unittest.TestCase):
    def test_values(self):
        x, y, c = (1, -2, 3), (4, 5, -6), 2
        inputs = Var("x", Vector("n")), Var("y", Vector("n")), Var("c", REAL)
        for fn in READ:
            with self.subTest(fn.__name__):
                found = [
                    evaluate(reader(fn, inputs).body, dict(zip(inputs, (x, y, c))))
                    for reader in (outputs_from_source, capture)
                ]
                self.assertEqual(*found)

    def test_unused_values_are_kept(self):
        inputs = Var("x", Vector("n")), Var("c", REAL)
        nodes = walk(
            outputs_from_source(undefined_in_function.__wrapped__, inputs).body
        )
        self.assertTrue(any(isinstance(e, Binary) and e.op == "div" for e in nodes))

    def test_rejected(self):
        x = Var("x", REAL)
        for fn, message in REJECTED:
            with (
                self.subTest(fn),
                self.assertRaisesRegex((TypeError, ValueError), message),
            ):
                outputs_from_source(calling(fn), (x,))
        # Programs that are compared with a specification call only their own.
        with self.assertRaisesRegex(ValueError, "inside the program"):
            from_source(calling(weight), (x,))

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_compiled(self):
        import jax
        import numpy as np

        with jax.enable_x64(True):
            A = np.array([[1.0, 2], [0, 1], [1, 0]])
            d = np.array([1.0, 2, 3])
            x, _ = ax.jit(descend)(A, d, 1e-20, 200.0)
            np.testing.assert_allclose(x, np.linalg.lstsq(A, d)[0], atol=1e-6)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_status(self):
        def status(fn):
            options = {"invariant": residual} if fn is descend else {}
            return ax.verify(fn, **options).status

        proved = [symmetric, descend]
        wrong = [undefined_in_function, other_weight]
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(status, proved + wrong))
        self.assertEqual(results[:2], ["PROVED"] * 2)
        for result in results[2:]:
            self.assertIn(result, ("UNKNOWN", "REFUTED"))


if __name__ == "__main__":
    unittest.main()
