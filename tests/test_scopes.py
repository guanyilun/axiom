# ruff: noqa: F821
"""Local functions see the names Python gives them, and unused values count."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.core import REAL, Binary, Var, Vector, walk
from axiom.frontends.python import from_source


@ax.spec
def same(x: ax.Real):
    return x


@ax.spec
def zero(x: ax.Vector["n"], c: ax.Real):
    return 0


@ax.spec
def first(x: ax.Vector[2]):
    return x[0]


@ax.spec
def three(x: ax.Vector[3]):
    return 3 + 0 * x[0]


@ax.spec
def six(x: ax.Matrix[2, 3]):
    return 6 + 0 * x[0, 0]


@ax.spec
def also_three(x: ax.Matrix[2, 3]):
    return 3 + 0 * x[0, 0]


def caller_parameter(x):
    # As in Python, inner reads the x of this function, not the x of outer.
    def inner(i, state):
        return x

    def outer(i, x):
        return lax.fori_loop(0, 1, inner, x)

    return lax.fori_loop(0, 1, outer, 1)


def branch_parameter(x):
    def inner(t):
        return x

    def outer(x):
        return lax.cond(x > 0, inner, inner, x)

    return lax.cond(x > x - 1, outer, outer, 1)


def fixed_parameter(x):
    def inner(i, state):
        return x[0]

    def outer(i, x):
        return lax.fori_loop(0, 1, inner, x)

    return lax.fori_loop(0, 1, outer, 1)


def latest_value(x):
    # Python looks y up when it calls step.
    y = x + 1

    def step(i, state):
        return y

    y = x
    return lax.fori_loop(0, 1, step, 0)


def item_of_pair(x):
    def step(i, state):
        return (i, state)[1]

    return lax.fori_loop(0, 1, step, x)


def unbound(x):
    def step(i, state):
        x = x + 1  # noqa: F823
        return x

    return lax.fori_loop(0, 1, step, 0)


def fixed_unbound(x):
    def step(i, state):
        x = x[0] + 1  # noqa: F823
        return x

    return lax.fori_loop(0, 1, step, 0)


def unused_zeros(x, c):
    _unused = anp.zeros_like(x / c)
    return 0


def unused_ones(x, c):
    _unused = anp.ones_like(x / c)
    return 0


def unused_full(x, c):
    _unused = anp.full_like(x / c, 2)
    return 0


def local_len(x):
    def len(a):
        return 1

    return lax.fori_loop(0, len(x), lambda i, s: s + 1, 0)


def variable_len(x):
    len = 0
    return len(x)


def keyword_len(x):
    return len(x, bogus=1)


def undefined_annotation(x, c):
    def step(i: 1 / c, state):
        return state

    return lax.fori_loop(0, 1, step, 0)


def no_state(x, c):
    def step(i, state):
        _unused = 1 / c
        return None  # noqa: RET501, PLR1711

    _unused = lax.fori_loop(0, 1, step, None)
    return 0


def private_name(x):
    return __anp.sum(x)


def entries(x):
    return lax.fori_loop(0, anp.size(x), lambda i, s: s + 1, 0)


def columns(x):
    return lax.fori_loop(0, anp.size(x, axis=1), lambda i, s: s + 1, 0)


UNUSED = unused_zeros, unused_ones, unused_full


class Reading(unittest.TestCase):
    def test_unbound_local(self):
        for spec, fn in ((same, unbound), (first, fixed_unbound)):
            with self.subTest(fn.__name__), self.assertRaises(UnboundLocalError):
                fn([1.0, 2.0])
            report = ax.verify(ax.implements(spec)(fn))
            self.assertEqual(report.status, "UNSUPPORTED")

    def test_rejected(self):
        c = Var("c", REAL)
        for fn, inputs in (
            (local_len, ()),
            (variable_len, ()),
            (keyword_len, ()),
            (private_name, ()),
            (undefined_annotation, (c,)),
            (no_state, (c,)),
        ):
            with self.subTest(fn.__name__), self.assertRaises(ValueError):
                from_source(fn, (Var("x", Vector("n")), *inputs))
        for fn in (local_len, variable_len, keyword_len):
            with self.subTest(fn.__name__):
                report = ax.verify(ax.implements(three)(fn))
                self.assertEqual(report.status, "UNSUPPORTED")

    def test_unused_arrays_keep_their_domain(self):
        inputs = Var("x", Vector("n")), Var("c", REAL)
        for fn in UNUSED:
            with self.subTest(fn.__name__):
                nodes = walk(from_source(fn, inputs).body)
                divides = [e for e in nodes if isinstance(e, Binary) and e.op == "div"]
                self.assertEqual(len(divides), 1)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_scopes(self):
        proved = [
            (same, caller_parameter),
            (same, branch_parameter),
            (same, latest_value),
            (same, item_of_pair),
            (first, fixed_parameter),
            (six, entries),
            (also_three, columns),
        ]
        wrong = [(zero, fn) for fn in UNUSED]

        def status(pair):
            return ax.verify(ax.implements(pair[0])(pair[1])).status

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(status, proved + wrong))
        for (_, fn), result in zip(proved, results, strict=False):
            with self.subTest(fn.__name__):
                self.assertEqual(result, "PROVED")
        for (_, fn), result in zip(wrong, results[len(proved) :], strict=True):
            with self.subTest(fn.__name__):
                self.assertNotEqual(result, "PROVED")


if __name__ == "__main__":
    unittest.main()
