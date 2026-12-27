"""Numbers defined outside a program, as they are when Axiom reads it."""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import math
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path

import numpy as np

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.backends.exact import evaluate
from axiom.core import REAL, Constant, Var, Vector, walk
from axiom.equivalence import _lower
from axiom.frontends.python import from_source, outputs_from_source
from axiom.frontends.tracing import capture

sys.path.insert(0, str(Path(__file__).parent))
import shared_steps

SCALE = 2.5
OFFSET = -3
STEPS = 4
POWER = 2
LAST = -1
ROWS = 1
WAVE = 1 + 2j
FLAG = True
LABEL = "a"
MISSING = float("nan")
ENDLESS = float("inf")


def scaled(x):
    return SCALE * x + OFFSET


def counted(x):
    return lax.fori_loop(0, STEPS, lambda i, s: s + i * x, x)


def power(x):
    return x**POWER


def in_local_functions(x):
    def shifted(v):
        def inner(w):
            return w + OFFSET

        return inner(v) * SCALE

    return shifted(x)


def shadowed(x):
    # Neither of these is the number outside.
    def times(SCALE):
        return SCALE * x

    OFFSET = x + 1
    return times(OFFSET)


def of_modules(x):
    return x * math.pi + shared_steps.SCALE * shared_steps.uses_a_constant(x)


def around(k, m):
    def kernel(x):
        return k * x + m * SCALE

    return kernel


READ = [
    scaled,
    counted,
    power,
    in_local_functions,
    shadowed,
    of_modules,
    around(7, -0.5),
]


def flag(x):
    return FLAG * x


def label(x):
    return LABEL * x


def missing(x):
    return MISSING * x


def endless(x):
    return ENDLESS * x


def assigned_later(x):
    y = SCALE * x  # noqa: F823
    SCALE = 2
    return y * SCALE


def around_deleted():
    SCALE = 2

    def deleted(x):
        return SCALE * x

    del SCALE
    return deleted


_Private__scale = 10


class Private:
    def parameter(__scale):
        return _Private__scale


def unused(x):
    def never_called():
        return MISSING

    return x * LARGE


LARGE = 10**400

REJECTED = [
    (around_deleted(), "unsupported expression .*SCALE"),
    (Private.parameter, "private name __scale"),
    (flag, "unsupported expression"),
    (label, "unsupported expression"),
    (missing, "unsupported expression .*MISSING"),
    (endless, "unsupported expression .*ENDLESS"),
    (assigned_later, "unbound local"),
]


@ax.verified(
    requires=lambda x: anp.all(x > OFFSET),
    ensures=lambda x, out: (out[0] == anp.sum(x, axis=1), out[1] == 2 * SCALE * x),
)
def rows(x: ax.Matrix["m", "n"]):
    return anp.sum(x, axis=ROWS), lax.fori_loop(
        0, POWER, lambda i, s: s + SCALE * x, 0 * x
    )


@ax.verified(ensures=lambda x, out: out == 2 * x)
def wrong_scale(x: ax.Vector["n"]):
    return SCALE * x


def above(x):
    return x[0] > OFFSET


@ax.spec
def last_entry(x: ax.Vector[3]):
    return 5 * x[2] / 2 - 3


@ax.implements(last_entry, requires=above)
def fixed(x):
    return SCALE * x[POWER] + OFFSET + 0 * x[LAST]


@ax.spec
def total(x: ax.Vector["n"], w: ax.Real):
    return 2 * w * anp.sum(x)


def changing(factor):
    @ax.implements(total)
    def kernel(x, w):
        step = lambda s, v: (s + factor * w * v, s)
        return lax.scan(step, 0, x)[0]

    def change(value):
        nonlocal factor
        factor = value

    return kernel, change


class Reading(unittest.TestCase):
    def test_values(self):
        x = Var("x", Vector("n"))
        for fn in READ:
            with self.subTest(fn.__name__):
                found = [
                    evaluate(reader(fn, (x,)).body, {x: (1, -2, 5)})
                    for reader in (outputs_from_source, from_source, capture)
                    if fn is not of_modules or reader is not from_source
                ]
                self.assertTrue(all(value == found[0] for value in found))

    def test_unused_and_large(self):
        x = Var("x", REAL)
        self.assertEqual(evaluate(from_source(unused, (x,)).body, {x: 2}), 2 * LARGE)

    def test_complex(self):
        def f(x):
            return (WAVE * x).imag

        x = Var("x", Vector("n"))
        self.assertEqual(evaluate(from_source(f, (x,)).body, {x: (1, 3)}), (2, 6))

    def test_fixed_size(self):
        programs = {}
        _lower(fixed, (("x0", "x1", "x2"),), None, [], [], programs=programs)
        values = {
            e.value
            for e in walk(programs[fixed, False].body)
            if isinstance(e, Constant)
        }
        self.assertIn(2.5, values)

    def test_rejected(self):
        x = Var("x", Vector("n"))
        for fn, message in REJECTED:
            with self.subTest(fn.__name__), self.assertRaisesRegex(ValueError, message):
                from_source(fn, (x,))

    def test_read_when_used(self):
        kernel, change = changing(2)
        x, w = Var("x", Vector("n")), Var("w", REAL)
        values = {x: (1, 2), w: 1}
        self.assertEqual(evaluate(from_source(kernel, (x, w)).body, values), 6)
        change(3)
        self.assertEqual(evaluate(from_source(kernel, (x, w)).body, values), 9)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_status(self):
        with ThreadPoolExecutor(4) as pool:
            results = [
                r.status for r in pool.map(ax.verify, (rows, fixed, wrong_scale))
            ]
        self.assertEqual(results[:2], ["PROVED"] * 2)
        self.assertIn(results[2], ("UNKNOWN", "REFUTED"))

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_proof_is_about_the_compiled_program(self):
        """Also if the number changes between compilation and proof."""

        def partial_sum(i, s, x, w):
            return s == 2 * w * anp.sum(x[:i])

        def later(start, end):
            kernel, change = changing(start)
            compiled = ax.jit(kernel, invariant=partial_sum)
            change(end)
            value = float(compiled(np.array([1.0, 2.0]), 1.0))
            return value, compiled._verify().status

        self.assertEqual(later(2, 3), (6.0, "PROVED"))
        value, status = later(3, 2)
        self.assertEqual(value, 9.0)
        self.assertNotEqual(status, "PROVED")


if __name__ == "__main__":
    unittest.main()
