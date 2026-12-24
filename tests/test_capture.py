import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import sympy as sp

import axiom as ax
from axiom.lean import run_lean
from axiom.tools.grid import cases
from examples.template_removal import (
    DIMS,
    FIXED,
    joint_property,
    query,
    restricted,
    seq,
    simultaneous,
)

X, Y = ax.Space("X"), ax.Space("Y")
H, G = ax.LinearOperator("H", X, Y), ax.LinearOperator("G", Y, X)
x = ax.vector("x", X)
A = ax.LinearOperator("A", X, X)
i = ax.Int("i")
mask = {**FIXED, "w": sp.Matrix([1, 1, 0])}


def roundtrip():
    return ax.capture(
        lambda H, G, x: G @ (H @ x),
        H,
        G,
        x,
        requires=lambda H, G, x: ax.equal(G @ H, ax.identity(X)),
    )


class Capture(unittest.TestCase):
    def test_trace_once_and_reuse(self):
        calls = []

        def shift(i):
            calls.append(i)
            return i + 1

        program = ax.capture(shift, i, requires=lambda i: i >= 0)
        p = program.property(lambda i, r: r > i)
        q = program.property(
            lambda i, r, t: ax.equal(r + t, t + r), forall=(ax.Int("t"),)
        )
        self.assertEqual(program.evaluate({"i": 2}), 3)
        self.assertEqual(p.check({"i": 3}), "CHECKED")
        self.assertEqual(q.check({"i": 3, "t": -1}), "CHECKED")
        self.assertEqual(calls, [i])
        self.assertEqual(p.requires, program.assumptions)
        with self.assertRaisesRegex(ValueError, "OUTSIDE_PRECONDITION"):
            program.evaluate({"i": -1})

    def test_composition_and_discarded_solve(self):
        def discard(A, x):
            ax.solve(A, x)
            return x

        program = ax.capture(discard, A, x)
        self.assertEqual(program.definedness, (ax.invertible(A),))
        with self.assertRaisesRegex(ValueError, "UNDEFINED"):
            program.evaluate({"A": sp.zeros(2), "x": sp.ones(2, 1)}, {"X": 2})
        positive = ax.capture(lambda i: i + 1, i, requires=lambda i: i > 0)
        parent = ax.capture(lambda i: positive(i - 1), i)
        self.assertEqual(parent.definedness, (i - 1 > 0,))
        self.assertEqual(parent.evaluate({"i": 4}), 4)
        self.assertEqual(
            parent.property(lambda i, r: ax.equal(r, i)).check({"i": 1}), "UNDEFINED"
        )
        with self.assertRaisesRegex(ValueError, "undeclared"):
            ax.capture(lambda x: discard(A, x), x)
        with self.assertRaisesRegex(TypeError, "sort"):
            ax.capture(lambda x: positive(x), x)

    def test_helper_requires_but_never_assumes_ensures(self):
        @ax.verified(requires=lambda i: i > 0, ensures=lambda i, r: ax.equal(r, i))
        def broken(i):
            return i + 1

        captured = ax.capture(broken, i, requires=lambda i: i < 3)
        self.assertEqual(captured.assumptions, (i > 0, i < 3))
        self.assertEqual(captured.property(ax.equal).check({"i": 1}), "REFUTED")
        caller = ax.capture(lambda i: broken(i - 1), i)
        self.assertEqual(caller.assumptions, ())
        self.assertEqual(caller.definedness, (i - 1 > 0,))
        self.assertEqual(caller.evaluate({"i": 3}), 3)
        with self.assertRaisesRegex(ValueError, "UNDEFINED"):
            caller.evaluate({"i": 1})

    def test_bounded_grid(self):
        points = list(cases((x,), {"X": 50}, values=(0, 1), limit=2))
        self.assertEqual(len(points), 2)
        self.assertEqual(points[1]["x"][-1], 1)
        self.assertEqual(next(cases((x,), {"X": 0}))["x"].shape, (0, 1))
        for args in (
            {"limit": False},
            {"values": (True,)},
            {"values": (0.5,)},
            {"fixed": {"x": sp.ones(3, 1)}},
            {"fixed": {"other": 0}},
        ):
            with self.assertRaises((ValueError, TypeError)):
                list(cases((x,), {"X": 2}, **args))

    def test_domain_and_exhaustion(self):
        r = ax.find_counterexample(
            query, dimensions=DIMS, fixed=FIXED, values=(0,), limit=1
        )
        self.assertEqual(r.status, "UNKNOWN")
        self.assertIn("0 admissible", r.diagnostics)
        self.assertIsNone(r.counterexample)
        p = ax.capture(lambda i: i, i, requires=lambda i: i > 0)
        r = ax.find_counterexample(p.property(lambda i, r: r > 0))
        self.assertEqual(r.status, "UNKNOWN")
        self.assertIn("1 admissible", r.diagnostics)

    def test_exact_mask_and_failed_certificate(self):
        self.assertEqual(seq.evaluate(mask, DIMS), sp.Matrix([0, sp.Rational(1, 2), 1]))
        self.assertEqual(simultaneous.evaluate(mask, DIMS), sp.zeros(3, 1))
        with patch(
            "axiom.tools.witness.run_lean",
            return_value=ax.Report("UNKNOWN", "", "failed"),
        ):
            r = ax.find_counterexample(query, dimensions=DIMS, fixed=mask)
        self.assertEqual(r.status, "UNKNOWN")

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_jax(self):
        import numpy as np

        args = [np.array(mask[x.name], dtype=np.float32) for x in seq.inputs]
        np.testing.assert_allclose(seq.to_jax()(*args), [[0], [0.5], [1]])
        np.testing.assert_allclose(simultaneous.to_jax()(*args), np.zeros((3, 1)))


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Certification(unittest.TestCase):
    def test_mask(self):
        result = ax.find_counterexample(
            query, dimensions=DIMS, fixed=FIXED, values=(1, 0)
        )
        self.assertEqual(result.status, "REFUTED", result.diagnostics)
        self.assertEqual(result.counterexample, mask)
        self.assertIn("theorem witness", result.source)
        self.assertIn("Matrix.inv_eq_left_inv", result.source)
        self.assertEqual(restricted.check(mask, DIMS), "OUTSIDE_PRECONDITION")
        full_sky = {**FIXED, "w": sp.ones(3, 1)}
        self.assertEqual(restricted.check(full_sky, DIMS), "CHECKED")
        conditional = ax.verify(restricted)
        self.assertEqual(conditional.status, "PROVED", conditional.diagnostics)
        theorem = ax.verify(joint_property())
        self.assertEqual(theorem.status, "PROVED", theorem.diagnostics)

    def test_abstract_operators(self):
        p = roundtrip()
        report = ax.verify(p, ensures=lambda H, G, x, r: ax.equal(r, x))
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        self.assertEqual(report.obligations[0].assumptions, p.assumptions)
        src = p.to_lean() + "\n#print axioms program\n"
        report = run_lean(src, "program")
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        self.assertIn("programDomain", src)

    def test_integer_and_rational(self):
        p = ax.capture(lambda i: i - 1, i, requires=lambda i: i > 0)
        r = ax.find_counterexample(p.property(lambda i, r: (r < i, r > 0)))
        self.assertEqual(r.status, "REFUTED", r.diagnostics)
        self.assertEqual(r.counterexample, {"i": 1})
        p = ax.capture(lambda x: x + x, x)
        r = ax.find_counterexample(
            p.property(lambda x, r: ax.equal(r, x)),
            dimensions={"X": 2},
            values=(sp.Rational(1, 3),),
        )
        self.assertEqual(r.status, "REFUTED", r.diagnostics)
