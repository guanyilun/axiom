# ruff: noqa: F821
import ast
import os
import unittest
from dataclasses import replace
from importlib.util import find_spec

import axiom as ax
from examples.array_rewrite import energy, residual_loss, weighted_dot


@ax.spec
def fixed(w: ax.Vector[3], r: ax.Vector[3]):
    return ax.sum(w * r**2)


@ax.implements(fixed)
def fixed_loss(w, r):
    return ax.sum(w * r**2)


@ax.spec
def doubled(x: ax.Vector["n"]):
    return x + x


@ax.implements(doubled)
def scale(x):
    return 2 * x


@ax.spec
def shifted(x: ax.Vector["n"], y: ax.Vector["n"]):
    return (x + x) + y


@ax.implements(shifted)
def combine(x, y):
    return x + x + y


class Registration(unittest.TestCase):
    def test_refuses_unsupported_assumptions(self):
        @ax.implements(energy, requires=lambda w, r: ax.sum(w) > 0)
        def guarded(w, r):
            return (w * r) @ r

        with self.assertRaisesRegex(TypeError, "unconditional"):
            ax.register_rewrite(guarded)

        @ax.spec
        def constrained(A: ax.SymmetricMatrix[2]):
            return A

        @ax.implements(constrained)
        def transpose(A):
            return A.T

        with self.assertRaisesRegex(TypeError, "unconditional"):
            ax.register_rewrite(transpose)

    def test_rejects_unregistered_rule(self):
        with self.assertRaisesRegex(TypeError, "registered array"):
            ax.plan(fixed_loss, rules=(weighted_dot,))


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class ArrayRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rule = ax.register_rewrite(weighted_dot, direction="both")

    def test_fixed_length_and_bound(self):
        limited = ax.plan(fixed_loss, rules=(self.rule,), max_candidates=1)
        self.assertEqual(limited.rules, ())
        chosen = ax.plan(fixed_loss, rules=(self.rule,))
        self.assertEqual(chosen.rules, ("weighted_dot",))
        self.assertIs(chosen.output.value, ast.MatMult)
        self.assertEqual(chosen.output.args[0].sort, ax.Sort("array", (3,)))
        self.assertEqual(chosen.verify().status, "PROVED")

    def test_vector_valued_rule(self):
        rule = ax.register_rewrite(scale)
        self.assertIn("∀ i : Fin n", rule.proof.source)

        def additions(root):
            return sum(t.value is ast.Add for t in ax.walk(root))

        chosen = ax.plan(combine, rules=(rule,), cost=additions)
        self.assertEqual(chosen.rules, ("scale",))
        self.assertEqual(chosen.applications[0].path, (0,))
        self.assertEqual(chosen.verify().status, "PROVED")

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_jit_search_controls(self):
        limited = ax.jit(residual_loss, rules=(self.rule,), max_candidates=1)
        self.assertEqual(limited.plan.rules, ())
        tied = ax.jit(residual_loss, rules=(self.rule,), cost=lambda root: 0)
        self.assertEqual(tied.plan.rules, ())

    def test_reject_false_identity(self):
        @ax.implements(energy)
        def wrong(w, r):
            return w @ r

        with self.assertRaisesRegex(ValueError, "unproved rewrite"):
            ax.register_rewrite(wrong)

    def test_independent_proof_checks_selected_expression(self):
        pattern, target = self.rule.directions[0]
        wrong = replace(target, args=(target.args[0].args[0], target.args[1]))
        forged = replace(self.rule, directions=((pattern, wrong),))
        chosen = ax.plan(fixed_loss, rules=(forged,))
        self.assertEqual(chosen.rules, ("weighted_dot",))
        self.assertNotEqual(chosen.verify().status, "PROVED")

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_compiled_graph_and_exact_reference(self):
        import numpy as np

        kernel = ax.jit(residual_loss, rules=(self.rule,), verify=True)
        self.assertEqual(kernel.proof.status, "PROVED")
        self.assertEqual(kernel.rewrite_proof.status, "PROVED")
        self.assertEqual(kernel.plan.applications[0].path, (0,))
        self.assertEqual(kernel.ir.expression.args[0].op, "sum")
        self.assertIs(kernel.plan.output.args[0].value, ast.MatMult)
        cases = []
        for n in (0, 3, 9):
            x = np.arange(n, dtype=np.float32)
            cases.append((x, 2 * x + 1, np.ones_like(x), 2.0))
        self.assertIn("dot_general", kernel.lower(*cases[1]).as_text())
        self.assertEqual(kernel.audit(cases).numerical.status, "PASSED")
