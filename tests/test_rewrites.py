import os
import unittest
from dataclasses import replace
from importlib.util import find_spec

import axiom as ax
from examples.rewrite import apply_twice, factor_rule

X, Y = ax.Space("X"), ax.Space("Y")
P, Q = (ax.LinearOperator(name, X, Y) for name in ("P", "Q"))
x, y = ax.vector("x", X), ax.vector("y", X)
i, j = ax.Int("i"), ax.Int("j")


class Terms(unittest.TestCase):
    def test_shared_graph(self):
        shared = P @ x
        seen = []

        def visit(node, args):
            seen.append(node)
            return 1 + sum(args)

        self.assertEqual(ax.fold(shared + shared, visit), 7)
        self.assertEqual(seen.count(shared), 1)

    def test_substitution(self):
        self.assertEqual(ax.substitute(i - j, {i: j, j: 1}), j - 1)
        self.assertEqual(ax.substitute(P @ x, {x: y}), P @ y)
        with self.assertRaises(TypeError):
            ax.substitute(P @ x, {x: ax.vector("v", Y)})
        with self.assertRaises(TypeError):
            ax.substitute(i, {i: x})
        self.assertEqual(ax.sort_of(P), ax.Sort("operator", (Y, X)))

    def test_registration_checks(self):
        @ax.theorem
        def unused(i, j):
            return ax.equal(i, i + (j - j))

        with self.assertRaisesRegex(ValueError, "every input"):
            ax.register_rewrite(unused, i, j)
        with self.assertRaises(TypeError):
            ax.plan((i,), i, rules=(unused,))
        with self.assertRaises(ValueError):
            ax.plan((i,), i, max_candidates=0)

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_array_terms(self):
        from examples.least_squares import fast_objective
        from examples.quadratic import expanded

        for fn, shape in ((fast_objective, ("n",)), (expanded, (3, 3))):
            expr = ax.jit(fn).ir.expression
            self.assertEqual(expr.sort, ax.Sort("real"))
            self.assertIn(
                ax.Sort("array", shape), [ax.sort_of(t) for t in ax.walk(expr)]
            )


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Rewrites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rule = factor_rule()

    def test_scope_repetition_and_search(self):
        inputs = (P, Q, x, y)
        total = P @ x + P @ y
        self.assertEqual(ax.plan(inputs, total).output, total)

        def choose(t, **kwargs):
            return ax.plan(inputs, t, rules=(self.rule,), **kwargs)

        self.assertEqual(choose(P @ x + Q @ y).output, P @ x + Q @ y)
        self.assertEqual(choose(total, max_candidates=1).output, total)
        self.assertEqual(choose(total + total).output, P @ ((x + y) + (x + y)))
        self.assertEqual(
            choose(P @ (x + y), cost=lambda t: -len(list(ax.walk(t)))).output, total
        )

    def test_replay_reuses_one_lemma_at_distinct_paths(self):
        total = P @ x + P @ y
        chosen = ax.plan((P, x, y), total + total, rules=(self.rule,))
        self.assertEqual([step.path for step in chosen.applications], [(0,), (1,), ()])
        report = chosen.verify()
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        self.assertEqual(report.source.count("theorem rewriteLemma"), 1)
        self.assertEqual(report.source.count("congrArg"), 2)
        self.assertIn("Eq.trans chain1 change2", report.source)

    def test_replay_rejects_wrong_occurrence(self):
        total = P @ x + P @ y
        chosen = ax.plan((P, x, y), total + total, rules=(self.rule,), max_candidates=2)
        (step,) = chosen.applications
        broken = replace(chosen, applications=(replace(step, path=(1,)),))
        self.assertEqual(broken.verify().status, "UNKNOWN")

    def test_backward_replay_and_builtin_lowering(self):
        chosen = ax.plan(
            (P, x, y),
            P @ (x + y),
            rules=(self.rule,),
            cost=lambda term: -len(tuple(ax.walk(term))),
        )
        report = chosen.verify()
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        self.assertIn("Eq.symm (rewriteLemma", report.source)
        weights = ax.vector("w", Y)
        A = ax.diagonal(weights) @ P
        mixed = ax.plan(
            (weights, P, x, y), A @ x + A @ y, rules=(self.rule,), optimize=True
        )
        self.assertEqual(mixed.rules, ("factor", "associate_vector", "scale_rows"))
        report = mixed.verify()
        self.assertEqual(report.status, "PROVED", report.diagnostics)

    def test_replay_transfers_solve_obligations(self):
        @ax.theorem(requires=lambda A, b: ax.invertible(A))
        def cancel(A, b):
            return ax.equal(A @ ax.solve(A, b), b)

        A = ax.LinearOperator("A", X, X)
        rule = ax.register_rewrite(cancel, A, x)
        original = ax.solve(A, A @ ax.solve(A, x))
        chosen = ax.plan((A, x), original, rules=(rule,))
        self.assertEqual(chosen.output, ax.solve(A, x))
        self.assertEqual(chosen.applications[0].premises, (ax.invertible(A),))
        report = chosen.verify()
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        self.assertEqual(report.obligations[0].kind, "definedness")

    def test_guarded_integer(self):
        @ax.theorem(requires=lambda i, j: ax.equal(i, j))
        def same(i, j):
            return ax.equal(i - j, 0)

        rule = ax.register_rewrite(same, i, j)
        expr = (j - i) + 1
        self.assertEqual(ax.plan((i, j), expr, rules=(rule,)).output, expr)
        choice = ax.plan((i, j), expr, rules=(rule,), requires=(ax.equal(j, i),))
        self.assertEqual(choice.rules, ("same",))
        self.assertEqual(choice.verify().status, "PROVED")

    def test_failed_theorem_and_individual_goals(self):
        @ax.theorem
        def false(i):
            return ax.equal(i, i + 1)

        with self.assertRaisesRegex(ValueError, "unproved rewrite"):
            ax.register_rewrite(false, i)
        report = ax.verify(
            lambda i: i,
            i,
            requires=lambda i: i >= 1,
            ensures=lambda i, r: (r >= 0, ax.equal(i, r + 1)),
        )
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual(len(report.unsolved), 1)
        self.assertEqual(report.unsolved[0].expression, ax.equal(i, i + 1))
        self.assertEqual(report.unsolved[0].assumptions, (i >= 1,))

    def test_missing_inverse_premise(self):
        @ax.theorem
        def partial(A):
            return ax.equal(ax.inv(A), ax.inv(A))

        A = ax.LinearOperator("A", X, X)
        report = ax.verify(partial, A)
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual(len(report.unsolved), 1)
        self.assertEqual(report.unsolved[0].kind, "definedness")
        self.assertEqual(report.unsolved[0].expression, ax.invertible(A))

    def test_suggestions(self):
        goal = ax.Obligation(
            "postcondition", ax.equal(P @ x + P @ y, P @ x), (), "UNKNOWN"
        )
        self.assertEqual(goal.applicable_theorems((self.rule,)), ("factor",))

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_kernel(self):
        import numpy as np

        f = ax.jit(apply_twice, P, x, y, rules=(self.rule,), verify=True)
        self.assertEqual(f.plan.output, P @ (x + y))
        self.assertEqual(f.proof.status, "PROVED")
        self.assertEqual(f.rewrite_proof.status, "PROVED")
        args = (np.arange(6.0).reshape(3, 2), np.ones((2, 1)), np.ones((2, 1)))
        np.testing.assert_allclose(f(*args), args[0] @ (args[1] + args[2]))
        self.assertEqual(f.audit([args]).numerical.status, "PASSED")
