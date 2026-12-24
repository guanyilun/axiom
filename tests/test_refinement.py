import itertools
import json
import os
import unittest
from unittest.mock import patch

import axiom as ax
from examples.refinement import query
from examples.template_removal import DIMS, FIXED, restricted, seq, u, w

x, y = ax.Int("x"), ax.Int("y")
addition = ax.capture(lambda x, y: x + y, x, y)
bounds = addition.property(lambda x, y, r: (r >= x, r >= y))


def propose(program, expression):
    return ax.conjectures(
        program,
        lambda ctx: {"goal": {"op": "equal", "args": [ctx["output"], expression]}},
    )["goal"]


class ExpressionProtocol(unittest.TestCase):
    def test_typed_expression(self):
        q = propose(addition, {"op": "add", "args": [1, 0]})
        self.assertEqual(q.ensures, (ax.equal(x + y, y + x),))
        self.assertEqual(
            query.ensures[0].args[0], u.T @ ax.diagonal(w) @ seq.expression
        )
        self.assertEqual(query.defined, seq.definedness)

    def test_invalid(self):
        deep = 0
        for _ in range(9):
            deep = {"op": "sub", "args": [deep, 1]}
        for expr in (
            deep,
            {"op": "matmul", "args": [0, 1]},
            {"op": "sub", "args": [-1, 0]},
            {"op": "add", "args": [0, True]},
            {"op": "eval", "args": []},
            {"op": "add", "args": [0, 1], "proof": "sorry"},
        ):
            with self.subTest(expr=expr), self.assertRaises((TypeError, ValueError)):
                propose(addition, expr)
        with self.assertRaises(TypeError):
            propose(seq, {"op": "matmul", "args": [0, 1]})

    def test_solve_domain(self):
        space = ax.Space("S")
        a = ax.LinearOperator("A", space, space)
        b = ax.vector("b", space)
        p = ax.capture(lambda a, b: b, a, b)
        solve = {"op": "solve", "args": [0, 1]}
        for arg in (solve, {"op": "zero_like", "args": [solve]}):
            q = propose(p, arg)
            self.assertEqual(q.defined, (ax.invertible(a),))
            self.assertEqual(q.requires, ())

    def test_no_unchecked_feedback(self):
        with patch(
            "axiom.tools.witness.run_lean", return_value=ax.Report("UNKNOWN", "", "")
        ) as run:
            steps = ax.refine(bounds, suggest=lambda ctx: self.fail())
            self.assertEqual([s.status for s in steps], ["UNKNOWN"])
            run.assert_called_once()
        with self.assertRaises(ValueError):
            ax.refine(bounds, max_rounds=-1)

    def test_stop_on_bad_guards(self):
        with patch(
            "axiom.tools.witness.run_lean", return_value=ax.Report("PROVED", "", "")
        ):
            for proposal in (
                None,
                {"op": "le", "args": [0, 0]},
                {"op": "lt", "args": [0, 0]},
            ):
                history = ax.refine(
                    bounds, suggest=lambda ctx, proposal=proposal: proposal
                )
                self.assertEqual(len(history), 1)
            self.assertEqual(len(ax.refine(bounds, max_rounds=0)), 1)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class CheckedRefinement(unittest.TestCase):
    def test_mask(self):
        trace = ax.refine(query, dimensions=DIMS, fixed=FIXED, values=(1, 0), limit=8)
        self.assertEqual([s.status for s in trace], ["REFUTED", "PROVED"])
        self.assertEqual(trace[-1].conditions, restricted.requires)
        self.assertEqual(trace[-1].query.ensures, query.ensures)
        self.assertEqual(
            trace[-1].query.check(trace[0].report.counterexample, DIMS),
            "OUTSIDE_PRECONDITION",
        )
        self.assertEqual(trace[-1].query.check(trace[-1].example, DIMS), "CHECKED")

    def test_two_rounds(self):
        steps = ax.refine(bounds)
        self.assertEqual([s.status for s in steps], ["REFUTED", "REFUTED", "PROVED"])
        self.assertEqual(steps[-1].conditions, (x >= 0, y >= 0))
        for prev, step in itertools.pairwise(steps):
            self.assertEqual(
                step.query.check(prev.report.counterexample), "OUTSIDE_PRECONDITION"
            )

    def test_new_threshold_from_witness(self):
        q = ax.capture(lambda x: x - 4, x).property(lambda x, r: r >= 0)
        steps = ax.refine(q, values=(3, 4, 5))
        self.assertEqual([s.status for s in steps], ["REFUTED", "PROVED"])
        self.assertEqual(steps[-1].conditions, (x > 3,))

    def test_feedback(self):
        q = ax.capture(lambda x: x - 2, x).property(lambda x, r: r >= 0)

        def suggest(context):
            ctx = json.loads(json.dumps(context))
            self.assertEqual(ctx["counterexample"], {"x": -1})
            self.assertEqual(ctx["assumptions"], [])
            ids = {t["value"]: t["id"] for t in ctx["terms"] if t["op"] == "integer"}
            return {"op": "le", "args": [ids[2], {"op": "add", "args": [0, ids[0]]}]}

        steps = ax.refine(q, suggest=suggest, values=(-1, 0, 1, 2, 3))
        self.assertEqual([s.status for s in steps], ["REFUTED", "PROVED"])
        self.assertEqual(steps[-1].conditions, (x + 0 >= 2,))
