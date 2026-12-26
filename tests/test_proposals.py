import json
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import axiom as ax
from examples.proof_proposal import M, N, inverse

X = ax.Space("X")
A = ax.LinearOperator("A", X, X)
b = ax.vector("b", X)


@ax.theorem(requires=lambda A, b: ax.positive_definite(A))
def recover(A, b):
    return ax.equal(ax.inv(A) @ (A @ b), b)


class Protocol(unittest.TestCase):
    def setUp(self):
        with patch("axiom.lean.run_lean", return_value=ax.Report("UNKNOWN", "", "")):
            self.proof = ax.Proof(ax.verify(recover, A, b))

    def test_json_roundtrip(self):
        context = json.loads(json.dumps(self.proof.context()))
        self.assertEqual(context["terms"][0]["name"], "A")
        self.assertEqual(context["terms"][1]["shape"], ["X", "1"])
        self.assertEqual(
            context["assumptions"], [{"op": "positive_definite", "args": [0]}]
        )
        self.assertEqual(
            context["goals"][0]["claim"], {"op": "invertible", "args": [0]}
        )
        context["facts"].append({"op": "invertible", "args": [0]})
        self.assertFalse(self.proof.facts)

    def test_invalid_proposals_never_reach_lean(self):
        with patch("axiom.lean.run_lean") as run:
            for proposal in (
                "by sorry",
                {"op": "invertible", "args": [0], "proof": "sorry"},
                {"op": "invertible", "args": [-1]},
                {"op": "invertible", "args": [True]},
                {"op": "invertible", "args": [1]},
                {"op": "equal", "args": [0, 1]},
                {"op": "equal", "args": [0]},
                {"op": "unknown", "args": []},
                ax.positive_definite(A),
                ax.invertible(ax.LinearOperator("foreign", A.domain, A.domain)),
            ):
                with self.subTest(proposal=proposal):
                    result = self.proof.propose(proposal)
                    self.assertEqual(result.status, "UNSUPPORTED")
                    self.assertTrue(result.diagnostics)
            run.assert_not_called()
        self.assertFalse(self.proof.facts)

    def test_missing_contract(self):
        with self.assertRaises(TypeError):
            ax.Proof(ax.Report("UNKNOWN", "", ""))


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class ProposalChecks(unittest.TestCase):
    def test_close_and_reuse(self):
        report = ax.verify(recover, A, b)
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        proof = ax.Proof(report)
        wrong = proof.propose(ax.equal(A @ b, b))
        self.assertEqual(wrong.status, "UNKNOWN")
        self.assertTrue(wrong.diagnostics)
        self.assertFalse(proof.facts)
        step = proof.propose({"op": "invertible", "args": [0]})
        self.assertEqual(step.status, "PROVED", step.diagnostics)
        self.assertEqual(proof.facts, (ax.invertible(A),))
        final = proof.check()
        self.assertEqual(final.status, "PROVED", final.diagnostics)
        self.assertIn("have h1 : IsUnit x0 := by", final.source)
        self.assertNotIn("(h1 : IsUnit x0)", final.source)
        self.assertEqual(final.obligations[0].assumptions, (ax.positive_definite(A),))
        self.assertFalse(final.unsolved)
        rule = proof.register_rewrite("recover")
        X = ax.Space("Other")
        P = ax.LinearOperator("P", X, X)
        v = ax.vector("v", X)
        selected = ax.plan(
            (P, v),
            ax.inv(P) @ (P @ v),
            rules=(rule,),
            requires=(ax.positive_definite(P),),
        )
        self.assertEqual(selected.output, v)
        checked = selected.verify()
        self.assertEqual(checked.status, "PROVED", checked.diagnostics)
        self.assertIn("have h1 : IsUnit x0 := by", checked.source)

    def test_needed_fact(self):
        report = ax.verify(inverse)
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual([g.kind for g in report.unsolved], ["postcondition"])
        proof = ax.Proof(report)
        step = proof.propose(ax.equal(N, ax.inv(M)))
        self.assertEqual(step.status, "PROVED", step.diagnostics)
        final = proof.check()
        self.assertEqual(final.status, "PROVED", final.diagnostics)

    def test_forged_fact_and_partial_goal(self):
        i = ax.Int("i")
        report = ax.verify(lambda i: i, i, ensures=lambda i, r: ax.equal(i, i + 1))
        false = report.unsolved[0].expression
        proof = ax.Proof(replace(report, _derived=(false,)))
        self.assertEqual(proof.check().status, "UNKNOWN")
        unguarded = ax.verify(ax.inv, A, ensures=lambda A, r: ax.equal(r, r))
        session = ax.Proof(unguarded)
        response = session.propose(ax.equal(ax.inv(A), ax.inv(A)))
        self.assertEqual(response.status, "UNKNOWN")
        self.assertEqual(response.unsolved[0].kind, "definedness")
        self.assertFalse(session.facts)

    def test_multiple_steps_keep_original_goal(self):
        i, j = ax.Int("i"), ax.Int("j")
        report = ax.verify(
            lambda i, j: i + j,
            i,
            j,
            requires=lambda i, j: (i >= 1, j >= 1),
            ensures=lambda i, j, r: r >= 0,
        )
        proof = ax.Proof(report)
        for claim in (i >= 0, j >= 0):
            self.assertEqual(proof.propose(claim).status, "PROVED")
        final = proof.check()
        self.assertEqual(final.status, "PROVED")
        self.assertEqual(
            final.obligations[0].expression, report.obligations[0].expression
        )
        self.assertEqual(len(ax.Proof(final).facts), 2)
