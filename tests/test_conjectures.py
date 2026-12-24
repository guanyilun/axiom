import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import axiom as ax
from examples.conjectures import periodicity, program

x = ax.Int("x")


def redundant_domain():
    helper = ax.capture(lambda x: x + 1, x, requires=lambda x: (x >= 0, x > 0))
    parent = ax.capture(lambda x: helper(x), x, requires=lambda x: x < 9)
    return parent.property(lambda x, r: r > x)


class Protocol(unittest.TestCase):
    def test_invalid_model_output(self):
        with patch("axiom.lean.run_lean") as run:
            for reply in (
                "sorry",
                {"fake": ax.equal(program.expression, x)},
                {"fake": {"op": "equal", "args": [1, 0], "assumptions": []}},
                {"fake": {"op": "le", "args": [-1, 1]}},
                {"fake": {"op": "le", "args": [True, 1]}},
                {"fake": {"op": "le", "args": [0, 2]}},
                {"fake": {"op": "equal", "args": [1, 1]}},
                {"zero": {"op": "lt", "args": [1, 2]}},
            ):
                with (
                    self.subTest(reply=reply),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    ax.discover(
                        program, properties=(), proposer=lambda ctx, reply=reply: reply
                    )
            run.assert_not_called()

    def test_context_is_a_copy(self):
        def propose(ctx):
            self.assertEqual(ctx, json.loads(json.dumps(ctx)))
            self.assertEqual(ctx["assumptions"], [{"op": "lt", "args": [2, 0]}])
            ctx["terms"].clear()
            ctx["assumptions"].clear()
            return {"smaller": {"op": "lt", "args": [ctx["output"], 0]}}

        p = ax.capture(lambda x: x - 1, x, requires=lambda x: x > 1)
        finding = ax.discover(p, properties=(), proposer=propose)["smaller"]
        self.assertEqual(finding.query.requires, (x > 1,))
        self.assertEqual(finding.status, "UNKNOWN")

    def test_failed_minimization_keeps_last_proof(self):
        q = redundant_domain()
        proved = ax.Report("PROVED", "original", "")
        unknown = ax.Report("UNKNOWN", "", "")
        with patch(
            "axiom.tools.discovery.verify", side_effect=[proved, unknown]
        ) as verify:
            r = ax.sufficient_conditions(q)
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(r.conditions, q.defined)
            self.assertIs(r.report, proved)
        for options in ({"max_attempts": 1}, {"minimize": False}):
            with patch("axiom.tools.discovery.verify", return_value=proved) as verify:
                self.assertEqual(
                    ax.sufficient_conditions(q, **options).conditions, q.defined
                )
                verify.assert_called_once()


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Certification(unittest.TestCase):
    def test_checked_conjectures(self):
        path = Path(__file__).parents[1] / "examples" / "conjectures.json"
        findings = ax.discover(
            program,
            properties=(),
            templates={"periodic": periodicity(program, 7)},
            proposer=lambda ctx: json.loads(path.read_text()),
        )
        self.assertEqual(findings["periodic"].status, "PROVED")
        self.assertEqual(findings["below_modulus"].status, "PROVED")
        bad = findings["never_increases"]
        self.assertEqual(bad.status, "REFUTED")
        self.assertEqual(bad.report.counterexample, {"x": -1})

    def test_minimize(self):
        q = redundant_domain()
        r = ax.sufficient_conditions(q)
        self.assertEqual(r.status, "PROVED")
        self.assertEqual(r.conditions, (x > 0,))
        self.assertEqual(r.query.requires, (x < 9, x > 0))
        self.assertEqual(r.query.defined, q.defined)
        self.assertEqual(r.report.obligations[-1].assumptions, r.query.requires)
        self.assertEqual(r.query.check(r.example), "CHECKED")
