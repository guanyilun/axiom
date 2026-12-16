import os
import unittest

import axiom as ax
from examples.pipeline import check


class Guards(unittest.TestCase):
    def test_free_variable_in_component(self):
        with self.assertRaisesRegex(ValueError, "undeclared"):
            check(ax.Session(), lambda i, n: ax.Int("hidden"))

    def test_no_future_assumptions(self):
        c = ax.Component(
            "bad",
            None,
            requires=lambda x: ax.Int("$result") < x,
            ensures=lambda x, y: y < x,
        )
        with self.assertRaisesRegex(ValueError, "precondition"):
            ax.Session().verify([c], ax.Int("x"), ensures=lambda x, y: y < x)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "set AXIOM_LEAN=1 to run Lean")
class Modular(unittest.TestCase):
    def test_reuse_and_partial_proofs(self):
        session = ax.Session()

        def expect(fn, status, reused):
            report = check(session, fn)
            self.assertEqual(
                report.status, status, [s.proof.diagnostics[:300] for s in report.steps]
            )
            self.assertEqual([s.reused for s in report.steps], reused)
            self.assertEqual(report.steps[-1].dependencies, ("encode", "decode"))
            return report

        expect(lambda i, n: i + 1, "PROVED", [False] * 3)
        expect(lambda i, n: i + 2 - 1, "PROVED", [False, True, True])
        expect(lambda i, n: i + 2, "CONDITIONAL", [False, True, True])
        missing = expect(None, "CONDITIONAL", [False, True, True])
        self.assertEqual(missing.steps[0].proof.status, "ASSUMED")
        expect(lambda i, n: i + 1, "PROVED", [True] * 3)

    def test_local_correctness_does_not_imply_pipeline_correctness(self):
        session = ax.Session()

        def run(post, pre):
            return session.verify(
                [
                    ax.Component("first", lambda x: x, ensures=post),
                    ax.Component("second", lambda x: x, requires=pre, ensures=ax.equal),
                ],
                ax.Int("x"),
                ensures=ax.equal,
            )

        self.assertEqual(run(ax.equal, None).status, "PROVED")
        weak = run(lambda x, y: y <= x, None)
        self.assertEqual(
            [s.proof.status for s in weak.steps], ["PROVED", "PROVED", "UNKNOWN"]
        )
        self.assertFalse(weak.steps[-1].reused)
        # The second contract is vacuous. Its impossible precondition must
        # be proved independently before its guarantee can be used.
        invalid = run(ax.equal, lambda x: x + 1 <= x)
        self.assertEqual(invalid.status, "UNKNOWN")
        self.assertTrue(invalid.steps[0].reused)
