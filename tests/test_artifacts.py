import os
import unittest
from unittest.mock import patch

import axiom as ax
from axiom.lean import run_lean
from examples.mapmaker import P


def same(x, result):
    return ax.equal(x, result)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class ArtifactTests(unittest.TestCase):
    def test_rewrite_and_relink(self):
        @ax.verified(ensures=same)
        def original(x):
            return x

        @ax.verified(ensures=same)
        def changed(x):
            return x.T.T

        @ax.verified(ensures=lambda x, result: ax.equal(result, result))
        def weak(x):
            return x

        @ax.verified(ensures=same)
        def invalid(x):
            return x + x

        @ax.verified(ensures=same)
        def outer(x):
            return helper(x)

        with ax.Session() as session:
            helper = original
            first = session.verify(outer, P)
            self.assertEqual(first.status, "PROVED", first.diagnostics[:500])
            self.assertEqual([step.reused for step in first.steps], [False] * 3)
            record = ax.evidence(first)
            self.assertEqual(record["composition"], "lean")
            self.assertEqual(record["steps"][0]["name"], "original")
            folder = session._artifacts.folder
            self.assertTrue(any(folder.glob("*.olean")))
            with patch("axiom.artifacts.run_lean", wraps=run_lean) as checker:
                self.assertTrue(session.verify(outer, P).reused)
                checker.assert_not_called()
                helper = changed
                revised = session.verify(outer, P)
                self.assertEqual(revised.status, "PROVED", revised.diagnostics[:500])
                self.assertEqual(checker.call_count, 2)
                self.assertEqual(
                    [step.reused for step in revised.steps], [False, True, False]
                )
                self.assertEqual(revised.steps[1].name, "outer.composition")
                self.assertIn("import Ax", revised.steps[-1].proof.source)
                self.assertNotIn("import Ax", revised.source)
                self.assertEqual(run_lean(revised.source, "program").status, "PROVED")
            helper = invalid
            for _ in range(2):
                failed = session.verify(outer, P)
                self.assertEqual(failed.status, "UNKNOWN")
                self.assertFalse(failed.reused)
                self.assertEqual(len(failed.steps), 1)
            helper = weak
            failed = session.verify(outer, P)
            self.assertEqual(failed.status, "UNKNOWN")
            self.assertEqual(failed.steps[-1].name, "outer.composition")
            self.assertFalse(failed.steps[-1].reused)
        self.assertFalse(folder.exists())
