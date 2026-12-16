import os
import unittest

import axiom as ax
from examples.nested import decode, encoder, pipeline, shifted


class NestedCalls(unittest.TestCase):
    def test_normal_execution(self):
        self.assertEqual(pipeline(x=3), 3)
        self.assertEqual(pipeline(0), 0)

    def test_recursive_graph(self):
        @ax.verified(ensures=ax.equal)
        def first(x):
            return second(x)

        @ax.verified(ensures=ax.equal)
        def second(x):
            return first(x)

        with self.assertRaisesRegex(ValueError, "recursive"):
            ax.verify(first)

    def test_missing_specification(self):
        @ax.verified
        def helper(x):
            return x

        @ax.verified(ensures=ax.equal)
        def outer(x):
            return helper(x)

        with self.assertRaisesRegex(ValueError, "helper needs a postcondition"):
            ax.verify(outer)

    def test_failed_trace_restores_execution(self):
        @ax.verified(ensures=ax.equal)
        def unsupported(x):
            if x > 0:
                return x
            return 0

        with self.assertRaisesRegex(TypeError, "control flow"):
            ax.verify(unsupported)
        self.assertEqual(unsupported(-1), 0)


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "set AXIOM_LEAN=1 to run Lean")
class Proofs(unittest.TestCase):
    def test_invalidation(self):
        session = ax.Session()
        encode = encoder(1, shifted)

        @ax.verified
        def roundtrip(x):
            return decode(encode(x))

        def check(status, reused):
            report = session.verify(
                roundtrip, requires=lambda x: x >= 0, ensures=ax.equal
            )
            self.assertEqual(report.status, status)
            self.assertEqual([s.reused for s in report.steps], reused)
            self.assertEqual(report.steps[-1].dependencies, ("encode", "decode"))
            return report.steps[-1].proof.source

        original = check("PROVED", [False] * 3)
        encode = encoder(2, shifted)
        self.assertEqual(check("CONDITIONAL", [False, True, True]), original)
        encode = encoder(1, lambda x, y: y > x)
        self.assertNotEqual(check("UNKNOWN", [False, True, False]), original)
        encode = encoder(1, shifted)
        check("PROVED", [True] * 3)

    def test_shared_helper_and_argument_substitution(self):
        @ax.verified(ensures=lambda x, y, r: ax.equal(r, x - y))
        def diff(x, y=1):
            return x - y

        @ax.verified(ensures=lambda x, y, r: ax.equal(r, y - x - 1))
        def swapped(x, y):
            return diff(diff(y=x, x=y))

        @ax.verified(ensures=lambda x, y, r: ax.equal(r, -1))
        def combined(x, y):
            return diff(x, y) + swapped(x, y)

        report = ax.verify(combined)
        self.assertEqual(
            report.status, "PROVED", [s.proof.diagnostics[:300] for s in report.steps]
        )
        self.assertEqual(
            [s.name for s in report.steps], ["diff", "swapped", "combined"]
        )
        self.assertEqual(report.steps[-1].dependencies, ("diff", "swapped"))
        self.assertEqual(report.steps[1].dependencies, ("diff",))
        self.assertEqual(combined(1, 5), -1)

    def test_discarded_call_still_requires_valid_input(self):
        @ax.verified(requires=lambda x: x > 0, ensures=ax.equal)
        def positive(x):
            return x

        @ax.verified(requires=lambda x: x > 0, ensures=ax.equal)
        def bad(x):
            positive(x - 1)
            return positive(x)

        report = ax.verify(bad)
        self.assertEqual(report.status, "UNKNOWN")
        self.assertIn("omega", report.steps[-1].proof.diagnostics)
