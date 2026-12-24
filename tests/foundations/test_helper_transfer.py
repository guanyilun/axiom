"""Direct scalar helpers must justify each actual argument in the Lean proof."""

import os
import unittest

import axiom as ax


@ax.spec
def ratio(x: ax.Real):
    return x / x


def positive(x):
    return x > 0


@ax.implements(ratio, requires=positive)
def one(x):
    return 1


@ax.implements(ratio, requires=positive)
def wrong(x):
    return 2


@ax.spec
def two(x: ax.Real):
    return 2


def equals_two(x, result):
    return result == 2


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class HelperTransfer(unittest.TestCase):
    def test_repeated_calls_and_stale_helper(self):
        selected = one

        @ax.implements(two, requires=positive)
        def pair(x):
            y = x + 1
            return selected(y) + selected(x)

        session = ax.Session()
        claim = ax.Theorem(spec=two, requires=positive, ensures=equals_two).on(pair)
        report = session.verify(claim)
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1000:])
        self.assertTrue(report.composition_checked)
        self.assertEqual(report.source.count("namespace Helper0"), 1)
        self.assertIn("Helper0.realProof (Arg0.result x)", report.source)
        self.assertIn("Helper0.realProof (Arg1.result x)", report.source)
        self.assertTrue(session.verify(claim).composition_checked)
        selected = wrong
        stale = session.verify(claim)
        self.assertEqual(stale.status, "UNKNOWN")
        self.assertFalse(stale.composition_checked)
        self.assertNotEqual(stale.steps[0].steps[0].status, "PROVED")

    def test_discarded_call_requires_its_own_guard(self):
        @ax.implements(two, requires=positive)
        def invalid(x):
            _unused = one(-x)
            return 2

        claim = ax.Theorem(spec=two, requires=positive, ensures=equals_two)
        report = ax.verify(claim.on(invalid))
        self.assertEqual(report.status, "UNKNOWN")
        self.assertFalse(report.composition_checked)
