from __future__ import annotations

import os
import unittest

import axiom as ax


def positive_control(x):
    return x > 0


@ax.spec
def subtract_pair(x: ax.Real, y: ax.Real):
    return x - y


@ax.implements(subtract_pair)
def subtract_pair_impl(x, y):
    return x - y


@ax.spec
def call_subtract(x: ax.Real, y: ax.Real):
    return subtract_pair(x, y)


@ax.implements(call_subtract)
def call_subtract_ok(x, y):
    return subtract_pair_impl(x, y)


@ax.implements(call_subtract)
def call_subtract_swapped(x, y):
    return subtract_pair_impl(y, x)


@ax.spec
def guarded_identity_control(x: ax.Real):
    return x


@ax.implements(guarded_identity_control, requires=positive_control)
def guarded_identity_control_impl(x):
    return x


@ax.implements(guarded_identity_control)
def ignores_guarded_call(x):
    _unused = guarded_identity_control_impl(x)
    return x


@ax.spec
def ratio_self_control(x: ax.Real):
    return x / x


@ax.implements(ratio_self_control)
def ratio_self_unguarded(x):
    return 1


@ax.implements(ratio_self_control, requires=positive_control)
def ratio_self_guarded(x):
    return 1


@ax.spec
def square_control(x: ax.Real):
    return x * x


def nonnegative_control(x, result):
    return 0 <= result


def negative_control(x, result):
    return result < 0


@ax.implements(square_control, requires=positive_control)
def positive_square_control(x):
    return x * x


unrestricted_square_claim = ax.Theorem(spec=square_control, ensures=nonnegative_control)
restricted_square_claim = ax.Theorem(
    spec=square_control, requires=positive_control, ensures=nonnegative_control
)
false_square_claim = ax.Theorem(spec=square_control, ensures=negative_control)


@ax.spec
def sum_goal_control(x: ax.Real, y: ax.Real):
    return x + y


@ax.implements(sum_goal_control)
def sum_goal_impl(x, y):
    return y + x


@ax.spec
def altered_sum_goal_control(x: ax.Real, y: ax.Real):
    return x - y


@ax.spec
def unseen_rational_split(x: ax.Real):
    return (x + 2) / x


@ax.implements(unseen_rational_split, requires=positive_control)
def unseen_rational_split_ok(x):
    return 1 + 2 / x


@ax.implements(unseen_rational_split, requires=positive_control)
def unseen_rational_split_bad(x):
    return 1 + 1 / x


@ax.theorem
def shared_noise_control(a: ax.Real, noise: ax.Random[ax.Real]):
    ax.assume(ax.expect(noise) == 0)
    return ax.expect(a + noise + noise) == a


@ax.theorem
def duplicate_noise_product_control(noise: ax.Random[ax.Real]):
    ax.assume(ax.expect(noise) == 0)
    return ax.expect(noise * noise) == 0


@ax.theorem
def two_noise_product_control(x: ax.Random[ax.Real], y: ax.Random[ax.Real]):
    ax.assume(ax.expect(x) == 0)
    ax.assume(ax.expect(y) == 0)
    return ax.expect(x * y) == 0


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class ControlOracle(unittest.TestCase):
    def test_swapped_arguments_are_not_proved(self):
        self.assertEqual(ax.verify(call_subtract_ok).status, "PROVED")
        wrong = ax.verify(call_subtract_swapped)
        self.assertEqual(wrong.status, "REFUTED")
        self.assertEqual(wrong.counterexample, {"x": 1, "y": 2})

    def test_dropped_guards_are_not_proved(self):
        self.assertEqual(ax.verify(ratio_self_guarded).status, "PROVED")
        self.assertEqual(ax.verify(ratio_self_unguarded).status, "UNKNOWN")
        unused = ax.verify(ignores_guarded_call)
        self.assertEqual(unused.status, "UNKNOWN")
        self.assertEqual(unused.steps[0].status, "PROVED")
        self.assertEqual(
            ax.verify(unrestricted_square_claim.on(positive_square_control)).status,
            "UNKNOWN",
        )
        self.assertEqual(
            ax.verify(restricted_square_claim.on(positive_square_control)).status,
            "PROVED",
        )

    def test_changed_helper_is_rechecked(self):
        @ax.spec
        def identity_control(x: ax.Real):
            return x

        @ax.implements(identity_control)
        def correct_helper(x):
            return x

        @ax.implements(identity_control)
        def wrong_helper(x):
            return x + 1

        selected_helper = correct_helper

        @ax.implements(identity_control)
        def caller_control(x):
            return selected_helper(x)

        session = ax.Session()
        self.assertEqual(session.verify(caller_control).status, "PROVED")
        selected_helper = wrong_helper
        report = session.verify(caller_control)
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual(report.steps[0].status, "REFUTED")
        self.assertEqual(report.steps[0].counterexample, {"x": 1})

    def test_altered_goal_is_not_accepted_or_cached(self):
        session = ax.Session()
        self.assertEqual(session.verify(sum_goal_impl).status, "PROVED")
        self.assertTrue(session.verify(sum_goal_impl).reused)
        original = sum_goal_impl.__axiom_impl__
        try:
            sum_goal_impl.__axiom_impl__ = altered_sum_goal_control
            wrong = session.verify(sum_goal_impl)
            self.assertEqual(wrong.status, "REFUTED")
            self.assertFalse(wrong.reused)
        finally:
            sum_goal_impl.__axiom_impl__ = original

    def test_false_claim_is_not_proved(self):
        self.assertEqual(ax.verify(false_square_claim).status, "UNKNOWN")

    def test_duplicate_noise_is_shared_not_independent(self):
        self.assertEqual(ax.verify(shared_noise_control).status, "PROVED")
        single = ax.verify(duplicate_noise_product_control)
        self.assertEqual(single.status, "UNKNOWN")
        self.assertIn("(x0 ω) * (x0 ω)", single.source)
        self.assertEqual(ax.verify(two_noise_product_control).status, "UNKNOWN")

    def test_unseen_alternative_to_least_squares(self):
        self.assertEqual(ax.verify(unseen_rational_split_ok).status, "PROVED")
        self.assertEqual(ax.verify(unseen_rational_split_bad).status, "UNKNOWN")
