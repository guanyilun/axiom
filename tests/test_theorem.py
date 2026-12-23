import os
import unittest

import axiom as ax
import axiom.numpy as anp


@ax.spec
def square(x: ax.Real):
    return x**2


def nonnegative(x, result):
    return 0 <= result


def positive(x):
    return x > 0


@ax.implements(square)
def product(x):
    return x * x


claim = ax.Theorem(spec=square, ensures=nonnegative)


class Theorems(unittest.TestCase):
    def test_independent_claim(self):
        self.assertIsNone(claim.implementation)
        self.assertIs(claim.on(product).implementation, product)
        self.assertIsNone(claim.implementation)
        self.assertEqual(square(-3), 9)
        with self.assertRaises(TypeError):
            ax.Theorem(spec=product, ensures=nonnegative)
        with self.assertRaises(TypeError):
            ax.verify(claim, requires=positive)

    def test_wrong_spec(self):
        @ax.spec
        def other(x: ax.Real):
            return x

        with self.assertRaises(TypeError):
            ax.Theorem(spec=other, ensures=nonnegative).on(product)

    def test_implementation_in_predicate(self):
        def circular(x, result):
            return result == product(x)

        result = ax.verify(ax.Theorem(spec=square, ensures=circular))
        self.assertEqual(result.status, "UNSUPPORTED")


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_reuse_and_failed_dependency(self):
        @ax.implements(square)
        def wrong(x):
            return x * x + 1

        session = ax.Session()
        first = session.verify(claim)
        self.assertEqual(first.status, "PROVED", first.diagnostics)
        self.assertNotIn(" ∧ ", first.source)
        second = session.verify(claim.on(product))
        self.assertEqual(second.status, "PROVED", second.diagnostics)
        self.assertEqual(second.dependencies, (("product", "PROVED"),))
        self.assertFalse(first.composition_checked)
        self.assertTrue(second.composition_checked)
        # The composition certificate is new, so the complete result is not reused.
        self.assertFalse(second.reused)
        again = session.verify(claim.on(product))
        self.assertEqual(again.status, "PROVED", again.diagnostics)
        self.assertTrue(again.reused)
        self.assertTrue(again.composition_checked)
        failed = session.verify(claim.on(wrong))
        self.assertEqual(failed.status, "UNKNOWN")
        self.assertEqual(failed.dependencies, (("wrong", "REFUTED"),))

    def test_guard_must_follow(self):
        @ax.implements(square, requires=positive)
        def restricted(x):
            return x * x

        report = ax.verify(claim.on(restricted))
        self.assertEqual(report.steps[0].status, "PROVED")
        self.assertNotEqual(report.status, "PROVED")

    def test_false_claim(self):
        def negative(x, result):
            return result < 0

        report = ax.verify(ax.Theorem(spec=square, ensures=negative))
        self.assertNotEqual(report.status, "PROVED")


@ax.spec
def clipped(x: ax.Real):
    return anp.minimum(anp.maximum(x, 0), 1)


def in_unit_interval(x, result):
    return 0 <= result <= 1


def chained_unit_interval(x, result):
    return 0 <= result <= 1


def below_input(x, result):
    return 0 <= result <= x


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class ConjunctivePostconditions(unittest.TestCase):
    def test_each_part_is_a_goal(self):
        for ensures, expected in (
            (in_unit_interval, "PROVED"),
            (chained_unit_interval, "PROVED"),
            (below_input, "UNKNOWN"),
        ):
            claim = ax.Theorem(spec=clipped, ensures=ensures)
            self.assertEqual(ax.Session().verify(claim).status, expected, ensures)
