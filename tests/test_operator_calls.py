import os
import unittest

import axiom as ax
from examples.composed_mapmaker import composed_mapmaker
from examples.mapmaker import P, W, admissible, d, m, objective, optimal
from examples.normal_equations import least_squares


@ax.spec
def normal(P, W):
    return P.T @ W @ P


@ax.implements(normal)
def reassociated(P, W):
    return P.T @ (W @ P)


@ax.implements(objective)
def weighted_score(x, d, P, W):
    r = d - P @ x
    return ax.scalar(r.T @ (W @ r))


def same(x, result):
    return ax.equal(x, result)


class Trace(unittest.TestCase):
    def test_recursion(self):
        @ax.verified(ensures=same)
        def loop(x):
            return loop(x)

        with self.assertRaisesRegex(ValueError, "recursive"):
            ax.verify(loop, P)

    def test_undeclared_argument_even_when_discarded(self):
        @ax.verified(ensures=same)
        def identity(x):
            return x

        @ax.verified(ensures=same)
        def bad(x):
            identity(W)
            return x

        with self.assertRaisesRegex(ValueError, "undeclared"):
            ax.verify(bad, P)
        self.assertEqual(bad(P), P)

    def test_unsupported_source(self):
        @ax.implements(normal)
        def branching(P, W):
            if P:
                raise AssertionError("should never run")
            return W

        self.assertEqual(ax.verify(branching, P, W).status, "UNSUPPORTED")
        self.assertEqual(ax.verify(reassociated, W, P).status, "UNSUPPORTED")


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Linked(unittest.TestCase):
    def test_mapmaker(self):
        report = ax.verify(composed_mapmaker, d, P, W, forall=(m,))
        self.assertEqual(report.status, "PROVED", report.diagnostics[:500])
        self.assertEqual(report.dependencies, (("solve_system", "PROVED"),))
        self.assertIn("have fact0 := helper0", report.source)

    def test_shared_helper_and_invalidation(self):
        @ax.verified(ensures=same)
        def good(x):
            return x

        @ax.verified(ensures=same)
        def bad(x):
            return x + x

        @ax.verified(ensures=same)
        def twice(x):
            return helper(helper(x=x))

        helper = good
        session = ax.Session()
        report = session.verify(twice, P)
        self.assertEqual(report.status, "PROVED", report.diagnostics[:500])
        self.assertEqual(report.source.count("theorem helper"), 1)
        self.assertTrue(session.verify(twice, P).reused)
        helper = bad
        self.assertEqual(session.verify(twice, P).status, "UNKNOWN")

    def test_discarded_requires(self):
        @ax.verified(requires=ax.invertible, ensures=same)
        def guarded(x):
            return x

        @ax.verified(ensures=same)
        def outer(x):
            guarded(x)
            return x

        self.assertEqual(ax.verify(outer, W).status, "UNKNOWN")
        self.assertEqual(ax.verify(outer, W, requires=ax.invertible).status, "PROVED")

    def test_discarded_helper_must_meet_its_own_contract(self):
        @ax.verified(ensures=same)
        def invalid(x):
            return x + x

        @ax.verified(ensures=same)
        def caller(x):
            invalid(x)
            return x

        self.assertEqual(ax.verify(caller, P).status, "UNKNOWN")

    def test_inverse_argument_even_if_callee_ignores_it(self):
        @ax.verified(ensures=lambda x, y, result: ax.equal(result, x))
        def first(x, y):
            return x

        @ax.verified(ensures=same)
        def caller(x):
            return first(x, ax.inv(x))

        self.assertEqual(ax.verify(caller, W).status, "UNKNOWN")
        self.assertEqual(ax.verify(caller, W, requires=ax.invertible).status, "PROVED")

    def test_source(self):
        session = ax.Session()
        for fn, args in ((reassociated, (P, W)), (weighted_score, (m, d, P, W))):
            report = session.verify(fn, *args)
            self.assertEqual(report.status, "PROVED", report.diagnostics[:500])
            self.assertTrue(session.verify(fn, *args).reused)

    def test_source_mapmaker(self):
        @ax.spec
        def reference(d, P, W):
            return ax.solve(P.T @ W @ P, P.T @ W @ d)

        @ax.implements(reference, requires=admissible, ensures=optimal)
        def implementation(d, P, W):
            weighted = P.T @ W
            return ax.inv(weighted @ P) @ (weighted @ d)

        report = ax.verify(implementation, d, P, W, forall=(m,), using=[least_squares])
        self.assertEqual(report.status, "PROVED", report.diagnostics[:500])
        self.assertIn(" ≤ ", report.source)

    def test_discarded_source_inverse(self):
        @ax.spec
        def original(A):
            return A

        @ax.implements(original)
        def unused(A):
            _tmp = ax.inv(A)
            return A

        self.assertEqual(ax.verify(unused, W).status, "UNKNOWN")
