"""Lemmas that users add to the proof search."""

import os
import unittest

import axiom as ax
from axiom.lemmas import Using, instances
from examples.normal_equations import (
    H,
    L,
    P,
    W,
    X,
    b,
    d,
    least_squares,
    variance,
    x,
    y,
)

LEAN = unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
definite, semidefinite = ax.positive_definite, ax.positive_semidefinite
M = P.T @ W @ P
Y = ax.Space("Y")
Q = ax.LinearOperator("Q", X, Y)
G = ax.LinearOperator("G", X, X)


def claim(goal, *requires):
    inputs = tuple(
        dict.fromkeys(
            t
            for p in (*requires, goal)
            for t in ax.walk(p)
            if t in (P, W, H, L, G, Q, d, b, x, y)
        )
    )
    return ax.contract(
        lambda *xs: xs[0],
        *inputs,
        requires=(lambda *_: requires) if requires else None,
        ensures=lambda *_: goal,
    )


def variance_of(precision, weight=1):
    return ax.scalar(weight * (b.T @ ax.solve(precision, b)))


def package(name, *inputs, **fields):
    result = ax.Package("example")
    fn = lambda *_: ax.Lemma(**fields)
    fn.__name__ = name
    result.lemma(*inputs)(fn)
    return result


# A true lemma that the search cannot use without its condition, and a false one.
wrong = package(
    "wrong",
    H,
    L,
    b,
    requires=(semidefinite(H), definite(L)),
    ensures=variance_of(L) <= variance_of(H + L),
)


class Statements(unittest.TestCase):
    def found(self, lemmas, *goals, facts=()):
        using = Using(lemmas.lemmas)
        return [i.arguments for i in instances(using, goals, dict.fromkeys(facts))]

    def test_operators_and_sizes(self):
        lemma = package("square", Q, ensures=semidefinite(Q.T @ Q))
        self.assertEqual(self.found(lemma, semidefinite(P.T @ P)), [(P,)])
        # The sizes have to agree as well.
        self.assertEqual(self.found(lemma, semidefinite(P.T @ W @ P)), [])

    def test_products_match_in_any_grouping(self):
        lemma = package("moved", H, L, x, ensures=ax.equal(H @ (L @ x), L @ (H @ x)))
        goal = ax.equal((G @ L) @ x, y)
        self.assertIn((G, L, x), self.found(lemma, goal))
        # An input can stand for several factors.
        goal = ax.equal(G @ L @ G @ x, y)
        self.assertIn((G @ L, G, x), self.found(lemma, goal))

    def test_inputs_found_in_the_facts(self):
        lemma = package(
            "through", G, x, y, requires=ax.equal(G @ y, x), ensures=definite(G)
        )
        facts = (ax.equal(H @ b, y),)
        self.assertEqual(self.found(lemma, definite(H), facts=facts), [(H, y, b)])
        self.assertEqual(self.found(lemma, definite(L), facts=facts), [])

    def test_declarations(self):
        lemmas = ax.Package("p")
        lemmas.lemma(G)(self.good)
        self.assertEqual([s.name for s in lemmas.lemmas], ["p.good"])
        self.assertIn("p.good", str(lemmas))
        with self.assertRaisesRegex(ValueError, "already"):
            lemmas.lemma(G)(self.good)
        with self.assertRaisesRegex(TypeError, "ax.Lemma"):
            lemmas.lemma(G)(definite)
        with self.assertRaises(TypeError):
            lemmas.lemma(G, proof="sorry")
        with self.assertRaisesRegex(ValueError, "undeclared"):
            package("open", G, ensures=definite(H))
        for name in ("", None):
            with self.assertRaises(TypeError):
                ax.Package(name)

    @staticmethod
    def good(G):
        return ax.Lemma(requires=definite(G), ensures=definite(ax.inv(G)))

    def test_using(self):
        for using in (least_squares, ["least_squares"], [least_squares.lemmas[0]]):
            with self.assertRaises(TypeError):
                ax.verify(variance, using=using)
            with self.assertRaises(TypeError):
                ax.Session(using=using)
        other = package("wrong", G, ensures=definite(G))
        with self.assertRaisesRegex(ValueError, "two different lemmas"):
            ax.Session(using=[wrong, other])

        @ax.spec
        def twice(x: ax.Real):
            return x + x

        @ax.implements(twice)
        def double(x):
            return 2 * x

        with self.assertRaisesRegex(TypeError, "operators"):
            ax.verify(double, using=[least_squares])


@LEAN
class Proofs(unittest.TestCase):
    def check(self, status, *args, **kwargs):
        report = ax.verify(*args, **kwargs)
        self.assertEqual(report.status, status, report.diagnostics[:800])
        return report

    def test_template(self):
        for name, report in least_squares.verify().items():
            self.assertEqual(report.status, "PROVED", name)
        self.check("UNKNOWN", variance)
        report = self.check("PROVED", variance, using=[least_squares])
        self.assertEqual(report.lemmas, ("least_squares.smaller_variance",))
        self.assertIn("theorem lemma0", report.source)

    def test_conclusions_combine(self):
        # The lemma gives the first of two steps to the bound.
        goal = variance_of(M + L) <= 1
        given = (semidefinite(W), definite(L))
        report = self.check(
            "PROVED",
            claim(goal, *given, variance_of(L) <= 1),
            using=[least_squares],
        )
        self.assertEqual(len(report.lemmas), 1)
        self.check(
            "UNKNOWN",
            claim(goal, *given, variance_of(L) <= 2),
            using=[least_squares],
        )

    def test_false_claims(self):
        for goal, *given in (
            (variance_of(M + L, 2) <= variance_of(L), semidefinite(W), definite(L)),
            (variance_of(L) <= variance_of(M + L), semidefinite(W), definite(L)),
            # Nothing says that the data have a positive weight.
            (variance_of(M + L) <= variance_of(L), definite(L), ax.invertible(M + L)),
        ):
            with self.subTest(goal=str(goal)):
                self.check("UNKNOWN", claim(goal, *given), using=[least_squares])

    def test_false_lemma(self):
        goal = variance_of(L) <= variance_of(M + L)
        report = self.check(
            "UNKNOWN", claim(goal, semidefinite(W), definite(L)), using=[wrong]
        )
        self.assertIn("could not prove the lemma example.wrong", report.diagnostics)
        # A lemma that is not needed does no harm.
        report = self.check(
            "PROVED", claim(semidefinite(M), semidefinite(W)), using=[wrong]
        )
        self.assertEqual(report.lemmas, ())

    def test_false_step(self):
        lemmas = package(
            "steps",
            G,
            requires=definite(G),
            steps=ax.equal(G, 2 * G),
            ensures=definite(G),
        )
        self.assertEqual(lemmas.verify()["steps"].status, "UNKNOWN")

    def test_functions_and_sessions(self):
        def fewer(H, L, b, result):
            return result <= variance_of(L)

        def valid(H, L, b):
            return semidefinite(H), definite(L)

        def value(H, L, b):
            return ax.scalar(b.T @ solution(H + L, b))

        @ax.verified(
            requires=lambda A, b: ax.invertible(A),
            ensures=lambda A, b, r: ax.equal(r, ax.solve(A, b)),
        )
        def solution(A, b):
            return ax.solve(A, b)

        with_package = ax.verified(
            value, requires=valid, ensures=fewer, using=[least_squares]
        )
        report = self.check("PROVED", with_package, H, L, b)
        self.assertEqual(report.lemmas, ("least_squares.smaller_variance",))
        without = ax.verified(value, requires=valid, ensures=fewer)
        self.check("UNKNOWN", without, H, L, b)
        packages = (p for p in [least_squares])
        self.check("PROVED", without, H, L, b, using=packages)
        with ax.Session(using=[least_squares]) as session:
            for reused in (False, True):
                report = session.verify(without, H, L, b)
                self.assertEqual(report.status, "PROVED", report.diagnostics[:800])
                self.assertEqual(report.reused, reused)

    def test_proposed_facts(self):
        goal = ax.injective(M + L)  # not found by the search
        bound = variance_of(M + L) <= variance_of(L)
        both = ax.contract(
            lambda P, W, L, b: P,
            P,
            W,
            L,
            b,
            requires=lambda *_: (semidefinite(W), definite(L)),
            ensures=lambda *_: (bound, goal),
        )
        proof = ax.Proof(self.check("UNKNOWN", both, using=[least_squares]))
        self.assertEqual(proof.propose(bound).status, "PROVED")
        found = {g.expression: g.status for g in proof.check().obligations}
        self.assertEqual(found[bound], "PROVED")
