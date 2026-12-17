import os
import unittest

import axiom as ax
from axiom.lean import run_lean
from axiom.modular import _calls
from axiom.operator_calls import trace_graph
from examples.transform_contracts import A, B, S, c, filtered, pipeline, roundtrip


def same(x, r):
    return ax.equal(r, x)


class PrimitiveContracts(unittest.TestCase):
    def test_inline_model_has_no_assumed_fact(self):
        model = ax.capture(pipeline, A, S, B, c)
        self.assertEqual(model.expression, S @ (A @ (S @ (B @ c))))
        self.assertFalse(model.assumptions)
        self.assertFalse(model.definedness)

    def test_primitive_is_not_a_verified_root(self):
        with self.assertRaisesRegex(TypeError, "pipeline"):
            ax.verify(roundtrip, A, S, c)

    def test_total_leaf_only(self):
        @ax.primitive(ensures=same)
        def discarded(x):
            ax.inv(x)
            return x

        @ax.primitive(ensures=same)
        def nested(x):
            return discarded(x)

        @ax.verified(ensures=same)
        def wrapper(x):
            return model(x)

        model = discarded
        with self.assertRaisesRegex(ValueError, "total"):
            ax.verify(wrapper, B)
        model = nested
        with self.assertRaisesRegex(TypeError, "leaves"):
            ax.verify(wrapper, B)

    def test_each_actual_argument(self):
        @ax.verified(ensures=lambda A, S, B, c, r: ax.equal(r, B @ c))
        def repeated(A, S, B, c):
            first = filtered(A, S, B, c)
            filtered(A, S, B, c)
            return roundtrip(A, S, first)

        proofs = trace_graph(repeated, (A, S, B, c), None, None, (), _calls)
        root = proofs[-1]
        self.assertEqual([call.laws for call in root.calls], [(0,), (0,), (1,)])
        first = A @ (S @ (B @ c))
        self.assertEqual(root.laws[1].ensures, (ax.equal(A @ (S @ first), first),))


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Linked(unittest.TestCase):
    def test_nested_and_cached(self):
        with ax.Session() as session:
            r = session.verify(pipeline, A, S, B, c)
            self.assertEqual(r.status, "CONDITIONAL", r.diagnostics[:500])
            self.assertEqual(
                r.dependencies, (("roundtrip", "ASSUMED"), ("filtered", "CONDITIONAL"))
            )
            self.assertEqual(
                [s.proof.status for s in r.steps],
                ["ASSUMED", "PROVED", "CONDITIONAL", "PROVED", "CONDITIONAL"],
            )
            (law,) = r.external_laws
            self.assertEqual(law.name, "roundtrip")
            self.assertEqual(law.ensures, (ax.equal(A @ (S @ (B @ c)), B @ c),))
            self.assertIn("(law0 :", r.source)
            checked = run_lean(r.source, "program")
            self.assertEqual(checked.status, "PROVED", checked.diagnostics[:500])
            again = session.verify(pipeline, A, S, B, c)
            self.assertTrue(again.reused)
            self.assertEqual(again.status, "CONDITIONAL")
            self.assertEqual(again.external_laws, r.external_laws)

    def test_caller_must_establish_guard(self):
        @ax.primitive(
            requires=ax.invertible,
            ensures=lambda x, r: (ax.equal(r, x), ax.invertible(r)),
        )
        def external(x):
            return x.T

        @ax.verified(ensures=same)
        def use(x):
            return external(x)

        with ax.Session() as session:
            self.assertEqual(session.verify(use, B).status, "UNKNOWN")
            r = session.verify(use, B, requires=ax.invertible)
            self.assertEqual(r.status, "CONDITIONAL", r.diagnostics[:500])
            self.assertEqual(r.external_laws[0].requires, (ax.invertible(B),))
            self.assertEqual(
                r.external_laws[0].ensures, (ax.equal(B.T, B), ax.invertible(B.T))
            )
