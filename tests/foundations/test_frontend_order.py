"""Normalizing inequalities must preserve the order of partial operands."""

import unittest

from axiom.backends.exact import evaluate
from axiom.core import REAL, Var, obligations
from axiom.frontends.python import lower_calls, lower_with_spans
from axiom.frontends.tracing import capture


def greater(x, y):
    return 1 / x > 1 / y


def greater_equal(x, y):
    return 1 / x >= 1 / y


def left(x):
    return x


def right(x):
    return x


def compare_calls(x, y):
    return left(x) > right(y)


class FrontendOrder(unittest.TestCase):
    def test_call_order(self):
        seen = []

        def record(fn, formal, actual):
            seen.append(fn)
            return formal

        lower_calls(compare_calls, (Var("x", REAL), Var("y", REAL)), record)
        self.assertEqual(seen, [left, right])

    def test_partial_operands(self):
        x, y = Var("x", REAL), Var("y", REAL)
        for fn in (greater, greater_equal):
            tree = lower_with_spans(fn, (x, y))
            for body in (tree.expr, capture(fn, (x, y)).body):
                first, second = obligations(body)
                self.assertFalse(evaluate(first, {x: 0, y: 1}))
                self.assertFalse(evaluate(second, {x: 1, y: 0}))
                for a, b in ((1, 2), (2, 1), (1, 1)):
                    self.assertEqual(evaluate(body, {x: a, y: b}), fn(a, b))
