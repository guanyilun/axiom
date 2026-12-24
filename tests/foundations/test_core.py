"""Construction contracts for each consumer of the shared mathematical IR."""

import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction

import axiom as ax
from axiom.core import (
    BOOL,
    INT,
    REAL,
    Binary,
    Constant,
    Expr,
    Let,
    Linear,
    Matrix,
    Power,
    ProbabilitySpace,
    Quantifier,
    Random,
    Require,
    Unary,
    Var,
    Vector,
    fold,
    free_vars,
    obligations,
    substitute,
)
from axiom.transforms import simplify

zero = Constant(0)
one = Constant(1)


class Sorts(unittest.TestCase):
    def test_literal(self):
        self.assertEqual(Constant(0.1).value, Fraction.from_float(0.1))
        self.assertNotEqual(Constant(0.1), Constant(Fraction(1, 10)))
        with self.assertRaises(TypeError):
            Constant(True)
        with self.assertRaises(ValueError):
            Constant(float("nan"))

    def test_type_errors(self):
        for invalid in (
            lambda: Vector(True),
            lambda: Matrix(2, 3, True),
            lambda: Binary("add", Var("x", Vector(2)), Var("y", Vector(3))),
            lambda: Binary("eq", zero, Constant(0, INT)),
            lambda: Binary("add", Constant(True, BOOL), one),
            lambda: Binary("unknown", zero, one),
            lambda: Require(zero, one),
            lambda: bool(one),
        ):
            with self.assertRaises(TypeError):
                invalid()

    def test_space_is_preserved_through_predicates_and_binders(self):
        a = Var("a", Random(REAL, ProbabilitySpace()))
        b = Var("b", Random(REAL, ProbabilitySpace()))
        pa, pb = Binary("eq", a, a), Binary("eq", b, b)
        self.assertEqual(Require(pa, a).sort, a.sort)
        for invalid in (
            lambda: Require(pb, a),
            lambda: Binary("and", pa, pb),
            lambda: Binary("add", Unary("expect", a), Unary("expect", b)),
            lambda: Let(Var("z", a.sort), a, pb),
            lambda: Quantifier("forall", a, pb),
            lambda: Binary("and", Quantifier("exists", a, pa), pb),
        ):
            with self.assertRaisesRegex(TypeError, "probability space"):
                invalid()

    def test_observation_model(self):
        space = ProbabilitySpace()
        vec = Vector("n")
        x, w, a = Var("x", vec), Var("w", vec), Var("a", REAL)
        noise = Var("noise", Random(vec, space))
        y = Binary("add", Binary("mul", a, x), noise)
        self.assertEqual(y.sort, noise.sort)
        self.assertEqual(Binary("add", noise, noise).sort, noise.sort)
        wx = Binary("mul", w, x)
        num = Unary("sum", Binary("mul", wx, y))
        den = Unary("sum", Binary("mul", wx, x))
        estimate = Binary("div", num, den)
        mean = Unary("expect", estimate)
        self.assertIs(mean.sort, REAL)
        self.assertEqual(
            obligations(mean), (Binary("ne", den, zero), Unary("integrable", estimate))
        )
        other = Var("noise", Random(vec, ProbabilitySpace()))
        with self.assertRaises(TypeError):
            Binary("add", other, noise)
        with self.assertRaises(TypeError):
            Binary("div", one, num)


class Bindings(unittest.TestCase):
    def test_same_name_different_variables(self):
        x, y = Var("x", REAL), Var("x", REAL)
        self.assertNotEqual(x, y)
        with self.assertRaises(FrozenInstanceError):
            x.sort = INT
        i = Var("x", INT)
        claim = Quantifier("forall", x, Binary("eq", i, Constant(0, INT)))
        self.assertEqual(free_vars(claim), {i})
        with self.assertRaises(TypeError):
            substitute(claim, {i: x})

    def test_capture_and_shadowing(self):
        x, y = Var("x", REAL), Var("x", REAL)
        q = Quantifier("forall", y, Binary("eq", x, y))
        with self.assertRaisesRegex(ValueError, "capture"):
            substitute(q, {x: y})
        self.assertEqual(substitute(q, {y: one}), q)
        self.assertEqual(substitute(q, {Var("unused", REAL): y}), q)
        self.assertEqual(free_vars(substitute(q, {x: one})), set())

    def test_power_preserves_partial_base(self):
        x = Var("x", REAL)
        base = Binary("div", one, x)
        power = Power(base, 0)
        self.assertEqual(obligations(power), obligations(base))
        self.assertEqual(
            substitute(power, {x: zero}), Power(Binary("div", one, zero), 0)
        )
        for exponent in (-1, True, 1.5):
            with self.assertRaises(TypeError):
                Power(x, exponent)

    def test_let_scopes_definedness(self):
        x = Var("x", REAL)
        body = Binary("div", one, x)
        bound = Let(x, zero, body)
        self.assertEqual(obligations(bound), (Let(x, zero, Binary("ne", x, zero)),))
        self.assertFalse(free_vars(obligations(bound)[0]))
        self.assertEqual(
            obligations(Let(x, Binary("div", one, zero), one)),
            (Binary("ne", zero, zero),),
        )
        with self.assertRaises(TypeError):
            Let(x, x, one)

    def test_quantifier_requires_total_body(self):
        x = Var("x", REAL)
        body = Binary("eq", Binary("div", one, x), zero)
        for kind in ("exists", "forall"):
            claim = Quantifier(kind, x, body)
            self.assertEqual(
                obligations(claim), (Quantifier("forall", x, Binary("ne", x, zero)),)
            )
            self.assertFalse(free_vars(obligations(claim)[0]))


class Rewrites(unittest.TestCase):
    def test_cancellation_has_no_unchecked_constructor(self):
        x = Var("x", REAL)
        term = Binary("div", x, x)
        check = Binary("ne", x, zero)
        self.assertEqual(obligations(term), (check,))
        result = simplify(term)
        self.assertEqual(result, Require(check, one))
        self.assertEqual(simplify(result), result)
        self.assertEqual(obligations(result), (check,))
        self.assertEqual(free_vars(result), {x})
        self.assertEqual(
            obligations(substitute(result, {x: zero})), (Binary("ne", zero, zero),)
        )
        self.assertFalse(hasattr(result, "term"))

    def test_distinct_occurrences_and_unused_operands(self):
        x = Var("x", REAL)
        partial = Binary("div", one, x)
        both = Binary("add", partial, partial)
        self.assertEqual(obligations(both), obligations(partial) * 2)
        for e in (Binary("mul", zero, partial), Binary("div", partial, partial)):
            self.assertEqual(obligations(simplify(e)), obligations(e))

    def test_neutral_elements(self):
        x = Var("x", REAL)
        for a, b in ((x, one), (one, x), (zero, one), (one, zero)):
            self.assertEqual(
                simplify(Binary("add", a, b)),
                one if zero in (a, b) else Binary("add", a, b),
            )
        self.assertEqual(simplify(Binary("mul", one, x)), x)
        self.assertEqual(simplify(Binary("add", x, zero)), x)
        self.assertEqual(simplify(Binary("mul", x, one)), x)

    def test_shared_subexpression_stays_shared(self):
        x = Var("x", REAL)
        node = Binary("add", x, zero)
        for _ in range(18):
            node = Binary("mul", node, node)
        self.assertEqual(free_vars(node), {x})
        self.assertEqual(obligations(node), ())
        simplified = simplify(node)
        replaced = substitute(node, {x: one})
        for tree in [simplified, replaced]:
            self.assertIs(tree.left, tree.right)

    def test_operators_are_core_nodes(self):
        space = ax.Space("X")
        a = ax.LinearOperator("A", space, space)
        b = ax.LinearOperator("B", space, space)
        result = ax.columns(ax.inv(a).T, a)
        self.assertIsInstance(result, Expr)
        self.assertEqual(result.sort, Linear(space, result.domain))
        self.assertEqual(result.obligations(), (a,))
        self.assertEqual(ax.LinearOperator("A", space, space), a)
        self.assertEqual(substitute(result, {a: b}), ax.columns(ax.inv(b).T, b))
        self.assertEqual(fold(ax.inv(a) @ a, lambda node, args: 1 + sum(args)), 4)
        u = ax.vector("u", space)
        entry = ax.scalar(u.T @ u)
        self.assertIs(entry.sort, REAL)
        self.assertIs(Binary("mul", entry, one).sort, REAL)
        with self.assertRaises(TypeError):
            substitute(result, {a: u})
