"""Conditions at each entry of vectors of every length n.

CLAIMS states programs over vectors x, y and reals c, d. Each layer checks them:
both frontends agree on exact points, and Lean proves the true claims for every
n and leaves the false or undefined ones unproved.
"""

import linecache
import os
import unittest
from fractions import Fraction
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom.backends.exact import DomainError, evaluate
from axiom.core import (
    BOOL,
    REAL,
    Binary,
    Constant,
    Entrywise,
    Mask,
    Pointwise,
    Unary,
    Var,
    Vector,
    obligations,
    substitute,
)
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.lean import run_lean

F = Fraction
INPUTS = (
    Var("x", Vector("n")),
    Var("y", Vector("n")),
    Var("c", REAL),
    Var("d", REAL),
)
POSITIVE = "anp.all(x > 0)"
BOTH = "anp.all(x > 0) & anp.all(y > 0)"

# (name, reference, implementation, guard, whether Lean proves it)
CLAIMS = (
    # Partial functions: the condition holds at every entry.
    ("log_exp", "x", "anp.exp(anp.log(x))", POSITIVE, True),
    ("log_exp_unguarded", "x", "anp.exp(anp.log(x))", None, False),
    ("log_exp_weak", "x", "anp.exp(anp.log(x))", "anp.all(x >= 0)", False),
    ("log_exp_some", "x", "anp.exp(anp.log(x))", "anp.any(x > 0)", False),
    ("log_exp_sum", "x", "anp.exp(anp.log(x))", "anp.sum(x) > 0", False),
    (
        "log_product",
        "anp.sum(anp.log(x)) + anp.sum(anp.log(y))",
        "anp.sum(anp.log(x * y))",
        BOTH,
        True,
    ),
    (
        "log_product_unguarded",
        "anp.sum(anp.log(x)) + anp.sum(anp.log(y))",
        "anp.sum(anp.log(x * y))",
        POSITIVE,
        False,
    ),
    ("sqrt_square", "x", "anp.sqrt(x) * anp.sqrt(x)", "anp.all(x >= 0)", True),
    ("sqrt_square_unguarded", "x", "anp.sqrt(x) * anp.sqrt(x)", None, False),
    ("log_shifted", "anp.log(1 + x * x)", "anp.log(x * x + 1)", None, True),
    # Division by a vector.
    ("quotient", "x", "x * y / y", "anp.all(y != 0)", True),
    ("quotient_unguarded", "x", "x * y / y", None, False),
    ("quotient_positive", "x", "x * y / y", BOTH, True),
    ("quotient_sum", "anp.sum(x)", "anp.sum(x * y / y)", "anp.all(y != 0)", True),
    ("inverse", "anp.sum(1 / x)", "anp.sum(x / (x * x))", POSITIVE, True),
    ("discarded", "c", "0 * anp.sum(1 / x) + c", None, False),
    # Selection by a mask.
    ("abs", "anp.abs(x)", "anp.where(x < 0, -x, x)", None, True),
    ("maximum", "anp.maximum(x, y)", "anp.where(x > y, x, y)", None, True),
    ("maximum_wrong", "anp.maximum(x, y)", "anp.where(x > y, y, x)", None, False),
    ("selected_sum", "anp.sum(x)", "anp.sum(anp.where(x > c, x, x))", None, True),
    (
        "split_sum",
        "anp.sum(x)",
        "anp.sum(anp.where(x > c, x, 0)) + anp.sum(anp.where(x > c, 0, x))",
        None,
        True,
    ),
    # Where evaluates both branches, so the guard cannot protect log.
    ("where_strict", "x", "anp.where(x > 0, anp.exp(anp.log(x)), x)", None, False),
    ("where_guard", "x", "anp.where(x > 0, x, c)", POSITIVE, True),
    # Connectives.
    (
        "de_morgan",
        "anp.where(~((x > c) & (y > c)), x, y)",
        "anp.where((x <= c) | (y <= c), x, y)",
        None,
        True,
    ),
    (
        "de_morgan_wrong",
        "anp.where(~((x > c) & (y > c)), x, y)",
        "anp.where((x <= c) & (y <= c), x, y)",
        None,
        False,
    ),
    (
        "exclusive",
        "anp.where(anp.logical_xor(x > 0, y > 0), 1, 0)",
        "anp.where((x > 0) & (y <= 0) | (x <= 0) & (y > 0), 1, 0)",
        None,
        True,
    ),
    ("equal_entries", "x", "anp.where(x == y, y, x)", None, True),
    # all and any as values.
    (
        "all_any",
        "anp.where(anp.all(x > 0), c, d)",
        "anp.where(anp.any(x <= 0), d, c)",
        None,
        True,
    ),
    (
        "all_any_wrong",
        "anp.where(anp.all(x > 0), c, d)",
        "anp.where(anp.any(x > 0), c, d)",
        None,
        False,
    ),
    # Guards on scalars and vectors together.
    ("mixed", "x / c", "x * y / (y * c)", "anp.all(y > 0) & (c > 0)", True),
    ("mixed_missing", "x / c", "x * y / (y * c)", "anp.all(y > 0)", False),
)

POINTS = (
    ((F(1), F(4)), (F(2), F(1)), F(1), F(3)),
    ((F(-1), F(4)), (F(2), F(-3)), F(0), F(3)),
    ((F(0),), (F(0),), F(-1), F(2)),
    ((), (), F(1), F(2)),
)


def _function(name, body):
    source = f"def {name}(x, y, c, d):\n    return {body}\n"
    return _load(name, source)[name]


def _load(name, source):
    path = f"<axiom-conditions-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    scope = {"ax": ax, "anp": anp}
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope


def _pair(name, reference, implementation, guard):
    """The claim as @ax.spec and @ax.implements source."""
    requires = "" if guard is None else ", requires=guard"
    return _load(
        name,
        f"""
def guard(x, y, c, d):
    return {guard}

@ax.spec
def reference(x: ax.Vector["n"], y: ax.Vector["n"], c: ax.Real, d: ax.Real):
    return {reference}

@ax.implements(reference{requires})
def implementation(x, y, c, d):
    return {implementation}
""",
    )["implementation"]


def _value(program, point):
    try:
        return evaluate(program.body, dict(zip(INPUTS, point, strict=True)))
    except DomainError:
        return "undefined"


def _program(name, text):
    return None if text is None else capture(_function(name, text), INPUTS)


class Core(unittest.TestCase):
    def setUp(self):
        self.x, self.y, self.c, _ = INPUTS

    def test_sorts(self):
        x, y, c = self.x, self.y, self.c
        mask = Entrywise("lt", x, c)
        self.assertEqual(mask.sort, Mask("n"))
        self.assertIs(Unary("all", mask).sort, BOOL)
        self.assertEqual(Unary("not", mask).sort, Mask("n"))
        self.assertEqual(Pointwise("where", (mask, c, c)).sort, Vector("n"))
        self.assertEqual(Binary("div", c, y).sort, Vector("n"))
        # Two whole vectors are equal or not: one predicate.
        self.assertIs(Binary("eq", x, y).sort, BOOL)

    def test_masks_are_not_numbers(self):
        x, y, c = self.x, self.y, self.c
        mask = Entrywise("lt", x, c)
        for build in (
            lambda: Binary("add", mask, mask),
            lambda: Binary("mul", mask, c),
            lambda: Unary("sum", mask),
            lambda: Unary("neg", mask),
            lambda: Unary("all", x),
            lambda: Entrywise("lt", c, c),
            lambda: Entrywise("lt", mask, c),
            lambda: Entrywise("and", mask, x),
            lambda: Entrywise("eq", x, Var("z", Vector(3))),
            lambda: Pointwise("exp", (mask,)),
            lambda: Pointwise("where", (x, x, y)),
            lambda: Pointwise("where", (Var("m", Mask(2)), x, y)),
        ):
            with self.assertRaises(TypeError):
                build()

    def test_obligations(self):
        x, y, c = self.x, self.y, self.c
        zero = Constant(0)
        for node, expected in (
            (Pointwise("log", (x,)), Entrywise("lt", zero, x)),
            (Binary("div", x, y), Entrywise("ne", y, zero)),
            (Binary("div", c, y), Entrywise("ne", y, zero)),
        ):
            self.assertEqual(obligations(node), (Unary("all", expected),))
        self.assertEqual(obligations(Binary("div", x, c)), (Binary("ne", c, zero),))

    def test_substitution(self):
        x, y, c = self.x, self.y, self.c
        node = Unary("all", Entrywise("lt", x, c))
        self.assertEqual(substitute(node, {x: y}), Unary("all", Entrywise("lt", y, c)))


class Layers(unittest.TestCase):
    def test_frontends_agree(self):
        for name, reference, implementation, guard, proved in CLAIMS:
            texts = [t for t in (reference, implementation, guard) if t is not None]
            programs = []
            for text in texts:
                f = _function(name, text)
                traced, read = capture(f, INPUTS), from_source(f, INPUTS)
                for point in POINTS:
                    self.assertEqual(_value(traced, point), _value(read, point), name)
                programs.append(traced)
            if not proved:
                continue
            # A claim marked true holds at every point its guard admits.
            for point in POINTS:
                if guard is None or _value(programs[2], point):
                    value = _value(programs[1], point)
                    self.assertNotEqual(value, "undefined", (name, point))
                    self.assertEqual(value, _value(programs[0], point), (name, point))

    def test_empty_vector(self):
        x = INPUTS[0]
        for text, expected in (("anp.all(x > 0)", True), ("anp.any(x > 0)", False)):
            program = capture(_function("empty", text), INPUTS)
            self.assertIs(evaluate(program.body, {x: ()}), expected)

    def test_python_and_needs_scalars(self):
        f = _function("vector_and", "x > 0 and y > 0")
        with self.assertRaises(TypeError):
            from_source(f, INPUTS)

    def test_plain_python(self):
        self.assertTrue(anp.all((True, True)))
        self.assertFalse(anp.any(()))


@unittest.skipUnless(find_spec("jax") and find_spec("numpy"), "requires JAX")
class Execution(unittest.TestCase):
    def test_kernels_match_exact_values(self):
        import numpy as np

        for name, reference, implementation, guard, _ in CLAIMS:
            kernel = ax.jit(_pair(name, reference, implementation, guard))
            program = _program(name, implementation)
            for point in POINTS:
                x, y, c, d = point
                args = (
                    np.array([float(v) for v in x]),
                    np.array([float(v) for v in y]),
                    np.float64(c),
                    np.float64(d),
                )
                expected = _value(program, point)
                valid, value = kernel.checked(*args)
                self.assertEqual(bool(valid), expected != "undefined", (name, point))
                if expected != "undefined":
                    np.testing.assert_allclose(
                        np.asarray(value), np.array(expected, float), atol=1e-6
                    )


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_claims(self):
        chosen = os.getenv("AXIOM_CONDITIONS", "").split(",")
        for name, reference, implementation, guard, proved in CLAIMS:
            if chosen != [""] and name not in chosen:
                continue
            with self.subTest(name):
                report = ax.verify(
                    _program(name, implementation),
                    against=_program(name, reference),
                    requires=_program(name, guard),
                )
                expected = "PROVED" if proved else "UNKNOWN"
                self.assertEqual(report.status, expected, report.diagnostics[-1500:])

    def test_meaning(self):
        # A statement written by hand, checked against the generated programs.
        report = ax.verify(
            _program("meaning", "anp.where(x > c, anp.log(x), d) / y"),
            against=_program("meaning_ref", "anp.where(x > c, anp.log(x), d) / y"),
            requires=_program("meaning_guard", BOTH),
        )
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1500:])
        independent = run_lean(
            report.source
            + """
theorem meaning (n : ℕ) (x y : Fin n → ℝ) (c d : ℝ) :
    (G0.result n x y c d ↔ (∀ i, 0 < x i) ∧ ∀ i, 0 < y i) ∧
    (P0.defined n x y c d ↔ (∀ i, 0 < x i) ∧ ∀ i, y i ≠ 0) ∧
    ∀ i, (c < x i → P0.result n x y c d i = Real.log (x i) / y i) ∧
      (¬ c < x i → P0.result n x y c d i = d / y i) := by
  refine ⟨Iff.rfl, Iff.rfl, fun i => ⟨fun h => ?_, fun h => ?_⟩⟩
  · simp [P0.result, h]
  · simp [P0.result, h]
#print axioms meaning
""",
            "meaning",
        )
        self.assertEqual(independent.status, "PROVED", independent.diagnostics[-1500:])

    def test_source_claims(self):
        for name, reference, implementation, guard, proved in CLAIMS:
            if name not in ("log_product", "log_product_unguarded", "quotient"):
                continue
            report = ax.verify(_pair(name, reference, implementation, guard))
            self.assertEqual(report.status, "PROVED" if proved else "UNKNOWN", name)
            self.assertEqual(report.scope, "source_equivalence")


if __name__ == "__main__":
    unittest.main()
