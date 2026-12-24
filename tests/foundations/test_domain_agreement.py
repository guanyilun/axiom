"""Replay small exact evaluations in Lean, including hidden strict conditions."""

import os
import unittest

from axiom.backends.exact import DomainError, evaluate
from axiom.backends.lean import definitions
from axiom.core import REAL, Binary, Constant, Let, Power, Require, Var
from axiom.lean import run_lean
from axiom.real_proofs import IMPORTS


class DomainAgreement(unittest.TestCase):
    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_exact_results_and_domain(self):
        x, local = Var("x", REAL), Var("x", REAL)
        one, zero = Constant(1), Constant(0)
        reciprocal = Binary("div", one, x)
        guarded = Require(Binary("lt", zero, x), reciprocal)
        expressions = (
            Let(local, reciprocal, one),
            Let(local, Binary("sub", x, one), Binary("div", one, local)),
            Power(reciprocal, 0),
            Require(Binary("lt", reciprocal, one), x),
            Let(local, guarded, Binary("mul", local, x)),
        )
        units, goals = [IMPORTS], []
        for i, expr in enumerate(expressions):
            name = f"Case{i}"
            units.append(f"namespace {name}\n{definitions(expr, (x,))}end {name}")
            for point in (-2, -1, 0, 1, 2):
                defined = f"{name}.defined ({point})"
                try:
                    answer = evaluate(expr, {x: point})
                except DomainError:
                    goals.append(f"(¬ {defined})")
                else:
                    expected = f"({answer.numerator} : ℝ) / {answer.denominator}"
                    goals.append(f"({defined} ∧ {name}.result ({point}) = {expected})")
        names = ", ".join(
            f"Case{i}.defined, Case{i}.result" for i in range(len(expressions))
        )
        units.append(
            "theorem agreement : "
            + " ∧\n".join(goals)
            + f" := by\n  norm_num [{names}]\n#print axioms agreement"
        )
        report = run_lean("\n".join(units), "agreement")
        self.assertEqual(report.status, "PROVED", report.diagnostics[-1100:])
