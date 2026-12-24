"""One guarded weighted least-squares program for Lean, rationals and JAX."""

import argparse
from fractions import Fraction
from importlib.resources import files
from pathlib import Path

from axiom.backends.exact import evaluate
from axiom.backends.lean import definitions
from axiom.core import Require, Var, Vector
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from axiom.numerical import ScalarPolicy, lower
from axiom.program import Program
from axiom.real_proofs import IMPORTS
from axiom.tools.error_bounds import analyze
from examples.fit_execution import execution_model
from examples.least_squares import fit, positive


def weighted_fit(implementation=fit):
    inputs = tuple(Var(name, Vector("n")) for name in ("x", "y", "w"))
    guard = capture(positive, inputs)
    estimate = capture(implementation, inputs)
    return Program(inputs, Require(guard.body, estimate.body))


def _source(program):
    proof = Path(__file__).with_name("WeightedFit.lean").read_text()
    return IMPORTS + definitions(program.body, program.inputs) + proof


def _rounding_source(plan):
    """Prove the error formula for all lengths, conditional on local rounding."""
    source = _source(plan.source)
    source += Path(__file__).with_name("FitError.lean").read_text()
    source += files("axiom").joinpath("proofs/Rounding.lean").read_text()
    source += execution_model(plan)
    source += Path(__file__).with_name("RoundedFit.lean").read_text()
    return source


def verify_rounding(plan):
    return run_lean(_rounding_source(plan), "roundedFit")


def verify_budget(plan, data, limit=None):
    """Independently replay the numeric bound for a small concrete input."""
    analysis = analyze(plan, *data)
    if limit is None:
        limit = analysis.result.error
    if type(limit) not in (int, Fraction):
        raise TypeError("expected an exact rational limit")

    def real(q):
        q = Fraction(q)
        return f"(({q.numerator} : ℝ) / {q.denominator})"

    n = plan.shapes[0][0]
    vectors = ["![" + ", ".join(real(v) for v in row) + "]" for row in analysis.inputs]
    source = _rounding_source(plan)
    source += f"""
theorem concreteBound (g a b z : ℝ)
    (execution : FitExecution {n} {vectors[0]} {vectors[1]} {vectors[2]}
      {real(analysis.unit_roundoff)} g a b z) :
    |z - result {n} {vectors[0]} {vectors[1]} {vectors[2]}| ≤ {real(limit)} := by
  have estimate := roundedFit {vectors[0]} {vectors[1]} {vectors[2]}
    {real(analysis.unit_roundoff)} g a b z (by norm_num) execution
    (by norm_num [budget, curvature, Fin.sum_univ_succ])
  apply estimate.2.2.2.trans
  norm_num [result, budget, curvature, crossTerm, Fin.sum_univ_succ]
#print axioms concreteBound
"""
    return run_lean(source, "concreteBound")


def verify(program, *, error_bound=False):
    source = _source(program)
    if error_bound:
        source += Path(__file__).with_name("FitError.lean").read_text()
        return run_lean(source, "fitError")
    return run_lean(source, "weightedFit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jax", action="store_true", help="also run the float32 kernel"
    )
    args = parser.parse_args()
    program = weighted_fit()
    for label, bound in [
        ("Minimum and normal equation", False),
        ("Conditional error bound", True),
    ]:
        report = verify(program, error_bound=bound)
        print(label, report.status)
        if report.status != "PROVED":
            raise RuntimeError(report.diagnostics)

    data = ((1, 2), (3, 5), (1, 1))
    exact = evaluate(program.body, dict(zip(program.inputs, data, strict=True)))
    print("Exact estimate", exact)
    plan = lower(program, ScalarPolicy(), n=len(data[0]))
    proof = verify_budget(plan, data)
    print("Local rounding model and concrete error bound", proof.status)
    if proof.status != "PROVED":
        raise RuntimeError(proof.diagnostics)
    analysis = analyze(plan, *data)
    (division,) = analysis.divisions
    print("Denominator budget", float(division.denominator.error))
    print("Numerator budget", float(division.numerator.error))
    print("Division budget", float(division.division_error))
    print("Conditional absolute error bound", float(analysis.result.error))
    if args.jax:
        import jax.numpy as jnp

        from axiom.backends.jax_program import build

        kernel = build(plan)
        valid, result = kernel(*(jnp.asarray(v, dtype=jnp.float32) for v in data))
        if not valid:
            raise ValueError("invalid numerical estimate")
        print("JAX float32 estimate", float(result))
        observed = abs(Fraction(float(result)) - exact)
        print("Observed absolute error", float(observed))
        if observed > analysis.result.error:
            raise ValueError("observed error exceeds the conditional bound")


if __name__ == "__main__":
    main()
