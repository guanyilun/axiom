"""Translate the supported weighted quotient instruction graph to Lean premises."""

from axiom.numerical import NumericalProgram


def execution_model(plan: NumericalProgram) -> str:
    """Only model a guarded quotient of three triple-product reductions."""
    plan.validate()
    names = ("x", "y", "w")
    if len(plan.shapes) != 3 or any(len(s) != 1 for s in plan.shapes):
        raise ValueError("expected three vectors")
    visited = set()

    def operands(slot, op):
        if slot < len(names):
            raise ValueError(f"expected {op}, got an input")
        step = plan.instructions[slot - len(names)]
        if step.op != op:
            raise ValueError(f"expected {op}, got {step.op}")
        visited.add(slot)
        return step.args

    def dot(slot, result):
        (product,) = operands(slot, "sum")
        pair, last = operands(product, "mul")
        # Local error is relative to the exact product, invariant to operand order.
        if pair < len(names):
            pair, last = last, pair
        first, second = operands(pair, "mul")
        if max(first, second, last) >= len(names):
            raise ValueError("expected three vector inputs to a reduction")
        return f"Rounding.Dot u {names[first]} {names[second]} {names[last]} Finset.univ {result}"

    guard, quotient = operands(plan.output, "require")
    zero, test = operands(guard, "lt")
    operands(zero, "literal")
    if plan.instructions[zero - len(names)].exact_literal != 0:
        raise ValueError("expected a strict positive guard")
    numerator, denominator = operands(quotient, "div")
    hypotheses = [dot(test, "g"), dot(denominator, "a"), dot(numerator, "b")]
    if len(visited) != len(plan.instructions):
        raise ValueError("unmodeled instructions in the numerical program")
    return (
        """
def FitExecution (n : ℕ) (x y w : Fin n → ℝ) (u g a b z : ℝ) : Prop :=
  """
        + " ∧\n  ".join([*hypotheses, "Rounding.Local u (b / a) z"])
        + "\n"
    )
