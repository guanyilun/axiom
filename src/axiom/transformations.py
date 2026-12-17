"""Shape-directed operator rewrites with a separately checkable Lean certificate."""

from dataclasses import dataclass, replace
from functools import cache

from .contracts import Contract, equal, invertible
from .ir import ONE, Expr, Scalar
from .lean import Report, run_lean


@dataclass(frozen=True)
class Plan:
    output: Expr | Scalar
    rules: tuple[str, ...]
    certificate: Contract

    def verify(self) -> Report:
        return run_lean(self.certificate.lean(), "program")


def plan(inputs, output):
    """Reassociate column applications before lowering diagonal products."""
    rules = []

    def product(left, right):
        if left.op == "diagonal":
            rules.append("scale_rows")
            return Expr(
                "scale_rows", (left.args[0], right), right.domain, right.codomain
            )
        if right.op == "diagonal":
            rules.append("scale_cols")
            return Expr("scale_cols", (left, right.args[0]), left.domain, left.codomain)
        return left @ right

    @cache
    def rewrite(node):
        if node.op == "mul":
            left, right = node.args
            if right.domain == ONE and left.op == "mul":
                # Keep the chain intact until the trailing vector is applied.
                a, b = left.args
                rules.append("associate_vector")
                return rewrite(a @ (b @ right))
            return product(rewrite(left), rewrite(right))
        return replace(node, args=tuple(map(rewrite, node.args))) if node.args else node

    result = rewrite(output)
    original = output.args[0] if isinstance(output, Scalar) else output
    optimized = result.args[0] if isinstance(result, Scalar) else result
    # Lean's matrix inverse is total. Check definedness transfer explicitly
    # alongside result equality before using the new solve or inverse.
    certificate = Contract(
        inputs,
        result,
        tuple(map(invertible, original.obligations())),
        tuple(map(invertible, optimized.obligations())),
        (equal(result, output),),
    )
    return Plan(result, tuple(rules), certificate)
