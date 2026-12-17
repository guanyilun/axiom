"""Shape-directed operator rewrites with a separately checkable Lean certificate."""

from dataclasses import dataclass, replace
from functools import cache

from .contracts import Contract, Int, equal, invertible
from .ir import ONE, Expr, Scalar
from .lean import Report, check_contract
from .rewrites import Application, Rewrite, alternatives
from .terms import walk


@dataclass(frozen=True)
class Plan:
    output: Expr | Scalar | Int | int
    rules: tuple[str, ...]
    certificate: Contract
    applications: tuple[Application, ...] = ()

    def verify(self) -> Report:
        return check_contract(self.certificate, applications=self.applications)


def _lower(output):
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

    return rewrite(output), tuple(rules)


def _defined(term):
    if isinstance(term, Scalar):
        term = term.args[0]
    return tuple(map(invertible, term.obligations())) if isinstance(term, Expr) else ()


def _size(term):
    return sum(1 for _ in walk(term))


def plan(
    inputs,
    output,
    *,
    rules=(),
    requires=(),
    max_candidates=32,
    cost=_size,
    optimize=False,
):
    """Explore checked equalities breadth first, then optionally lower operators."""
    rules = tuple(rules)
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if any(
        not isinstance(rule, Rewrite) or rule.proof.status != "PROVED" for rule in rules
    ):
        raise TypeError("expected registered rewrites")
    facts = tuple(dict.fromkeys((*requires, *_defined(output))))
    paths = {output: ()}
    queue = [output]
    for current in queue:
        if len(queue) >= max_candidates or not rules:
            break
        for step in alternatives(current, rules, facts):
            candidate = step.result
            if candidate not in paths:
                paths[candidate] = (*paths[current], step)
                queue.append(candidate)
                if len(queue) >= max_candidates:
                    break
    result = min(queue, key=cost)
    applications = paths[result]
    applied = tuple(step.name for step in applications)
    if (optimize or not rules) and isinstance(result, (Expr, Scalar)):
        result, lowered = _lower(result)
        applied += lowered
    certificate = Contract(
        tuple(inputs), result, facts, _defined(result), (equal(result, output),)
    )
    return Plan(result, applied, certificate, applications)
