"""Shape-directed operator rewrites with a separately checkable Lean certificate."""

from dataclasses import dataclass, replace
from functools import cache

from ..contracts import Contract, Int, equal, invertible
from ..core import ONE, Entry, Operator, walk
from ..lean import Report, check_contract
from .rewrites import Application, Rewrite, alternatives


@dataclass(frozen=True)
class Plan:
    output: Operator | Entry | Int | int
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
            return Operator(
                "scale_rows", (left.args[0], right), right.domain, right.codomain
            )
        if right.op == "diagonal":
            rules.append("scale_cols")
            return Operator(
                "scale_cols", (left, right.args[0]), left.domain, left.codomain
            )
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
    if isinstance(term, Entry):
        term = term.args[0]
    return (
        tuple(map(invertible, term.obligations())) if isinstance(term, Operator) else ()
    )


def _size(term):
    return sum(1 for _ in walk(term))


def search(output, neighbors, max_candidates):
    """Bounded breadth-first search shared by both mathematical frontends."""
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    paths = {output: ()}
    queue = [output]
    for current in queue:
        if len(queue) >= max_candidates:
            break
        for step in neighbors(current):
            candidate = step.result
            if candidate not in paths:
                paths[candidate] = (*paths[current], step)
                queue.append(candidate)
                if len(queue) >= max_candidates:
                    break
    return paths


def plan(
    inputs,
    output=None,
    *,
    rules=(),
    requires=(),
    max_candidates=32,
    cost=None,
    optimize=False,
):
    """Explore checked equalities breadth first, then optionally lower operators."""
    rules = tuple(rules)
    if output is None and hasattr(inputs, "__axiom_impl__"):
        from .array_rewrites import plan_array

        if optimize or requires:
            raise TypeError("array plans take premises from the implementation")
        return plan_array(inputs, (), rules, max_candidates=max_candidates, cost=cost)
    facts, paths = operator_paths(output, rules, requires, max_candidates)
    result = min(paths, key=cost or _size)
    return operator_plan(
        inputs, output, result, facts, paths[result], optimize or not rules
    )


def operator_paths(output, rules, requires, max_candidates):
    if any(
        not isinstance(rule, Rewrite) or rule.proof.status != "PROVED" for rule in rules
    ):
        raise TypeError("expected registered rewrites")
    facts = tuple(dict.fromkeys((*requires, *_defined(output))))
    return facts, search(
        output,
        lambda node: alternatives(node, rules, facts) if rules else (),
        max_candidates,
    )


def operator_plan(inputs, output, result, facts, applications, lower):
    applied = tuple(step.name for step in applications)
    if lower and isinstance(result, (Operator, Entry)):
        result, lowered = _lower(result)
        applied += lowered
    certificate = Contract(
        tuple(inputs), result, facts, _defined(result), (equal(result, output),)
    )
    return Plan(result, applied, certificate, applications)
