"""Model-independent proposals for intermediate facts in predicate proofs."""

import operator
from dataclasses import replace

from ..contracts import (
    Int,
    Predicate,
    contract,
    equal,
    injective,
    invertible,
    positive_definite,
    positive_entries,
    positive_semidefinite,
)
from ..core import Operator, diagonal, kind_of, shape_of, solve, sort_of, walk, zero
from ..lean import Report
from ..libraries import LeanLibrary, environment
from ..packages import prove

# The protocol accepts data only. Argument indices refer to the captured graph.
_OPERATIONS = {
    "equal": equal,
    "invertible": invertible,
    "positive_definite": positive_definite,
    "positive_entries": positive_entries,
    "positive_semidefinite": positive_semidefinite,
    "injective": injective,
    "le": operator.le,
    "lt": operator.lt,
}


def _matrix(x):
    if not isinstance(x, Operator):
        raise TypeError("expected an operator expression")
    return x


_EXPRESSIONS = {
    "add": operator.add,
    "sub": operator.sub,
    "matmul": operator.matmul,
    "transpose": lambda x: _matrix(x).T,
    "zero_like": lambda x: zero(_matrix(x).domain, x.codomain),
    "diagonal": diagonal,
    "solve": solve,
}


_NAMES = {
    "=": "equal",
    "unit": "invertible",
    "posdef": "positive_definite",
    "possemidef": "positive_semidefinite",
    "≤": "le",
    "<": "lt",
}


class _PredicateContext:
    """Shared term vocabulary for conjectures and intermediate proof steps."""

    def __init__(self, target, extra=()):
        self._target = target
        roots = (
            *target.inputs,
            target.output,
            *target.requires,
            *target.defined,
            *target.ensures,
            *extra,
        )
        self._terms = tuple(
            dict.fromkeys(
                term
                for root in roots
                for term in walk(root)
                if not isinstance(term, Predicate)
            )
        )

    def _encode(self, claim):
        return {
            "op": _NAMES.get(claim.op, claim.op),
            "args": [self._terms.index(arg) for arg in claim.args],
        }

    def context(self):
        """Return a JSON-compatible snapshot, including stable term indices."""
        terms = []
        for i, term in enumerate(self._terms):
            sort = sort_of(term)
            row = {
                "id": i,
                "kind": kind_of(sort),
                "shape": [s.name for s in shape_of(sort)],
            }
            if type(term) is int:
                row.update(op="integer", value=term)
            else:
                op = (
                    (term.name if term.args else "var")
                    if isinstance(term, Int)
                    else term.op
                )
                row.update(op=op, args=[self._terms.index(x) for x in term.args])
                if op == "var":
                    row["name"] = term.name
            terms.append(row)
        return {
            "terms": terms,
            "operations": list(_OPERATIONS),
            "assumptions": list(map(self._encode, self._target.requires)),
        }

    def _decode(self, proposal, *, expressions=False):
        if isinstance(proposal, Predicate):
            try:
                proposal = self._encode(proposal)
            except ValueError as exc:
                raise ValueError("use terms from the captured contract") from exc
        if type(proposal) is not dict or set(proposal) != {"op", "args"}:
            raise ValueError("expected a predicate or an object with op and args")
        op, args = proposal["op"], proposal["args"]
        if type(op) is not str or op not in _OPERATIONS:
            raise ValueError("unknown proof operation")
        remaining = 32

        def term(arg, depth=0):
            nonlocal remaining
            if type(arg) is int and 0 <= arg < len(self._terms):
                return self._terms[arg]
            if not expressions or type(arg) is not dict or set(arg) != {"op", "args"}:
                raise ValueError("expected term IDs from the current proof context")
            name, children = arg["op"], arg["args"]
            if type(name) is not str or name not in _EXPRESSIONS:
                raise ValueError("unknown expression operation")
            if type(children) is not list or len(children) > 2:
                raise ValueError("invalid expression arguments")
            if depth >= 8 or remaining <= 0:
                raise ValueError("expression exceeds construction budget")
            remaining -= 1
            return _EXPRESSIONS[name](*(term(child, depth + 1) for child in children))

        if type(args) is not list or len(args) > 2:
            raise ValueError("invalid predicate arguments")
        claim = _OPERATIONS[op](*(term(arg) for arg in args))
        if not isinstance(claim, Predicate):
            raise TypeError("proposal must construct a symbolic predicate")
        return claim


class Proof(_PredicateContext):
    """Check proposed facts, then replay them in the original theorem."""

    def __init__(self, report: Report):
        if not isinstance(report, Report) or report._contract is None:
            raise TypeError(
                "expected a verification report for a direct predicate contract"
            )
        self._report = report
        self._facts = report._derived
        super().__init__(report._contract, self._facts)

    @property
    def facts(self):
        return self._facts

    def context(self):
        return {
            **super().context(),
            "facts": list(map(self._encode, self._facts)),
            "goals": [
                {
                    "kind": g.kind,
                    "status": g.status,
                    "claim": self._encode(g.expression),
                }
                for g in self._report.obligations
            ],
        }

    def _environment(self):
        previous = self._report.environment
        if previous is None:
            return None
        lib = LeanLibrary(previous.project, previous.imports)
        return environment([lib], previous.theorems)

    def _prove(self, claim):
        return prove(claim, self._report._lemmas, self._environment(), self._facts)

    def propose(self, proposal) -> Report:
        """Check one fact. Failed attempts leave the accepted facts unchanged."""
        try:
            claim = self._decode(proposal)
            if claim in (*self._target.requires, *self._facts):
                raise ValueError("fact is already available")
            step = contract(
                lambda *xs: xs[0], *self._target.inputs, ensures=lambda *xs: claim
            )
        except (TypeError, ValueError) as exc:
            return Report("UNSUPPORTED", "", str(exc))
        step = replace(step, requires=self._target.requires)
        result = self._prove(step)
        if result.status == "PROVED":
            additions = [p for p in step.defined if p not in step.requires]
            self._facts = tuple(dict.fromkeys((*self._facts, *additions, claim)))
        return result

    def check(self) -> Report:
        """Reprove all accepted facts and the target in a single Lean theorem."""
        self._report = self._prove(self._target)
        return self._report

    def register_rewrite(self, name, *, direction="forward"):
        """Recheck the equality with these facts before making it a local rule."""
        from .rewrites import register_contract

        return register_contract(name, self._target, direction, self._facts)
