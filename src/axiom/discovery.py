"""Bounded conjecture generation and exact screening before Lean verification."""

from dataclasses import dataclass, replace
from itertools import combinations

from .capture import Program
from .contracts import Contract, Int, Predicate, equal
from .grid import cases
from .ir import ONE, Expr, zero
from .lean import Report, verify
from .proposals import _PredicateContext
from .terms import sort_of, walk
from .witness import find_counterexample


@dataclass(frozen=True)
class Finding:
    query: Contract
    report: Report
    conditions: tuple[Predicate, ...] = ()
    example: dict | None = None

    @property
    def status(self):
        return self.report.status


def _properties(program):
    out = program.expression
    if isinstance(out, Expr):
        yield (
            "zero",
            program.property(lambda *xs: equal(out, zero(out.domain, out.codomain))),
        )
        if out.domain == out.codomain:
            yield "self_adjoint", program.property(lambda *xs: equal(out, out.T))
    elif isinstance(out, Int) or type(out) is int:
        yield "zero", program.property(lambda *xs: equal(out, 0))
        yield "nonnegative", program.property(lambda *xs: Predicate("≤", (0, out)))
    for i, x in enumerate(program.inputs):
        if sort_of(x) != sort_of(out):
            continue
        yield f"equals:{x.name}", program.property(lambda *xs, x=x: equal(out, x))

        def twice(*args, i=i):
            inputs = list(args[:-1])
            inputs[i] = out
            return equal(program(*inputs), out)

        yield f"idempotent:{x.name}", program.property(twice)


def _conjectures(program, proposer):
    out = program.expression
    anchors = ()
    if isinstance(out, Expr):
        anchors = (zero(out.domain, out.codomain), out.T)
    elif isinstance(out, Int) or type(out) is int:
        anchors = (0,)
    vocabulary = _PredicateContext(program._contract(), anchors)
    context = vocabulary.context()
    context["output"] = vocabulary._terms.index(out)
    context["definedness"] = [vocabulary._encode(p) for p in program.definedness]
    proposals = proposer(context)
    if type(proposals) is not dict:
        raise TypeError("expected a dictionary of named conjectures")
    for name, proposal in proposals.items():
        if type(proposal) is not dict:
            raise TypeError("expected a JSON predicate")
        claim = vocabulary._decode(proposal)
        if out not in walk(claim) or (
            claim.op == "=" and claim.args[0] == claim.args[1]
        ):
            raise ValueError("expected a nontrivial conjecture about the output")
        yield name, program.property(lambda *xs, claim=claim: claim)


def discover(
    program,
    *,
    properties=None,
    templates=None,
    proposer=None,
    dimensions=None,
    fixed=None,
    values=(-1, 0, 1),
    limit=256,
):
    """Check type-directed conjectures. Require exact support for proofs."""
    if not isinstance(program, Program):
        raise TypeError("expected a captured program")
    queries = dict(_properties(program))
    builtins = set(queries)
    if properties is not None:
        if isinstance(properties, str):
            properties = (properties,)
        queries = {name: queries[name] for name in properties}

    def add(name, query):
        if type(name) is not str or not name or name in builtins or name in queries:
            raise ValueError("expected a unique, nonempty property name")
        queries[name] = query

    if templates is not None:
        for name, ensures in templates.items():
            add(name, program.property(ensures))
    if proposer is not None:
        for name, query in _conjectures(program, proposer):
            add(name, query)
    findings = {}
    dimensions = {} if dimensions is None else dimensions
    points = list(
        cases(program.inputs, dimensions, fixed=fixed, values=values, limit=limit)
    )
    for name, query in queries.items():
        example = None
        for env in points:
            status = query.check(env, dimensions)
            if status == "REFUTED":
                result = find_counterexample(query, dimensions=dimensions, fixed=env)
                break
            if status == "CHECKED" and example is None:
                example = env
        else:
            result = (
                verify(query)
                if example is not None
                else Report("UNKNOWN", "", "No satisfying example on this grid")
            )
        findings[name] = Finding(query, result, example=example)
    return findings


def _atoms(query):
    # Products already present in the graph suggest ordinary or weighted
    # orthogonality. No knowledge of the algorithm or variable names is needed.
    for term in walk(query.output):
        if (
            isinstance(term, Expr)
            and term.op == "mul"
            and term.domain == term.codomain == ONE
            and not term.obligations()
        ):
            yield equal(term, zero(ONE, ONE))
    integers = [x for x in query.inputs if isinstance(x, Int)]
    for x in integers:
        yield x >= 0
        yield x <= 0
        yield x > 0
        yield x < 0
    for x, y in combinations(integers, 2):
        yield x <= y
        yield y <= x
        yield x < y
        yield y < x


def _total(p):
    return not any(isinstance(t, Expr) and t.op in ("solve", "inv") for t in walk(p))


def sufficient_conditions(
    query,
    *,
    dimensions=None,
    fixed=None,
    values=(-1, 0, 1),
    limit=256,
    max_terms=2,
    max_attempts=8,
    minimize=True,
):
    """Find a Lean-proved restriction with a concrete exact satisfying example.

    Try the original claim first, then total domain requirements and up to
    max_terms additional predicates. Only Lean attempts count toward max_attempts.
    """
    if not isinstance(query, Contract):
        raise TypeError("expected a captured property")
    if type(max_terms) is not int or max_terms < 0:
        raise ValueError("max_terms must be a nonnegative integer")
    if type(max_attempts) is not int or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer")
    dimensions = {} if dimensions is None else dimensions
    points = []
    good = set()
    for env in cases(query.inputs, dimensions, fixed=fixed, values=values, limit=limit):
        status = query.check(env, dimensions)
        if status == "OUTSIDE_PRECONDITION":
            continue
        if status == "CHECKED":
            good.add(len(points))
        points.append(env)
    if not good:
        return Finding(
            query, Report("UNKNOWN", "", "No satisfying example on this grid")
        )

    domain = tuple(
        p
        for p in query.defined
        if p not in query.requires and p not in query.ensures and _total(p)
    )
    excluded = {*query.requires, *domain, *query.ensures}
    atoms = tuple(dict.fromkeys(p for p in _atoms(query) if p not in excluded))

    def support(p):
        test = replace(query, requires=(), defined=(), ensures=(p,))
        return {
            i
            for i, env in enumerate(points)
            if test.check(env, dimensions) == "CHECKED"
        }

    supports = {p: support(p) for p in (*domain, *atoms)}

    def proposals():
        yield ()
        if domain:
            yield domain
        for size in range(1, min(max_terms, len(atoms)) + 1):
            for extra in combinations(atoms, size):
                yield (*domain, *extra)

    checked = {}

    def attempt(added):
        if added in checked:
            return checked[added]
        if len(checked) >= max_attempts:
            return None
        remaining = set(range(len(points)))
        for p in added:
            remaining.intersection_update(supports[p])
        if not remaining or not remaining <= good:
            return None
        candidate = replace(query, requires=(*query.requires, *added))
        proof = verify(candidate)
        checked[added] = (
            Finding(candidate, proof, added, points[min(remaining)])
            if proof.status == "PROVED"
            else None
        )
        return checked[added]

    for added in proposals():
        best = attempt(added)
        if best is not None:
            if minimize:
                # Only a new proof can justify dropping an inferred assumption.
                for p in added:
                    smaller = tuple(q for q in best.conditions if q != p)
                    best = attempt(smaller) or best
            return best
        if len(checked) >= max_attempts:
            break
    return Finding(
        query,
        Report(
            "UNKNOWN", "", f"No condition certified in {len(checked)} Lean attempts"
        ),
    )
