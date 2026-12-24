"""Bounded conjecture generation and exact screening before Lean verification."""

from dataclasses import dataclass, replace
from itertools import combinations

from ..capture import Program
from ..contracts import Contract, Int, Predicate, equal
from ..core import ONE, Operator, sort_of, walk, zero
from ..lean import Report
from ..verification import verify
from .grid import cases
from .proposals import _EXPRESSIONS, _PredicateContext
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
    if isinstance(out, Operator):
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


def conjectures(program, proposer):
    """Build named contracts from a data-only proposer without running Lean."""
    if not isinstance(program, Program):
        raise TypeError("expected a captured program")
    queries = {}
    out = program.expression
    anchors = ()
    if isinstance(out, Operator):
        anchors = (zero(out.domain, out.codomain), out.T)
    elif isinstance(out, Int) or type(out) is int:
        anchors = (0,)
    vocabulary = _PredicateContext(program._contract(), anchors)
    context = vocabulary.context()
    context["output"] = vocabulary._terms.index(out)
    context["definedness"] = [vocabulary._encode(p) for p in program.definedness]
    context["expressions"] = list(_EXPRESSIONS)
    proposals = proposer(context)
    if type(proposals) is not dict:
        raise TypeError("expected a dictionary of named conjectures")
    for name, proposal in proposals.items():
        if type(proposal) is not dict:
            raise TypeError("expected a JSON predicate")
        query = program.property(
            lambda *xs, proposal=proposal: vocabulary._decode(
                proposal, expressions=True
            )
        )
        (claim,) = query.ensures
        if out not in walk(claim) or (
            claim.op == "=" and claim.args[0] == claim.args[1]
        ):
            raise ValueError("expected a nontrivial conjecture about the output")
        if type(name) is not str or not name:
            raise ValueError("expected a nonempty property name")
        queries[name] = query
    return queries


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
        for name, query in conjectures(program, proposer).items():
            add(name, query)
    dimensions = {} if dimensions is None else dimensions
    points = list(
        cases(program.inputs, dimensions, fixed=fixed, values=values, limit=limit)
    )
    return {name: _screen(query, points, dimensions) for name, query in queries.items()}


def _screen(query, points, dimensions):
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
    return Finding(query, result, example=example)


def _atoms(query):
    # Products already present in the graph suggest ordinary or weighted
    # orthogonality. No knowledge of the algorithm or variable names is needed.
    for term in walk(query.output):
        if (
            isinstance(term, Operator)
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
    return not any(
        isinstance(t, Operator) and t.op in ("solve", "inv") for t in walk(p)
    )


def _domain(query):
    return tuple(
        p
        for p in query.defined
        if p not in query.requires and p not in query.ensures and _total(p)
    )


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

    domain = _domain(query)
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


def _refinements(query, witness):
    yield from _atoms(query)
    # Try cuts at the observed failure, including thresholds absent from the IR.
    for x in query.inputs:
        if isinstance(x, Int):
            yield x > witness[x.name]
            yield x < witness[x.name]
    columns = [x for x in query.inputs if isinstance(x, Operator) and x.domain == ONE]
    for x, y in combinations(columns, 2):
        if x.codomain == y.codomain:
            yield equal(x.T @ y, zero(ONE, ONE))


def _feedback(query, witness, dimensions, suggest):
    vocabulary = _PredicateContext(query, (0,))
    context = vocabulary.context()
    context.update(
        expressions=list(_EXPRESSIONS),
        output=vocabulary._terms.index(query.output),
        goals=[vocabulary._encode(p) for p in query.ensures],
        definedness=[vocabulary._encode(p) for p in query.defined],
        dimensions=dict(dimensions),
        counterexample={
            name: value
            if type(value) is int
            else [[str(entry) for entry in row] for row in value.tolist()]
            for name, value in witness.items()
        },
    )
    proposal = suggest(context)
    if proposal is None:
        return
    if type(proposal) is not dict:
        raise TypeError("expected a JSON predicate or None")
    yield vocabulary._decode(proposal, expressions=True)


def refine(
    query,
    *,
    dimensions=None,
    fixed=None,
    values=(-1, 0, 1),
    limit=256,
    max_rounds=3,
    suggest=None,
):
    """Return a trace of checked conjectures, adding guards after refutations."""
    if not isinstance(query, Contract):
        raise TypeError("expected a captured property")
    if type(max_rounds) is not int or max_rounds < 0:
        raise ValueError("max_rounds must be a nonnegative integer")
    dimensions = {} if dimensions is None else dimensions
    points = list(
        cases(query.inputs, dimensions, fixed=fixed, values=values, limit=limit)
    )
    history = [_screen(query, points, dimensions)]
    for _ in range(max_rounds):
        last = history[-1]
        if last.status != "REFUTED":
            break
        witness = last.report.counterexample
        current = last.query
        domain = _domain(current)
        proposals = (
            _refinements(current, witness)
            if suggest is None
            else _feedback(current, witness, dimensions, suggest)
        )
        passing = [env for env in points if current.check(env, dimensions) == "CHECKED"]
        if not passing:
            break
        # Retain as many observed successes as possible. Every added guard
        # must exclude the latest checked failure and preserve a success.
        best = None
        count = 0
        for guard in proposals:
            if not _total(guard):
                raise ValueError("refinement conditions must be total")
            if guard in (*current.requires, *domain, *current.ensures):
                continue
            test = replace(current, requires=(), defined=(), ensures=(guard,))
            if test.check(witness, dimensions) != "REFUTED":
                continue
            score = sum(test.check(env, dimensions) == "CHECKED" for env in passing)
            if score > count:
                best, count = guard, score
        if best is None:
            break
        added = (*last.conditions, *domain, best)
        candidate = replace(query, requires=(*query.requires, *added))
        history.append(
            replace(_screen(candidate, points, dimensions), conditions=added)
        )
    return tuple(history)
