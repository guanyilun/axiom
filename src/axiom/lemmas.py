"""Find where the statement of a lemma applies to a goal.

A lemma holds for all operators of all sizes. Comparing its conclusion with the
terms of a goal says which operators to use it for. Nothing here is trusted: Lean
proves the lemma, and checks every use of it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from .contracts import Contract
from .core import ONE, DirectSum, Entry, Operator, kind_of, sort_of, walk
from .libraries import LeanTheorem

_INSTANCES = 60
_MATCHES = 20000


@dataclass(frozen=True)
class Statement:
    """A named lemma: its contract, and the facts that lead to its conclusion."""

    name: str
    contract: Contract
    steps: tuple = ()
    proof: LeanTheorem | None = None

    def __str__(self):
        c = self.contract
        given = ", ".join(map(_text, c.requires)) or "nothing"
        return f"{self.name}: given {given}, {', '.join(map(_text, c.ensures))}"


def _text(p):
    if len(p.args) == 2:
        return f"{_side(p.args[0])} {p.op} {_side(p.args[1])}"
    return f"{p.op}({p.args[0]})"


def _side(x):
    return str(x.args[0] if isinstance(x, Entry) else x)


@dataclass(frozen=True)
class Instance:
    """A lemma for given operators. ``statement`` has the sizes of the arguments."""

    statement: Statement
    arguments: tuple
    requires: tuple
    ensures: tuple


@dataclass
class Using:
    """The lemmas a proof may use, and a record of those that it does."""

    lemmas: tuple = ()
    prefix: str = "lemma"
    used: list = field(default_factory=list)
    limited: bool = False


@dataclass(frozen=True)
class Binding:
    """Operators for the inputs of a lemma and spaces for its spaces."""

    values: dict
    spaces: dict

    def space(self, pattern, actual) -> Binding | None:
        if pattern == ONE or isinstance(pattern, DirectSum):
            if type(pattern) is not type(actual) or pattern == ONE != actual:
                return None
            if pattern == ONE:
                return self
            left = self.space(pattern.left, actual.left)
            return left and left.space(pattern.right, actual.right)
        known = self.spaces.get(pattern)
        if known is None:
            return replace(self, spaces={**self.spaces, pattern: actual})
        return self if known == actual else None

    def value(self, pattern, actual) -> Binding | None:
        known = self.values.get(pattern)
        if known is None:
            return replace(self, values={**self.values, pattern: actual})
        return self if _grouped(known) == _grouped(actual) else None

    def shaped(self, pattern, actual) -> Binding | None:
        """Match the spaces of two operators."""
        if isinstance(pattern, Operator) != isinstance(actual, Operator):
            return None
        if not isinstance(pattern, Operator):
            return (
                self if kind_of(sort_of(pattern)) == kind_of(sort_of(actual)) else None
            )
        first = self.space(pattern.domain, actual.domain)
        return first and first.space(pattern.codomain, actual.codomain)

    def build(self, x, *, formal=False):
        """Fill in the spaces and, unless formal, the operators."""
        if not formal and x in self.values:
            return self.values[x]
        if type(x) is int:
            return x
        attrs = {}
        if isinstance(x, Operator):
            attrs.update(
                domain=self._filled(x.domain), codomain=self._filled(x.codomain)
            )
        return replace(
            x, args=tuple(self.build(a, formal=formal) for a in x.args), **attrs
        )

    def _filled(self, s):
        if s == ONE:
            return ONE
        if isinstance(s, DirectSum):
            a, b = self._filled(s.left), self._filled(s.right)
            return DirectSum(f"({a.name} ⊕ {b.name})", a, b)
        return self.spaces[s]

    def specialized(self, c: Contract) -> Contract:
        """The same contract for these spaces, still for all operators."""

        def formal(terms):
            return tuple(self.build(t, formal=True) for t in terms)

        return Contract(
            formal(c.inputs),
            self.build(c.output, formal=True),
            *map(formal, (c.requires, c.defined, c.ensures)),
        )


def factors(expr) -> list:
    if isinstance(expr, Operator) and expr.op == "mul":
        return [f for a in expr.args for f in factors(a)]
    return [expr]


def _product(terms):
    result = terms[0]
    for term in terms[1:]:
        result = result @ term
    return result


def _grouped(x):
    """Group every product to the left, to compare without the grouping."""
    if type(x) is int or not x.args:
        return x
    if isinstance(x, Operator) and x.op == "mul":
        return _product([_grouped(f) for f in factors(x)])
    return replace(x, args=tuple(map(_grouped, x.args)))


class _Limit(Exception):
    pass


class _Matcher:
    def __init__(self, inputs):
        self.inputs = frozenset(inputs)
        self.steps = 0

    def match(self, p, x, binding) -> Iterator[Binding]:
        """Bindings that turn the pattern p into x, up to grouping of products."""
        self.steps += 1
        if self.steps > _MATCHES:
            raise _Limit
        if type(p) is int or type(x) is int:
            if type(p) is type(x) and p == x:
                yield binding
            return
        shaped = binding.shaped(p, x)
        if shaped is None:
            return
        if p in self.inputs:
            if bound := shaped.value(p, x):
                yield bound
        elif isinstance(p, Operator) and p.op == "mul":
            yield from self.product(factors(p), factors(x), shaped)
        elif p.op == x.op and getattr(p, "name", None) == getattr(x, "name", None):
            yield from self.all(p.args, x.args, shaped)

    def all(self, patterns, terms, binding):
        if len(patterns) != len(terms):
            return
        if not patterns:
            yield binding
            return
        for first in self.match(patterns[0], terms[0], binding):
            yield from self.all(patterns[1:], terms[1:], first)

    def product(self, patterns, terms, binding):
        """An input may stand for several factors in a row."""
        if not patterns:
            if not terms:
                yield binding
            return
        spare = len(terms) - len(patterns)
        longest = spare + 1 if patterns[0] in self.inputs else min(spare + 1, 1)
        for size in range(1, longest + 1):
            for first in self.match(patterns[0], _product(terms[:size]), binding):
                yield from self.product(patterns[1:], terms[size:], first)

    def predicate(self, p, x, binding):
        if p.op != x.op:
            return
        yield from self.all(p.args, x.args, binding)
        if p.op == "=":
            yield from self.all(p.args, x.args[::-1], binding)


def _sides(p, inputs):
    """The terms of a conclusion that say something about the inputs."""
    for side in p.args:
        term = side.args[0] if isinstance(side, Entry) else side
        if isinstance(term, Operator) and term not in inputs and term.args:
            yield term


def _bindings(statement, goals, facts, terms):
    c = statement.contract
    matcher = _Matcher(c.inputs)
    sides = tuple(dict.fromkeys(s for p in c.ensures for s in _sides(p, c.inputs)))

    def complete(binding):
        missing = {x for x in c.inputs if x not in binding.values}
        if not missing:
            yield binding
            return
        for p in c.requires:
            if missing.intersection(walk(p)):
                for fact in facts:
                    for more in matcher.predicate(p, fact, binding):
                        yield from complete(more)
        for side in sides:
            if missing.intersection(walk(side)):
                for term in terms:
                    for more in matcher.match(side, term, binding):
                        yield from complete(more)

    empty = Binding({}, {})
    for p in c.ensures:
        for goal in goals:
            for start in matcher.predicate(p, goal, empty):
                yield from complete(start)
    for side in sides:
        for term in terms:
            for start in matcher.match(side, term, empty):
                yield from complete(start)


def instances(using: Using, goals, facts) -> Iterator[Instance]:
    """Uses of the lemmas that say something about these goals."""
    facts = tuple(facts)  # The caller adds the conclusions as it goes.
    terms = tuple(
        dict.fromkeys(
            t
            for root in (*goals, *facts)
            for t in walk(root)
            if isinstance(t, Operator)
        )
    )
    for statement in using.lemmas:
        seen = set()
        try:
            for binding in _bindings(statement, goals, facts, terms):
                c = statement.contract
                arguments = tuple(binding.values[x] for x in c.inputs)
                if arguments in seen:
                    continue
                if len(seen) == _INSTANCES:
                    raise _Limit
                seen.add(arguments)
                try:
                    yield Instance(
                        replace(
                            statement,
                            contract=binding.specialized(c),
                            steps=tuple(
                                binding.build(s, formal=True) for s in statement.steps
                            ),
                        ),
                        arguments,
                        tuple(map(binding.build, c.requires)),
                        tuple(map(binding.build, (*c.defined, *c.ensures))),
                    )
                except KeyError:
                    # A space that occurs in no input has no size here.
                    continue
        except _Limit:
            using.limited = True
