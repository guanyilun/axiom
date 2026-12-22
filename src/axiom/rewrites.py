"""Scoped equality rules, polymorphic in symbolic matrix dimensions."""

from dataclasses import dataclass, replace
from functools import partial

from .contracts import Contract, contract
from .core import (
    ONE,
    DirectSum,
    Operator,
    kind_of,
    operands,
    replace_operand,
    shape_of,
    sort_of,
    walk,
)
from .lean import Report, check_contract


@dataclass(frozen=True)
class Theorem:
    fn: object
    requires: object

    def statement(self, *inputs):
        return contract(
            lambda *xs: xs[0],
            *inputs,
            requires=self.requires,
            ensures=lambda *xs: self.fn(*xs[:-1]),
        )


def theorem(fn=None, *, requires=None):
    """Declare a predicate over symbolic inputs for verification or rewriting."""
    if fn is None:
        return partial(theorem, requires=requires)
    # Preserve the scientific decorator for explicitly annotated random inputs.
    from .probability import Random
    from .probability import theorem as moment

    if any(
        isinstance(a, Random)
        or (
            isinstance(a, str)
            and a.startswith(("Random[", "ax.Random[", "axiom.Random["))
        )
        for k, a in fn.__annotations__.items()
        if k != "return"
    ):
        if requires is not None:
            raise TypeError("declare moment assumptions with ax.assume")
        return moment(fn)
    return Theorem(fn, requires)


@dataclass(frozen=True)
class Rewrite:
    name: str
    statement: Contract
    directions: tuple
    proof: Report


@dataclass(frozen=True)
class Application:
    """A specialized lemma and the occurrence it rewrites in a larger expression."""

    name: str
    lemma: Contract
    arguments: tuple
    premises: tuple
    backward: bool
    path: tuple
    result: object
    derived: tuple = ()


def orientations(pair, direction):
    options = {
        "forward": (pair,),
        "backward": (pair[::-1],),
        "both": (pair, pair[::-1]),
    }
    if direction not in options:
        raise ValueError("expected forward, backward or both")
    return options[direction]


def register_rewrite(theorem, *inputs, direction="forward"):
    """Return a checked local rule. No process-wide registry is mutated."""
    if hasattr(theorem, "__axiom_impl__"):
        from .array_rewrites import register_array

        return register_array(theorem, inputs, direction)
    if not isinstance(theorem, Theorem):
        raise TypeError("expected an @ax.theorem declaration")
    return register_contract(theorem.fn.__name__, theorem.statement(*inputs), direction)


def register_contract(name, c, direction, derived=()):
    if not isinstance(name, str) or not name:
        raise TypeError("expected a nonempty rewrite name")
    if len(c.ensures) != 1 or c.ensures[0].op != "=":
        raise TypeError("a rewrite requires a single equality")
    pair = c.ensures[0].args
    directions = orientations(pair, direction)
    for pattern, _ in directions:
        if not set(c.inputs).issubset(walk(pattern)):
            raise ValueError("every input must occur in the matching pattern")
    proof = check_contract(c, derived=derived)
    if proof.status != "PROVED":
        raise ValueError(f"unproved rewrite\n{proof.diagnostics}")
    return Rewrite(name, c, directions, proof)


def _match_space(pattern, actual, spaces):
    if pattern == ONE:
        return actual == ONE
    if isinstance(pattern, DirectSum):
        return (
            isinstance(actual, DirectSum)
            and _match_space(pattern.left, actual.left, spaces)
            and _match_space(pattern.right, actual.right, spaces)
        )
    return spaces.setdefault(pattern, actual) == actual


def _instantiate(rule, pattern, target, node, facts):
    c = rule.statement
    values, spaces = {}, {ONE: ONE}

    def match(p, x):
        if kind_of(sort_of(p)) != kind_of(sort_of(x)):
            return False
        if isinstance(p, Operator) and not all(
            _match_space(a, b, spaces)
            for a, b in zip(shape_of(p.sort), shape_of(x.sort), strict=True)
        ):
            return False
        if p in c.inputs:
            return values.setdefault(p, x) == x
        if type(p) is int or type(x) is int:
            return p == x
        if getattr(p, "op", None) != getattr(x, "op", None) or getattr(
            p, "name", None
        ) != getattr(x, "name", None):
            return False
        return len(p.args) == len(x.args) and all(
            match(a, b) for a, b in zip(p.args, x.args)
        )

    def space(s):
        if isinstance(s, DirectSum):
            a, b = space(s.left), space(s.right)
            return DirectSum(f"({a.name} ⊕ {b.name})", a, b)
        return spaces[s]

    def build(x, *, formal=False):
        if not formal and x in values:
            return values[x]
        if type(x) is int:
            return x
        attrs = {}
        if isinstance(x, Operator):
            attrs.update(domain=space(x.domain), codomain=space(x.codomain))
        return replace(x, args=tuple(build(a, formal=formal) for a in x.args), **attrs)

    if match(pattern, node):
        try:
            if all(build(p) in facts for p in (*c.requires, *c.defined)):
                result = build(target)
                if result == node:
                    return None
                # Specialize only the spaces. Keep lemma inputs universally
                # quantified even when the matched arguments are composites.
                lemma = Contract(
                    tuple(build(x, formal=True) for x in c.inputs),
                    build(c.output, formal=True),
                    tuple(build(x, formal=True) for x in c.requires),
                    tuple(build(x, formal=True) for x in c.defined),
                    tuple(build(x, formal=True) for x in c.ensures),
                )
                return Application(
                    rule.name,
                    lemma,
                    tuple(values[x] for x in c.inputs),
                    tuple(build(x) for x in c.requires),
                    pattern != c.ensures[0].args[0],
                    (),
                    result,
                    tuple(build(fact, formal=True) for fact in rule.proof._derived),
                )
        except KeyError:
            # An extra dimension appearing only on the right has no binding.
            return None
    return None


def alternatives(node, rules, facts, *, instantiate=_instantiate):
    """Yield one contextual rewrite at a time, in deterministic preorder."""
    for rule in rules:
        for pattern, target in rule.directions:
            step = instantiate(rule, pattern, target, node, facts)
            if step is not None:
                yield step
    for i, arg in enumerate(operands(node)):
        for step in alternatives(arg, rules, facts, instantiate=instantiate):
            result = replace_operand(node, i, step.result)
            yield replace(step, path=(i, *step.path), result=result)
