"""Scoped equality rules, polymorphic in symbolic matrix dimensions."""

from dataclasses import dataclass, replace
from functools import partial

from .contracts import Contract, contract
from .ir import ONE, DirectSum, Expr
from .lean import Report, check_contract
from .terms import sort_of, walk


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
    return Theorem(fn, requires)


@dataclass(frozen=True)
class Rewrite:
    name: str
    statement: Contract
    directions: tuple
    proof: Report


def register_rewrite(theorem, *inputs, direction="forward"):
    """Return a checked local rule. No process-wide registry is mutated."""
    if not isinstance(theorem, Theorem):
        raise TypeError("expected an @ax.theorem declaration")
    c = theorem.statement(*inputs)
    if len(c.ensures) != 1 or c.ensures[0].op != "=":
        raise TypeError("a rewrite requires a single equality")
    pair = c.ensures[0].args
    options = {
        "forward": (pair,),
        "backward": (pair[::-1],),
        "both": (pair, pair[::-1]),
    }
    if direction not in options:
        raise ValueError("expected forward, backward or both")
    directions = options[direction]
    for pattern, _ in directions:
        if not set(inputs).issubset(walk(pattern)):
            raise ValueError("every input must occur in the matching pattern")
    proof = check_contract(c)
    if proof.status != "PROVED":
        raise ValueError(f"unproved rewrite\n{proof.diagnostics}")
    return Rewrite(theorem.fn.__name__, c, directions, proof)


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
        if sort_of(p).kind != sort_of(x).kind:
            return False
        if isinstance(p, Expr) and not all(
            _match_space(a, b, spaces)
            for a, b in zip(p.sort.shape, x.sort.shape, strict=True)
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

    def build(x):
        if x in values:
            return values[x]
        if type(x) is int:
            return x
        attrs = {}
        if isinstance(x, Expr):
            attrs.update(domain=space(x.domain), codomain=space(x.codomain))
        return replace(x, args=tuple(map(build, x.args)), **attrs)

    if match(pattern, node):
        try:
            if all(build(p) in facts for p in (*c.requires, *c.defined)):
                return build(target)
        except KeyError:
            # An extra dimension appearing only on the right has no binding.
            return None
    return None


def alternatives(node, rules, facts):
    """Yield one contextual rewrite at a time, in deterministic preorder."""
    for rule in rules:
        for pattern, target in rule.directions:
            result = _instantiate(rule, pattern, target, node, facts)
            if result is not None and result != node:
                yield result, rule.name
    for i, arg in enumerate(getattr(node, "args", ())):
        for child, name in alternatives(arg, rules, facts):
            yield replace(node, args=(*node.args[:i], child, *node.args[i + 1 :])), name
