"""Contracts for pure, straight-line programs. No application-specific vocabulary."""

from dataclasses import dataclass
from functools import partial
from itertools import product

from .core import ONE, Entry, Int, Operator, Predicate, integer, substitute, walk
from .exact import evaluate


def equal(lhs, rhs):
    if isinstance(lhs, Operator) and isinstance(rhs, Operator):
        if (lhs.domain, lhs.codomain) != (rhs.domain, rhs.codomain):
            raise TypeError("equality requires the same input and output spaces")
    elif not (isinstance(lhs, Entry) and isinstance(rhs, Entry)):
        integer(lhs)
        integer(rhs)
    return Predicate("=", (lhs, rhs))


def invertible(a):
    if not isinstance(a, Operator) or a.domain != a.codomain:
        raise TypeError("invertibility requires a square operator")
    return Predicate("unit", (a,))


def positive_definite(a):
    """Require a real symmetric positive definite square operator."""
    if not isinstance(a, Operator) or a.domain != a.codomain:
        raise TypeError("positive definiteness requires a square operator")
    return Predicate("posdef", (a,))


def positive_entries(weights):
    """Require each entry of a real column vector to be strictly positive."""
    if not isinstance(weights, Operator) or weights.domain != ONE:
        raise TypeError("positive_entries expects a column vector")
    return Predicate("positive_entries", (weights,))


def injective(a):
    """Require an operator to have trivial kernel."""
    if not isinstance(a, Operator):
        raise TypeError("injectivity requires an operator")
    return Predicate("injective", (a,))


def predicates(value):
    items = value if isinstance(value, tuple) else (value,)
    if not items or not all(isinstance(p, Predicate) for p in items):
        raise TypeError(
            "expected a predicate or tuple of predicates; use ax.equal for equality"
        )
    return items


@dataclass(frozen=True)
class Contract:
    inputs: tuple
    output: object
    requires: tuple
    defined: tuple
    ensures: tuple

    def value(self, term, bindings, dimensions=None):
        def val(x):
            if isinstance(x, (Operator, Entry)):
                return evaluate(x, bindings, dimensions or {})
            if type(x) is int:
                return x
            if not x.args:
                v = bindings[x.name]
                if type(v) is not int:
                    raise TypeError("expected a concrete integer")
                return v
            a, b = map(val, x.args)
            if x.name == "%":
                return a % b
            return a + b if x.name == "+" else a - b

        return val(term)

    def check(self, bindings, dimensions=None):
        """Evaluate one exact input. A passing instance is never a universal proof."""

        def val(x):
            return self.value(x, bindings, dimensions)

        def holds(p):
            if p.op == "unit":
                return val(p.args[0]).det() != 0
            if p.op == "positive_entries":
                return all(x > 0 for x in val(p.args[0]))
            if p.op in ("posdef", "injective"):
                a = val(p.args[0])
                if p.op == "injective":
                    return a.rank() == a.cols
                return a == a.T and a.is_positive_definite is True
            a, b = map(val, p.args)
            if p.op == "=":
                return a == b
            return a < b if p.op == "<" else a <= b

        for x in self.inputs:
            val(x)
        if not all(map(holds, self.requires)):
            return "OUTSIDE_PRECONDITION"
        if not all(map(holds, self.defined)):
            return "UNDEFINED"
        return "CHECKED" if all(map(holds, self.ensures)) else "REFUTED"

    def find_counterexample(self, values=range(-2, 4)):
        """Exhaust a user-sized integer grid. None means no witness on this grid."""
        if not all(isinstance(x, Int) for x in self.inputs):
            raise TypeError("grid search supports integer arguments only")
        for point in product(values, repeat=len(self.inputs)):
            env = dict(zip((x.name for x in self.inputs), point, strict=True))
            if self.check(env) == "REFUTED":
                return env
        return None

    def lean(self):
        from .lean import translate

        return translate(self)


def contract(fn, *inputs, ensures, requires=None, forall=()):
    """Trace once. ensures receives inputs, result, then universal competitors."""
    forall = tuple(forall)
    variables = (*inputs, *forall)
    if not inputs or not all(
        isinstance(x, Int) and not x.args or isinstance(x, Operator) and x.op == "var"
        for x in variables
    ):
        raise TypeError("pass symbolic input variables")
    if len({x.name for x in variables}) != len(variables):
        raise ValueError("duplicate input name")
    pre = () if requires is None else predicates(requires(*inputs))
    output = fn(*inputs)
    if not isinstance(output, (Operator, Entry)):
        integer(output)
    post = predicates(ensures(*inputs, output, *forall))
    obligations = {}
    for index, root in enumerate((*pre, output, *post)):
        scope = inputs if index <= len(pre) else variables
        for x in walk(root):
            if (
                isinstance(x, Int)
                and not x.args
                or isinstance(x, Operator)
                and x.op == "var"
            ) and x not in scope:
                raise ValueError(f"undeclared input {x.name}")
        if (
            isinstance(root, Predicate)
            and root in pre
            and any(
                isinstance(x, Operator) and x.op in ("inv", "solve") for x in walk(root)
            )
        ):
            raise ValueError("preconditions must be total; inverse in precondition")
        for e in root.args if isinstance(root, Predicate) else (root,):
            if isinstance(e, Entry):
                e = e.args[0]
            if isinstance(e, Operator):
                for a in e.obligations():
                    obligations[invertible(a)] = None
    return Contract(variables, output, pre, tuple(obligations), post)


@dataclass(frozen=True)
class ExternalLaw:
    name: str
    requires: tuple
    ensures: tuple

    def specialize(self, mapping):
        return ExternalLaw(
            self.name,
            tuple(substitute(p, mapping) for p in self.requires),
            tuple(substitute(p, mapping) for p in self.ensures),
        )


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
