"""Conditional forward error analysis over represented inputs, using rationals.

Assume each basic operation has relative error at most u, including each
binary addition in a reduction. This is not an IEEE or compiler certificate.
"""

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real

from ..numerical import NumericalProgram, ScalarPolicy


class Inconclusive(ValueError):
    """The given operation model cannot establish a safe numerical result."""


@dataclass(frozen=True)
class Bound:
    exact: Fraction
    error: Fraction = Fraction(0)

    @property
    def magnitude(self):
        return abs(self.exact) + self.error


@dataclass(frozen=True)
class Quotient:
    numerator: Bound
    denominator: Bound
    division_error: Fraction
    result: Bound


@dataclass(frozen=True)
class Analysis:
    unit_roundoff: Fraction
    inputs: tuple[Fraction | tuple[Fraction, ...], ...]
    result: Bound
    divisions: tuple[Quotient, ...]


def _input(value, policy: ScalarPolicy) -> Bound:
    if hasattr(value, "item") and getattr(value, "shape", None) == ():
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("expected a represented real input")
    if isinstance(value, Integral):
        value = int(value)
    elif not isinstance(value, Fraction):
        value = float(value)
    exact = Fraction(value)
    if policy.literal(exact) != exact:
        raise ValueError(f"input must already be represented in {policy.dtype}")
    return Bound(exact)


def _binary(op, a, b, u):
    if op == "mul":
        exact = a.exact * b.exact
        propagated = a.magnitude * b.magnitude - abs(exact)
    else:
        exact = a.exact + b.exact if op == "add" else a.exact - b.exact
        propagated = a.error + b.error
    return Bound(exact, propagated + u * (abs(exact) + propagated))


def _sum(terms, u):
    # Every leaf crosses at most n - 1 additions, regardless of tree shape.
    exact = sum((t.exact for t in terms), Fraction(0))
    propagated = sum((t.error for t in terms), Fraction(0))
    mass = sum((t.magnitude for t in terms), Fraction(0))
    growth = (1 + u) ** max(0, len(terms) - 1) - 1
    return Bound(exact, propagated + growth * mass)


def _divide(num, den, u):
    gap = abs(den.exact) - den.error
    if gap <= 0:
        raise Inconclusive("denominator error interval includes zero")
    exact = num.exact / den.exact
    local = u * num.magnitude / gap
    error = local + (num.error + abs(exact) * den.error) / gap
    return Quotient(num, den, local, Bound(exact, error))


def _compare(op, a, b):
    delta = a.exact - b.exact
    radius = a.error + b.error
    if op == "lt":
        if delta + radius < 0:
            return True
        if delta - radius >= 0:
            return False
    elif op == "le":
        if delta + radius <= 0:
            return True
        if delta - radius > 0:
            return False
    elif abs(delta) > radius or radius == 0:
        return (delta == 0) == (op == "eq")
    raise Inconclusive("rounding may change a comparison")


def analyze(plan: NumericalProgram, *inputs) -> Analysis:
    """Bound a scalar result before execution, conditional on local rounding.

    Inputs are already represented. Account separately for rounding literals
    in the program from their exact rational values.
    """
    if len(inputs) != len(plan.shapes):
        raise ValueError("input count differs from the numerical signature")
    plan.validate()
    u = Fraction(1, 2 ** (24 if plan.policy.dtype == "float32" else 53))
    slots = []
    for value, shape in zip(inputs, plan.shapes, strict=True):
        if shape:
            if len(value) != shape[0]:
                raise ValueError("vector length differs from the numerical signature")
            slots.append(tuple(_input(t, plan.policy) for t in value))
        else:
            slots.append(_input(value, plan.policy))

    represented = tuple(
        tuple(v.exact for v in value) if isinstance(value, tuple) else value.exact
        for value in slots
    )
    divisions = []
    for step in plan.instructions:
        op = step.op
        args = tuple(slots[i] for i in step.args)
        if op == "literal":
            if type(step.literal) is complex:
                raise Inconclusive("no rounding rule for complex numbers")
            if step.exact_literal is None:
                result = step.literal
            else:
                result = Bound(
                    step.exact_literal, abs(Fraction(step.literal) - step.exact_literal)
                )
        elif op in ("mul", "add", "sub"):
            a, b = args
            if isinstance(a, tuple) or isinstance(b, tuple):
                left = a if isinstance(a, tuple) else (a,) * len(b)
                right = b if isinstance(b, tuple) else (b,) * len(a)
                result = tuple(
                    _binary(op, x, y, u) for x, y in zip(left, right, strict=True)
                )
            else:
                result = _binary(op, a, b, u)
        elif op == "sum":
            result = _sum(args[0], u)
        elif op == "div":
            division = _divide(*args, u)
            divisions.append(division)
            result = division.result
        elif op in ("lt", "le", "eq", "ne") and all(isinstance(a, Bound) for a in args):
            result = _compare(op, *args)
        elif op == "require":
            condition, result = args
            if condition is not True:
                raise Inconclusive("program requirement is false")
        else:
            raise Inconclusive(f"no rounding rule for {op}")
        slots.append(result)
    output = slots[plan.output]
    if not isinstance(output, Bound):
        raise Inconclusive("expected a real scalar result")
    return Analysis(u, represented, output, tuple(divisions))
