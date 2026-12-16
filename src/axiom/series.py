"""Pointwise polynomials on one arbitrary finite index set.

The terms suggest a linear combination of sums. Every proposed expansion
is checked in Lean against the untranslated pointwise formula.
"""

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class Series:
    expression: str
    terms: tuple

    @classmethod
    def variable(cls, name):
        return cls(f"({name} i)", (("1", (name,)),))

    def total(self, expansions):
        original = f"(∑ i : Fin n, {self.expression})"
        summands = []
        for coeff, variables in self.terms:
            body = " * ".join(f"({x} i)" for x in variables) or "(1 : ℝ)"
            total = f"(∑ i : Fin n, {body})"
            summands.append(total if coeff == "1" else f"({coeff} * {total})")
        expanded = (
            summands[0] if len(summands) == 1 else "(" + " + ".join(summands) + ")"
        )
        if original != expanded:
            expansions[original] = expanded
        return original


def _terms(x):
    if isinstance(x, Series):
        return x.terms
    if isinstance(x, str):
        return ((x, ()),)
    raise ValueError("cannot combine symbolic and concrete dimensions")


def _product(a, b):
    if len(a) * len(b) > 256:
        raise ValueError("symbolic polynomial expansion exceeds 256 terms")
    return tuple(
        (d if c == "1" else c if d == "1" else f"({c} * {d})", tuple(sorted(v + w)))
        for c, v in a
        for d, w in b
    )


def pointwise(op, a, b, exponent):
    x, y = _terms(a), _terms(b)
    l = a.expression if isinstance(a, Series) else a
    r = b.expression if isinstance(b, Series) else b
    if isinstance(op, ast.Pow):
        if type(exponent) is not int or not 0 <= exponent <= 16:
            raise ValueError("symbolic vector powers require a literal from 0 to 16")
        terms = (("1", ()),)
        for _ in range(exponent):
            terms = _product(terms, x)
        return Series(f"({l} ^ {exponent})", terms)
    if isinstance(op, ast.Mult):
        return Series(f"({l} * {r})", _product(x, y))
    if isinstance(op, ast.Add):
        return Series(f"({l} + {r})", x + y)
    if isinstance(op, ast.Sub):
        return Series(f"({l} - {r})", x + tuple((f"(-{c})", v) for c, v in y))
    raise ValueError("unsupported symbolic vector operation")
