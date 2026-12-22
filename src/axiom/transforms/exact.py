"""Proposed exact rewrites. No proof status is assigned by a transformation."""

from collections.abc import Callable
from dataclasses import dataclass

from ..core import BOOL, REAL, Constant, Expr, Vector, free_vars, obligations
from ..program import Program

UNRESTRICTED = Constant(True, BOOL)


@dataclass(frozen=True)
class ExactStep:
    """Under guard, preserve both definedness and values wherever defined."""

    source: Program
    target: Program
    guard: Expr = UNRESTRICTED

    def __post_init__(self):
        if self.source.inputs != self.target.inputs:
            raise ValueError("rewrite must preserve input identities and order")
        supported = (REAL, Vector("n"))
        if any(x.sort not in supported for x in self.source.inputs):
            raise TypeError("expected real scalar or symbolic vector inputs")
        if (
            self.source.body.sort not in supported
            or self.target.body.sort != self.source.body.sort
        ):
            raise TypeError("expected matching scalar or symbolic vector results")
        if not isinstance(self.guard, Expr) or self.guard.sort is not BOOL:
            raise TypeError("expected a symbolic guard")
        if free_vars(self.guard).difference(self.source.inputs):
            raise ValueError("undeclared guard input")
        if obligations(self.guard):
            raise ValueError("rewrite guard must be total")


def transform(
    source: Program,
    rule: Callable[[Expr], Expr],
    *,
    guard: Expr = UNRESTRICTED,
) -> ExactStep:
    return ExactStep(source, Program(source.inputs, rule(source.body)), guard)
