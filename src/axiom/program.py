"""Frontend-independent, closed mathematical programs."""

from dataclasses import dataclass

from .core import Expr, Var, free_vars


def validate_inputs(inputs: tuple[Var, ...]) -> None:
    if not isinstance(inputs, tuple) or not all(isinstance(x, Var) for x in inputs):
        raise TypeError("expected a tuple of input variables")
    if len(set(inputs)) != len(inputs):
        raise ValueError("inputs must have distinct identities")


@dataclass(frozen=True)
class Program:
    """Input order is significant. Unused inputs are allowed."""

    inputs: tuple[Var, ...]
    body: Expr

    def __post_init__(self):
        validate_inputs(self.inputs)
        if not isinstance(self.body, Expr):
            raise TypeError("expected a mathematical expression")
        if free_vars(self.body).difference(self.inputs):
            raise ValueError("program body contains undeclared inputs")
