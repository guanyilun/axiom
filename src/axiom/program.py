"""Frontend-independent, closed mathematical programs."""

from dataclasses import dataclass

from .core import Expr, Let, Var, free_vars, substitute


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

    @property
    def statements(self) -> tuple[Expr, ...]:
        """Values of the leading strict bindings, in evaluation order."""
        found = []
        body = self.body
        while isinstance(body, Let):
            found.append(body.value)
            body = body.body
        return tuple(found)

    @property
    def expression(self) -> Expr:
        """The result after the leading strict bindings."""
        body = self.body
        while isinstance(body, Let):
            body = body.body
        return body

    def with_expression(self, expression: Expr) -> "Program":
        """Keep every statement, including discarded ones, and replace the result."""

        def rebuild(body):
            if isinstance(body, Let):
                return Let(body.var, body.value, rebuild(body.body))
            return expression

        return Program(self.inputs, rebuild(self.body))

    def expression_over(self, inputs: tuple[Var, ...]) -> Expr:
        """The result with inputs renamed by position, to compare programs."""
        mapping = dict(zip(self.inputs, inputs[: len(self.inputs)], strict=True))
        return substitute(self.expression, mapping)
