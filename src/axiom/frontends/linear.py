"""Keep the existing typed operator tree intact at the core boundary."""

from dataclasses import dataclass

from .. import ir


@dataclass(frozen=True)
class Linear:
    """An opaque operator program until a backend supports named spaces."""

    expression: ir.Expr

    def __post_init__(self):
        if not isinstance(self.expression, ir.Expr):
            raise TypeError("expected an operator expression")

    @property
    def domain(self) -> ir.Space:
        return self.expression.domain

    @property
    def codomain(self) -> ir.Space:
        return self.expression.codomain

    def obligations(self) -> tuple[ir.Expr, ...]:
        """Operands that must be invertible, following the legacy contract."""
        return self.expression.obligations()

    @property
    def T(self) -> "Linear":
        return Linear(self.expression.T)

    def columns(self, other: "Linear") -> "Linear":
        return Linear(ir.columns(self.expression, other.expression))
