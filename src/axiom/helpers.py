"""Explicit calls to frozen programs. Declaring a helper carries no proof status."""

from dataclasses import dataclass

from .core import Constant, Expr, Let, Require, Var, fold, rebuild
from .program import Program
from .transforms.exact import UNRESTRICTED, ExactStep


@dataclass(frozen=True)
class Helper:
    contract: ExactStep

    def __call__(self, *args):
        from .frontends.tracing import _active

        tape = _active.get()
        if tape is None:
            raise TypeError("program helpers can only be called during capture")
        if tape.parent is not None:
            raise TypeError("program helpers cannot be called inside a branch")
        return tape.record(Call(self, tuple(map(tape.operand, args))))


def helper(
    implementation: Program, *, against: Program, requires: Program | None = None
):
    """Freeze a claim for reuse. Verification checks the claim and every call."""
    if not isinstance(implementation, Program) or not isinstance(against, Program):
        raise TypeError("expected implementation and reference programs")
    for spec in (against, requires):
        if isinstance(spec, Program) and fold(
            spec.body, lambda node, children: isinstance(node, Call) or any(children)
        ):
            raise TypeError(
                "explicit helper calls are supported only in implementations"
            )
    if requires is not None:
        if not isinstance(requires, Program):
            raise TypeError("requires must be a predicate Program")
        if requires.inputs != implementation.inputs:
            raise ValueError("guard must share the implementation's ordered inputs")
    return Helper(
        ExactStep(
            implementation, against, UNRESTRICTED if requires is None else requires.body
        )
    )


@dataclass(frozen=True)
class Call(Expr):
    helper: Helper
    arguments: tuple[Var | Constant, ...]

    def __post_init__(self):
        inputs = self.helper.contract.source.inputs
        if not isinstance(self.arguments, tuple) or len(self.arguments) != len(inputs):
            raise TypeError("incorrect helper arity")
        for actual, formal in zip(self.arguments, inputs, strict=True):
            if not isinstance(actual, Var | Constant) or actual.sort != formal.sort:
                raise TypeError(
                    "helper argument must be a trace operand of the declared sort"
                )

    @property
    def sort(self):
        return self.helper.contract.source.body.sort

    @property
    def children(self):
        return self.arguments

    def expanded(self):
        """Execute the guarded implementation, binding all actuals before formals."""
        step = self.helper.contract
        body = step.source.body
        if step.guard != UNRESTRICTED:
            body = Require(step.guard, body)
        # Caller and helper may share Var identities, even in swapped order.
        temps = tuple(Var("actual", arg.sort) for arg in self.arguments)
        for formal, temp in reversed(
            tuple(zip(step.source.inputs, temps, strict=True))
        ):
            body = Let(formal, temp, body)
        for temp, actual in reversed(tuple(zip(temps, self.arguments, strict=True))):
            body = Let(temp, actual, body)
        return body


def expand_calls(expr: Expr) -> Expr:
    """Recover the strict implementation tree for passes that need plain expressions.

    Keep the original program for modular verification. Expansion preserves the
    guards but deliberately removes the independent reference claims.
    """

    def expand(node, children):
        if isinstance(node, Call):
            return expand_calls(node.expanded())
        return rebuild(node, children)

    return fold(expr, expand)
