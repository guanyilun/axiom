"""Claims about what a function on arrays returns, for @ax.verified."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from .backends.lean import describe
from .backends.programs import verify_program
from .backends.while_loops import inline
from .core import (
    REAL,
    Binary,
    Constant,
    Expr,
    Let,
    Operator,
    Pointwise,
    Tuple,
    Var,
    array_of,
    obligations,
)
from .equivalence import input_shapes
from .frontends.python import outputs_from_source
from .frontends.tracing import capture_conditions
from .hints import NO_HINTS
from .lean import Obligation, Report
from .program import Program


@dataclass(frozen=True)
class SourceContract:
    """A program, a guard on its inputs and conditions on its inputs and outputs."""

    implementation: Program
    shapes: tuple
    guard: Program | None
    outputs: tuple[Var, ...]
    conditions: tuple[Expr, ...]

    def claim(self, condition: Expr) -> Program:
        """A program that computes every output, then 1 where the condition holds.

        The condition is true exactly if this is defined and equal to 1.
        """
        result = self.implementation.expression
        values = result.items if isinstance(result, Tuple) else (result,)
        body = Pointwise("where", (condition, Constant(1), Constant(0)))
        for var, value in reversed(tuple(zip(self.outputs, values, strict=True))):
            body = Let(var, value, body)
        return self.implementation.with_expression(body)

    def verify(self, cache=None, hints=NO_HINTS) -> Report:
        """One Lean proof per condition. Each also proves that all outputs exist."""
        inputs = self.implementation.inputs
        one = Program(inputs, Constant(1))

        def prove(condition):
            return verify_program(
                self.claim(condition), one, self.guard, cache, hints=hints
            )

        with ThreadPoolExecutor(4) as pool:
            proofs = tuple(pool.map(prove, self.conditions))
        premises = () if self.guard is None else (describe(inline(self.guard.body)),)
        goals = tuple(
            Obligation(
                "postcondition",
                describe(inline(condition)),
                premises,
                proof.status,
            )
            for condition, proof in zip(self.conditions, proofs, strict=True)
        )
        if len(proofs) == 1:
            return replace(proofs[0], scope="source_contract", obligations=goals)
        failed = [p for p in proofs if p.status != "PROVED"]
        return Report(
            failed[0].status if failed else "PROVED",
            "",
            "\n".join(p.diagnostics for p in failed),
            steps=proofs,
            obligations=goals,
            reused=all(p.reused for p in proofs),
            scope="source_contract",
            assumptions=proofs[0].assumptions,
        )


def is_source_contract(fn, inputs=()) -> bool:
    """Whether this is an @ax.verified function on annotated reals and arrays, and
    not used with operators as its inputs."""
    component = getattr(fn, "__axiom__", None)
    return (
        component is not None
        and not component.external
        and not any(isinstance(x, Operator) for x in inputs)
        and any(shape is not None for shape in input_shapes(component.fn)[1])
    )


def source_contract(component) -> SourceContract:
    """Read the function's source. The conditions are run once on symbolic values."""
    labels, shapes = input_shapes(component.fn)
    if None in shapes:
        raise TypeError(f"annotate the input {labels[shapes.index(None)]} too")
    if component.ensures is None:
        raise ValueError(f"{component.name} needs a postcondition")
    if component.lemmas:
        raise TypeError("packages support claims about operators")
    if any(isinstance(d, int) for s in shapes for d in s.dims):
        raise ValueError(
            "a claim about results takes reals and arrays with named sizes"
        )
    inputs = tuple(
        Var(k, array_of(s.dims) if s.dims else REAL)
        for k, s in zip(labels, shapes, strict=True)
    )
    implementation = outputs_from_source(component.fn, inputs)
    result = implementation.expression
    # Goals show variables by name, so an input keeps its own.
    name = "out"
    while any(label.startswith(name) for label in labels):
        name += "_"
    if isinstance(result, Tuple):
        outputs = tuple(Var(f"{name}{k}", e.sort) for k, e in enumerate(result.items))
        found = capture_conditions(component.ensures, inputs, outputs)
    else:
        outputs = (Var(name, result.sort),)
        found = capture_conditions(component.ensures, inputs, outputs[0])
    guard = None
    if component.requires is not None:
        parts = capture_conditions(component.requires, inputs)
        guard = Program(inputs, _all(parts))
        if obligations(guard.body):
            raise ValueError("a precondition must be defined for all inputs")
    return SourceContract(implementation, shapes, guard, outputs, found)


def _all(parts):
    combined = parts[0]
    for part in parts[1:]:
        combined = Binary("and", combined, part)
    return combined
