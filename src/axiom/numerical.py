"""Lower closed scalar and vector programs to ordered floating-point instructions."""

import math
import struct
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from .core import (
    BOOL,
    REAL,
    Binary,
    Constant,
    Expr,
    Let,
    Power,
    Require,
    Unary,
    Var,
    Vector,
)
from .helpers import Call
from .program import Program


@dataclass(frozen=True)
class ScalarPolicy:
    """Use a single precision and require finite, normal-or-zero operands."""

    dtype: Literal["float32", "float64"] = "float32"

    def __post_init__(self):
        if self.dtype not in ("float32", "float64"):
            raise ValueError("expected float32 or float64")

    def literal(self, value):
        # Defined conversion path: rational -> Python binary64 -> selected dtype.
        result = float(value)
        if self.dtype == "float32":
            result = struct.unpack("!f", struct.pack("!f", result))[0]
        smallest = 2.0 ** (-126 if self.dtype == "float32" else -1022)
        if not math.isfinite(result) or (value and abs(result) < smallest):
            raise ValueError(f"literal outside normal {self.dtype} range")
        return result


@dataclass(frozen=True)
class Instruction:
    op: str
    args: tuple[int, ...]
    literal: float | bool | int | None = None
    exact_literal: Fraction | None = None


@dataclass(frozen=True)
class NumericalProgram:
    """Slots start with the inputs. Each instruction appends one more slot."""

    source: Program
    policy: ScalarPolicy
    shapes: tuple[tuple[int, ...], ...]
    instructions: tuple[Instruction, ...]
    output: int

    def validate(self):
        """Check the instructions and signature against the frozen source."""
        n = next((shape[0] for shape in self.shapes if shape), None)
        if lower(self.source, self.policy, n=n) != self:
            raise ValueError("numerical instructions differ from the source program")


def lower(
    program: Program, policy: ScalarPolicy, *, n: int | None = None
) -> NumericalProgram:
    """Preserve strict evaluation. This conversion makes no error-bound claim."""
    if not isinstance(policy, ScalarPolicy):
        raise TypeError("expected a scalar policy")
    vector = Vector("n")
    if any(x.sort not in (REAL, vector) for x in program.inputs):
        raise TypeError("expected real scalars or vectors of shared symbolic length")
    if any(x.sort == vector for x in program.inputs):
        if type(n) is not int or n < 0:
            raise ValueError("supply a nonnegative vector length n")
    elif n is not None:
        raise ValueError("scalar programs have no vector length")
    shapes = tuple((n,) if x.sort == vector else () for x in program.inputs)
    inputs = {x: i for i, x in enumerate(program.inputs)}
    code = []

    def emit(node: Expr, scope) -> int:
        if node.sort not in (REAL, BOOL, vector):
            raise TypeError("unsupported numerical sort")
        match node:
            case Var():
                return scope[node]
            case Call():
                return emit(node.expanded(), scope)
            case Let():
                value = emit(node.value, scope)
                return emit(node.body, {**scope, node.var: value})
            case Constant():
                value = node.value if node.sort is BOOL else policy.literal(node.value)
                instruction = Instruction(
                    "literal", (), value, node.value if node.sort is REAL else None
                )
            case Power():
                instruction = Instruction(
                    "pow", (emit(node.base, scope),), node.exponent
                )
            case Require():
                instruction = Instruction(
                    "require", tuple(emit(c, scope) for c in node.children)
                )
            case Unary(op="neg" | "not" | "sum") | Binary():
                instruction = Instruction(
                    node.op, tuple(emit(c, scope) for c in node.children)
                )
            case _:
                raise TypeError(
                    f"unsupported numerical expression: {type(node).__name__}"
                )
        code.append(instruction)
        return len(inputs) + len(code) - 1

    output = emit(program.body, inputs)
    return NumericalProgram(program, policy, shapes, tuple(code), output)
