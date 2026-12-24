"""Lower closed programs to ordered floating-point instructions.

One instruction list serves execution, validity checking and rounding
analysis. Inputs may be real scalars, vectors, matrices or linear operators;
each instruction produces one array of a known shape.
"""

import math
import struct
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from .core import (
    BOOL,
    INT,
    ONE,
    REAL,
    Apply,
    At,
    Binary,
    Cond,
    Constant,
    DirectSum,
    Entry,
    Entrywise,
    Expr,
    Index,
    Length,
    Let,
    Linear,
    Loop,
    Mask,
    Matrix,
    Operator,
    Pointwise,
    Power,
    Rearrange,
    Require,
    Transpose,
    Tuple,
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
    literal: object = None
    exact_literal: Fraction | None = None


@dataclass(frozen=True)
class Block:
    """The instructions of one branch, run only when it is selected, or of one
    step of a loop. Slots continue from those before it. A step starts with
    "argument" instructions for its index and states, and has one output per
    state followed by its output per step."""

    instructions: tuple[Instruction, ...]
    output: int | tuple[int, ...]


@dataclass(frozen=True)
class NumericalProgram:
    """Slots start with the inputs. Each instruction appends one more slot."""

    source: Program
    policy: ScalarPolicy
    shapes: tuple[tuple[int, ...], ...]
    instructions: tuple[Instruction, ...]
    output: int
    n: int | None = None
    sizes: tuple = ()

    def validate(self, programs=None):
        """Check the instructions and signature against the frozen source."""
        again = lower(
            self.source,
            self.policy,
            n=self.n,
            sizes=dict(self.sizes),
            programs=programs,
        )
        if again != self:
            raise ValueError("numerical instructions differ from the source program")


# Operator nodes and the instruction each lowers to.
_OPERATORS = {
    "mul": "matmul",
    "add": "add",
    "sub": "sub",
    "inv": "inv",
    "solve": "solve",
    "transpose": "transpose",
    "columns": "columns",
    "diagonal": "diagonal",
    "scale_rows": "scale_rows",
    "scale_cols": "scale_cols",
}


def lower(
    program: Program,
    policy: ScalarPolicy,
    *,
    n: int | None = None,
    sizes: dict | None = None,
    programs=None,
) -> NumericalProgram:
    """Preserve strict evaluation. This conversion makes no error-bound claim.

    ``n`` is the length of symbolic vectors, ``sizes`` maps named spaces of
    operator inputs to dimensions, and ``programs`` resolves calls by
    ``(function, False)`` to their lowered source programs.
    """
    if not isinstance(policy, ScalarPolicy):
        raise TypeError("expected a scalar policy")
    symbolic = any(_mentions_n(x.sort) for x in program.inputs)
    if symbolic and (type(n) is not int or n < 0):
        raise ValueError("supply a nonnegative vector length n")
    if not symbolic and n is not None:
        raise ValueError("programs without symbolic vectors have no length n")
    sizes = dict(sizes or {})
    sizes.setdefault(ONE, 1)

    def size(space):
        if isinstance(space, DirectSum):
            return size(space.left) + size(space.right)
        if space not in sizes:
            raise ValueError(f"cannot infer dimension for {space.name}")
        return sizes[space]

    def shape(sort):
        if sort in (REAL, INT, BOOL):
            return ()
        if isinstance(sort, Vector | Mask):
            return (n if sort.length == "n" else sort.length,)
        if isinstance(sort, Matrix):
            return (sort.rows, sort.cols)
        if isinstance(sort, Linear):
            return (size(sort.codomain), size(sort.domain))
        raise TypeError("unsupported numerical sort")

    shapes = tuple(shape(x.sort) for x in program.inputs)
    inputs = {x: i for i, x in enumerate(program.inputs)}
    code = []
    memo = {}
    active = []

    def emit(node: Expr, scope) -> int:
        shape(node.sort)
        # A shared node under the same bindings is one strict evaluation.
        key = (id(node), frozenset((id(v), scope[v]) for v in node.free_variables))
        if key not in memo:
            memo[key] = (node, instruction(node, scope))
        return memo[key][1]

    def append(op, args=(), literal=None, exact=None):
        code.append(Instruction(op, tuple(args), literal, exact))
        return len(inputs) + len(code) - 1

    def branch(node, scope) -> Block:
        # What a branch computes is unavailable outside it.
        nonlocal memo
        start, outer = len(code), memo
        memo = dict(outer)
        output = emit(node, scope)
        block = Block(tuple(code[start:]), output)
        del code[start:]
        memo = outer
        return block

    def loop(node, scope) -> int:
        stop = emit(node.stop, scope)
        init = tuple(emit(e, scope) for e in node.init)
        # The loops that read one loop's states differ only in output.
        inside = node.step.free_variables | node.output.free_variables
        outer = frozenset((id(v), scope[v]) for v in inside if v in scope)
        each = id(node.output) if node.each else None
        key = ("steps", id(node.step), each, stop, init, outer)
        if key not in memo:
            literal = (steps(node, scope), n if node.stop.sort is not INT else None)
            memo[key] = (node, append("loop", (stop, *init), literal))
        result = memo[key][1]
        if node.each:
            values = append("item", (result,), len(init))
            return append("all", (values,)) if node.sort is BOOL else values
        inner = {s: append("item", (result,), k) for k, s in enumerate(node.states)}
        return emit(node.output, {**scope, **inner})

    def steps(node, scope) -> Block:
        nonlocal memo
        start, outer = len(code), memo
        memo = dict(outer)
        bound = (node.index, *node.states)
        inner = {**scope, **{v: append("argument", (), k) for k, v in enumerate(bound)}}
        body = node.step
        while isinstance(body, Let):
            inner[body.var] = emit(body.value, inner)
            body = body.body
        parts = body.items if isinstance(body, Tuple) else (body,)
        if len(parts) != len(node.states):
            raise TypeError("unsupported loop step")
        results = tuple(emit(e, inner) for e in parts)
        if node.each:
            results += (emit(node.output, inner),)
        block = Block(tuple(code[start:]), results)
        del code[start:]
        memo = outer
        return block

    def instruction(node, scope):
        match node:
            case Loop():
                return loop(node, scope)
            case At():
                return append("at", [emit(c, scope) for c in node.children])
            case Var():
                return scope[node]
            case Call():
                return emit(node.expanded(), scope)
            case Let():
                value = emit(node.value, scope)
                return emit(node.body, {**scope, node.var: value})
            case Apply():
                callee = programs.get((node.function, False)) if programs else None
                if callee is None or node.function in active:
                    raise TypeError("calls need a lowered, nonrecursive callee")
                args = [emit(a, scope) for a in node.args]
                active.append(node.function)
                try:
                    inner = dict(zip(callee.inputs, args, strict=True))
                    return emit(callee.body, inner)
                finally:
                    active.pop()
            case Constant():
                value = node.value if node.sort is BOOL else policy.literal(node.value)
                exact = node.value if node.sort is REAL else None
                return append("literal", (), value, exact)
            case Power():
                return append("pow", (emit(node.base, scope),), node.exponent)
            case Index():
                return append("index", (emit(node.arg, scope),), node.index)
            case Length():
                # Evaluate the vector strictly, then use its known length.
                emit(node.arg, scope)
                length = n if node.arg.sort.length == "n" else node.arg.sort.length
                return append("literal", (), policy.literal(length), Fraction(length))
            case Rearrange():
                # Positions in the operands' entries laid end to end.
                starts = [0]
                for arg in node.args:
                    starts.append(starts[-1] + math.prod(shape(arg.sort)))
                positions = tuple(starts[k] + i for k, i in node.entries)
                args = [emit(a, scope) for a in node.args]
                return append("rearrange", args, (positions, node.shape))
            case Transpose():
                return append("transpose", (emit(node.arg, scope),))
            case Entry():
                return append("entry", (emit(node.args[0], scope),))
            case Operator(op="id"):
                return append("eye", (), size(node.domain))
            case Operator(op="zero"):
                return append("zeros", (), (size(node.codomain), size(node.domain)))
            case Operator(op=op) if op in _OPERATORS:
                args = [emit(a, scope) for a in node.args]
                return append(_OPERATORS[op], args)
            case Cond():
                chosen = emit(node.condition, scope)
                branches = tuple(branch(b, scope) for b in (node.then, node.orelse))
                return append("cond", (chosen,), branches)
            case Require():
                return append("require", [emit(c, scope) for c in node.children])
            case Pointwise():
                return append(node.name, [emit(a, scope) for a in node.args])
            case Entrywise():
                # "eq" of a Binary is one truth value for whole arrays.
                args = [emit(c, scope) for c in node.children]
                return append(f"each_{node.op}", args)
            case Unary(op="neg" | "not" | "sum" | "all" | "any" | "real") | Binary():
                return append(node.op, [emit(c, scope) for c in node.children])
        raise TypeError(f"unsupported numerical expression: {type(node).__name__}")

    output = emit(program.body, inputs)
    return NumericalProgram(
        program,
        policy,
        shapes,
        tuple(code),
        output,
        n,
        tuple(sorted(sizes.items(), key=lambda item: item[0].name)),
    )


def _mentions_n(sort) -> bool:
    return isinstance(sort, Vector) and sort.length == "n"


def operator_program(symbols, output) -> Program:
    """Bind operator symbols to program inputs of the same sort."""
    from .core import substitute

    inputs = tuple(Var(s.name, s.sort) for s in symbols)
    return Program(inputs, substitute(output, dict(zip(symbols, inputs, strict=True))))
