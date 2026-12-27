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
    NUMBERS,
    ONE,
    REAL,
    Apply,
    At,
    Below,
    Binary,
    Cond,
    Constant,
    DirectSum,
    Entry,
    Entrywise,
    Expr,
    Eye,
    Fourier,
    Full,
    Get,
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
    Product,
    Put,
    PutAt,
    Rearrange,
    Reduce,
    Require,
    Stack,
    Transpose,
    Tuple,
    Unary,
    Var,
    Vector,
    While,
    entry_of,
    shape_of,
    size_names,
    size_value,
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
        if isinstance(value, tuple):
            return complex(*map(self.literal, value))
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
    # One slot, or one per result of a program that returns a tuple.
    output: int | tuple[int, ...]
    n: int | None = None
    sizes: tuple = ()
    # Sizes with other names than n.
    lengths: tuple[tuple[str, int], ...] = ()

    def validate(self, programs=None):
        """Check the instructions and signature against the frozen source."""
        again = lower(
            self.source,
            self.policy,
            n=self.n,
            sizes=dict(self.sizes),
            programs=programs,
            lengths=dict(self.lengths),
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
    "scale": "scale",
}


def lower(
    program: Program,
    policy: ScalarPolicy,
    *,
    n: int | None = None,
    sizes: dict | None = None,
    programs=None,
    lengths: dict[str, int] | None = None,
) -> NumericalProgram:
    """Preserve strict evaluation. This conversion makes no error-bound claim.

    ``n`` is the size named n of vectors and matrices, ``lengths`` gives sizes
    with other names, ``sizes`` maps named spaces of
    operator inputs to dimensions, and ``programs`` resolves calls by
    ``(function, False)`` to their lowered source programs.
    """
    if not isinstance(policy, ScalarPolicy):
        raise TypeError("expected a scalar policy")
    names = size_names(x.sort for x in program.inputs)
    if "n" in names and (type(n) is not int or n < 0):
        raise ValueError("supply a nonnegative vector length n")
    if "n" not in names and n is not None:
        raise ValueError("programs without symbolic vectors have no length n")
    lengths = dict(lengths or {})
    if set(lengths) != set(names) - {"n"} or any(
        type(v) is not int or v < 0 for v in lengths.values()
    ):
        raise ValueError(f"supply one nonnegative length for each of {names}")
    actual = {**lengths, "n": n}
    sizes = dict(sizes or {})
    sizes.setdefault(ONE, 1)

    def size(space):
        if isinstance(space, DirectSum):
            return size(space.left) + size(space.right)
        if space not in sizes:
            raise ValueError(f"cannot infer dimension for {space.name}")
        return sizes[space]

    def shape(sort):
        if sort in (*NUMBERS, BOOL) or isinstance(sort, Below):
            return ()
        if isinstance(sort, Vector | Matrix | Stack | Mask):
            return tuple(size_value(d, actual) for d in shape_of(sort))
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

    def rows(node, scope) -> int:
        """Independent steps, which a backend can run at the same time."""
        count = size_value(node.stop.size, actual)
        emit(node.stop, scope)
        body = block(node.output, (node.index,), scope)
        return append(
            "map",
            (),
            (body, (count, *shape(node.output.sort)), entry_of(node.output.sort)),
        )

    def loop(node, scope) -> int:
        if not node.states:
            return rows(node, scope)
        stop = emit(node.stop, scope)
        init = tuple(emit(e, scope) for e in node.init)
        # The loops that read one loop's states differ only in output.
        inside = node.step.free_variables | node.output.free_variables
        outer = frozenset((id(v), scope[v]) for v in inside if v in scope)
        each = id(node.output) if node.each else None
        bound = tuple(map(id, (node.index, *node.states)))
        key = ("steps", id(node.step), bound, each, stop, init, outer)
        if key not in memo:
            length = isinstance(node.stop, Length)
            count = size_value(node.stop.size, actual) if length else None
            literal = (steps(node, scope), count, node.output.sort)
            memo[key] = (node, append("loop", (stop, *init), literal))
        result = memo[key][1]
        if node.each:
            values = append("item", (result,), len(init))
            return append("all", (values,)) if node.sort is BOOL else values
        inner = {s: append("item", (result,), k) for k, s in enumerate(node.states)}
        return emit(node.output, {**scope, **inner})

    def repeated(node, scope) -> int:
        if node.kind != "value":
            raise TypeError("an obligation of a loop has no numerical program")
        init = tuple(emit(e, scope) for e in node.init)
        inside = node.condition.free_variables | node.step.free_variables
        outer = frozenset((id(v), scope[v]) for v in inside if v in scope)
        bound = tuple(map(id, node.states))
        key = ("while", id(node.condition), id(node.step), bound, init, outer)
        if key not in memo:
            blocks = tuple(
                block(e, node.states, scope) for e in (node.condition, node.step)
            )
            memo[key] = (node, append("while", init, blocks))
        result = memo[key][1]
        inner = {s: append("item", (result,), k) for k, s in enumerate(node.states)}
        return emit(node.output, {**scope, **inner})

    def steps(node, scope) -> Block:
        outputs = (node.output,) if node.each else ()
        return block(node.step, (node.index, *node.states), scope, outputs)

    def block(expr, bound, scope, outputs=()) -> Block:
        """Instructions computing expr, which may be a tuple, and the outputs."""
        nonlocal memo
        start, outer = len(code), memo
        memo = dict(outer)
        inner = {**scope, **{v: append("argument", (), k) for k, v in enumerate(bound)}}
        body = expr
        while isinstance(body, Let):
            inner[body.var] = emit(body.value, inner)
            body = body.body
        parts = body.items if isinstance(body, Tuple) else (body,)
        if len(parts) != (
            len(expr.sort.items) if isinstance(expr.sort, Product) else 1
        ):
            raise TypeError("unsupported loop step")
        results = tuple(emit(e, inner) for e in parts)
        results += tuple(emit(e, inner) for e in outputs)
        found = Block(tuple(code[start:]), results)
        del code[start:]
        memo = outer
        return found

    def instruction(node, scope):
        match node:
            case Loop():
                return loop(node, scope)
            case While():
                return repeated(node, scope)
            case At():
                return append("at", [emit(c, scope) for c in node.children])
            case PutAt():
                return append("put_at", [emit(c, scope) for c in node.children])
            case Eye():
                emit(node.length, scope)
                return append("eye", (), shape(node.sort)[0])
            case Full():
                return append("full", (emit(node.value, scope),), shape(node.sort))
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
                length = size_value(node.size, actual)
                return append("literal", (), policy.literal(length), Fraction(length))
            case Rearrange():
                # Positions in the operands' entries laid end to end.
                starts = [0]
                for arg in node.args:
                    starts.append(starts[-1] + math.prod(shape(arg.sort)))
                positions = tuple(starts[k] + i for k, i in node.entries)
                args = [emit(a, scope) for a in node.args]
                return append("rearrange", args, (positions, node.shape))
            case Get():
                return append("get", (emit(node.arg, scope),), node.index)
            case Put():
                args = [emit(a, scope) for a in node.children]
                return append("put", args, node.index)
            case Reduce():
                how = (node.op, node.axis, node.running)
                return append("reduce", (emit(node.arg, scope),), how)
            case Fourier():
                literal = node.kind, size_value(node.size, actual)
                return append("fourier", (emit(node.arg, scope),), literal)
            case Transpose():
                return append("transpose", (emit(node.arg, scope),))
            case Entry():
                return append("entry", (emit(node.args[0], scope),))
            case Operator(op="number"):
                exact = Fraction(node.name)
                return append("number", (), policy.literal(exact), exact)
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
            case Unary(op="expect" | "integrable"):
                pass
            case Unary() | Binary():
                return append(node.op, [emit(c, scope) for c in node.children])
        raise TypeError(f"unsupported numerical expression: {type(node).__name__}")

    def results(node, scope):
        if isinstance(node, Let):
            value = emit(node.value, scope)
            return results(node.body, {**scope, node.var: value})
        if isinstance(node, Tuple):
            return tuple(emit(e, scope) for e in node.items)
        return emit(node, scope)

    output = results(program.body, inputs)
    return NumericalProgram(
        program,
        policy,
        shapes,
        tuple(code),
        output,
        n,
        tuple(sorted(sizes.items(), key=lambda item: item[0].name)),
        tuple(sorted(lengths.items())),
    )


def operator_program(symbols, output) -> Program:
    """Bind operator symbols to program inputs of the same sort."""
    from .core import substitute

    inputs = tuple(Var(s.name, s.sort) for s in symbols)
    return Program(inputs, substitute(output, dict(zip(symbols, inputs, strict=True))))
