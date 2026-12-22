"""Read the supported source subset without executing user functions."""

import ast
import inspect
import sys
import textwrap
from dataclasses import dataclass
from hashlib import sha256

from ..array_ops import sum as vector_sum
from ..core import (
    REAL,
    Apply,
    Assume,
    Binary,
    Constant,
    Expr,
    Index,
    Let,
    Moment,
    Power,
    Transpose,
    Tuple,
    Unary,
    Var,
    Vector,
)
from ..program import Program


def _parse(fn):
    if hasattr(fn, "__wrapped__"):
        raise ValueError("wrapped functions are unsupported")
    source = textwrap.dedent(inspect.getsource(fn))
    nodes = ast.parse(source).body
    if (
        len(nodes) != 1
        or not isinstance(nodes[0], ast.FunctionDef)
        or nodes[0].name != fn.__name__
    ):
        raise ValueError("expected a source-backed function")
    node = nodes[0]
    args = node.args
    decorators = node.decorator_list
    if len(decorators) == 2:
        # During @ax.jit decoration the inner implementation is still a plain
        # function. Only the known outer JIT decorator may be skipped.
        import axiom

        outer = decorators[0]
        outer = outer.func if isinstance(outer, ast.Call) else outer
        if (
            isinstance(outer, ast.Attribute)
            and outer.attr == "jit"
            and isinstance(outer.value, ast.Name)
            and fn.__globals__.get(outer.value.id) is axiom
        ) or (
            isinstance(outer, ast.Name) and fn.__globals__.get(outer.id) is axiom.jit
        ):
            decorators = decorators[1:]
    if (
        args.kwonlyargs
        or args.vararg
        or args.kwarg
        or args.defaults
        or len(decorators) > 1
    ):
        raise ValueError(
            "expected positional inputs without defaults or extra decorators"
        )
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    if not body or not isinstance(body[-1], ast.Return):
        raise ValueError("expected a final return")
    names = [a.arg for a in args.posonlyargs + args.args]
    # Python scopes assignments across the entire function. In particular,
    # getclosurevars on 3.11 can report a global via an unrelated attribute
    # of the same name, even though the call itself uses an unbound local.
    pending = {
        target.id
        for stmt in body
        if isinstance(stmt, ast.Assign)
        for target in stmt.targets
        if isinstance(target, ast.Name)
    }.difference(names)
    for stmt in body:
        if not pending:
            break
        for use in ast.walk(stmt):
            if (
                isinstance(use, ast.Name)
                and isinstance(use.ctx, ast.Load)
                and use.id in pending
            ):
                raise ValueError(f"unbound local {use.id} at line {use.lineno}")
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    pending.discard(target.id)
    return source, names, body


def program(fn):
    """Shared source validation for existing array and probability lowering."""
    _, names, body = _parse(fn)
    return names, body


@dataclass(frozen=True)
class Span:
    source_id: str
    start_line: int
    start_col: int
    end_line: int
    end_col: int


@dataclass(frozen=True)
class SourceTree:
    expr: Expr
    # Child indices identify occurrences, including two uses of the same variable.
    spans: tuple[tuple[tuple[int, ...], Span], ...]


_ARITH = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}
_CMP = {
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "lt",
    ast.GtE: "le",
}


def from_source(fn, parameters: tuple[Var, ...]) -> Program:
    """Build a closed program without executing Python."""
    return Program(parameters, lower(fn, parameters))


def lower(fn, parameters: tuple[Var, ...]) -> Expr:
    """Translate positional real arguments, preserving strict evaluation order."""
    return lower_with_spans(fn, parameters).expr


def lower_with_spans(fn, parameters: tuple[Var, ...]) -> SourceTree:
    return _read(fn, parameters, None)


def lower_calls(fn, parameters, on_call) -> Expr:
    """Let a verifier resolve direct unary calls and retain their strict inputs."""
    return _read(fn, parameters, on_call).expr


def _read(fn, parameters, on_call) -> SourceTree:
    source, names, body = _parse(fn)
    vector = Vector("n")
    allowed = (REAL,) if on_call is not None else (REAL, vector)
    if any(not isinstance(p, Var) or p.sort not in allowed for p in parameters):
        raise TypeError("unsupported parameter sort")
    if len(set(parameters)) != len(parameters):
        raise ValueError("parameters must have distinct identities")
    env = dict(zip(names, parameters, strict=True))
    source_id = sha256(source.encode()).hexdigest()
    spans = []

    def mark(node, path):
        spans.append(
            (
                path,
                Span(
                    source_id,
                    node.lineno,
                    node.col_offset,
                    node.end_lineno,
                    node.end_col_offset,
                ),
            )
        )

    def is_sum(func):
        # Resolve by identity without executing arbitrary attribute lookups.
        scope = inspect.getclosurevars(fn)
        bindings = {**scope.globals, **scope.nonlocals}
        match func:
            case ast.Name(id=name) if name not in env:
                return bindings.get(name) is vector_sum
            case ast.Attribute(value=ast.Name(id=name), attr="sum") if name not in env:
                module = bindings.get(name)
                return (
                    module is sys.modules["axiom"]
                    and vars(module).get("sum") is vector_sum
                )
        return False

    def read(node, path):
        mark(node, path)
        match node:
            case ast.Name(id=name) if name in env:
                return env[name]
            case ast.Call(func=ast.Name(id=name), args=[arg], keywords=[]) if (
                on_call is not None and name not in env
            ):
                scope = inspect.getclosurevars(fn)
                callee = scope.nonlocals.get(name, scope.globals.get(name))
                if not inspect.isfunction(callee):
                    raise ValueError("expected a direct function call")
                actual = read(arg, path + (0,))
                closed = actual
                for var, value in reversed(bindings):
                    closed = Let(var, value, closed)
                formal = Var("arg", actual.sort)
                return Let(formal, actual, on_call(callee, formal, closed))
            case ast.Call(func=func, args=[arg], keywords=[]) if (
                on_call is None and is_sum(func)
            ):
                return Unary("sum", read(arg, path + (0,)))
            case ast.BinOp(left=a, op=ast.MatMult(), right=b):
                mark(node, path + (0,))
                left = read(a, path + (0, 0))
                right = read(b, path + (0, 1))
                if left.sort != vector or right.sort != vector:
                    raise TypeError("dot product expects two symbolic vectors")
                return Unary("sum", Binary("mul", left, right))
            case ast.Constant(value=value) if type(value) in (int, float):
                return Constant(value)
            case ast.UnaryOp(op=ast.USub(), operand=child):
                return Unary("neg", read(child, path + (0,)))
            case ast.BinOp(left=a, op=ast.Pow(), right=ast.Constant(value=n)):
                base = read(a, path + (0,))
                if base.sort == vector and type(n) is int and n == 2:
                    temp = Var("base", vector)
                    mark(node, path + (1,))
                    mark(a, path + (1, 0))
                    mark(a, path + (1, 1))
                    return Let(temp, base, Binary("mul", temp, temp))
                if base.sort is not REAL:
                    raise TypeError("expected a real base and a natural exponent")
                return Power(base, n)
            case ast.BinOp(left=a, op=op, right=b) if type(op) in _ARITH:
                return Binary(
                    _ARITH[type(op)], read(a, path + (0,)), read(b, path + (1,))
                )
            case ast.Compare(left=a, ops=[op], comparators=[b]) if type(op) in _CMP:
                if isinstance(op, (ast.Gt, ast.GtE)):
                    # Bind the left operand before reversing the comparison.
                    left = read(a, path + (0,))
                    temp = Var("left", left.sort)
                    mark(node, path + (1,))
                    right = read(b, path + (1, 0))
                    mark(a, path + (1, 1))
                    return Let(temp, left, Binary(_CMP[type(op)], right, temp))
                return Binary(
                    _CMP[type(op)], read(a, path + (0,)), read(b, path + (1,))
                )
            case _:
                raise ValueError(
                    f"unsupported expression at line {node.lineno}: {ast.unparse(node)}"
                )

    bindings = []
    path = ()
    for stmt in body[:-1]:
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            raise ValueError(f"expected a local assignment at line {stmt.lineno}")
        mark(stmt, path)
        value = read(stmt.value, path + (0,))
        name = stmt.targets[0].id
        env[name] = Var(name, value.sort)
        bindings.append((env[name], value))
        path += (1,)
    if body[-1].value is None:
        raise ValueError("expected a return value")
    result = read(body[-1].value, path)
    for var, value in reversed(bindings):
        result = Let(var, value, result)
    return SourceTree(result, tuple(spans))


def lower_program(
    fn, params, body, values, ctx, predicate, operators, *, probability=None
):
    """Lower the array subset of ``fn`` while evaluating it on ``values``.

    Returns the value and a typed program. Each statement is bound by a strict
    ``Let``; later uses share the statement's node, so an interpreter
    evaluates it once and a discarded statement still runs.
    """
    # Report unsupported source before any evaluation, as a separate parse would.
    _walk(fn, params, body, predicate, operators, probability, None, None)
    return _walk(fn, params, body, predicate, operators, probability, values, ctx)


def _walk(fn, params, body, predicate, operators, probability, values, ctx):
    from ..backends.interpret import ARITHMETIC, RELATIONS, step, value_sort

    dry = ctx is None
    if not dry and len(values) != len(params):
        raise TypeError("wrong number of arguments")
    inputs = (
        ()
        if dry
        else tuple(
            Var(name, value_sort(v)) for name, v in zip(params, values, strict=True)
        )
    )
    env = (
        dict.fromkeys(params, (None, None))
        if dry
        else {p: (x, v) for p, x, v in zip(params, inputs, values, strict=True)}
    )
    scope = inspect.getclosurevars(fn)
    bindings = {**scope.globals, **scope.nonlocals}
    statements = []
    allowed = (
        ("sum", "expect", "assume")
        if probability is not None
        else (operators or ("sum",))
    )

    def resolve(node):
        if isinstance(node, ast.Name) and node.id not in env:
            return bindings.get(node.id)
        if isinstance(node, ast.Attribute) and node.attr in allowed:
            import axiom

            from .. import numpy as axnp

            owner = resolve(node.value)
            if owner is axiom or (owner is axnp and node.attr == "sum"):
                return getattr(owner, node.attr)
        return None

    def build(kind, parameters, children):
        """Evaluate first, so failures keep the interpreter's diagnostics."""
        if dry:
            return None, None
        nodes = tuple(n for n, _ in children)
        value = step(kind, parameters, tuple(v for _, v in children), ctx)
        if kind is Apply:
            node = Apply(parameters["function"], nodes, value_sort(value))
        elif kind is Moment:
            term, rhs, *actuals = nodes
            node = Moment(
                parameters["relation"], parameters["premise"], term, rhs, tuple(actuals)
            )
        elif kind is Constant:
            node = Constant(parameters["value"])
        elif kind in (Binary, Unary):
            node = kind(parameters["op"], *nodes)
        elif kind is Power:
            node = Power(*nodes, parameters["exponent"])
        elif kind is Index:
            node = Index(*nodes, parameters["index"])
        elif kind is Tuple:
            node = Tuple(nodes)
        else:
            node = kind(*nodes)
        return node, value

    def binary(op, children, table, unsupported):
        # Like the interpreter, reject an unknown operator only when evaluating it.
        if type(op) not in table:
            if dry:
                return None, None
            raise ValueError(unsupported)
        return build(Binary, {"op": table[type(op)]}, children)

    def emit(n):
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if operators and isinstance(n, ast.Tuple):
            return build(Tuple, {}, [emit(x) for x in n.elts])
        if isinstance(n, ast.Attribute) and n.attr == "T":
            return build(Transpose, {}, [emit(n.value)])
        if isinstance(n, ast.Call) and not n.keywords:
            child = resolve(n.func)
            args = [emit(x) for x in n.args]
            if child is vector_sum:
                if operators or len(args) != 1:
                    raise TypeError("sum expects one array")
                return build(Unary, {"op": "sum"}, args)
            if not inspect.isfunction(child):
                raise ValueError("expected a direct call to an Axiom function")
            return build(Apply, {"function": child}, args)
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, ast.Pow):
                if (
                    operators
                    or not isinstance(n.right, ast.Constant)
                    or type(n.right.value) is not int
                ):
                    raise ValueError("power requires a literal integer")
                return build(Power, {"exponent": n.right.value}, [emit(n.left)])
            children = [emit(n.left), emit(n.right)]
            return binary(n.op, children, ARITHMETIC, "unsupported binary operator")
        if (
            isinstance(n, ast.Compare)
            and len(n.ops) == 1
            and (operators or (predicate and n is body[-1].value))
        ):
            children = [emit(n.left), emit(n.comparators[0])]
            return binary(n.ops[0], children, RELATIONS, "unsupported comparison")
        if not operators:
            if isinstance(n, ast.Constant) and type(n.value) in (int, float):
                return build(Constant, {"value": n.value}, [])
            if isinstance(n, ast.Subscript):
                index = ast.literal_eval(n.slice)
                indices = index if isinstance(index, tuple) else (index,)
                if not indices or any(type(i) is not int or i < 0 for i in indices):
                    raise ValueError("expected an in-bounds, nonnegative literal index")
                return build(Index, {"index": index}, [emit(n.value)])
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return build(Unary, {"op": "neg"}, [emit(n.operand)])
        raise ValueError(f"unsupported expression: {ast.unparse(n)}")

    def comparison(expr, premise=False):
        from ..probability import expect

        if not isinstance(expr, ast.Compare) or len(expr.ops) != 1:
            raise TypeError("expected a single comparison")
        left = expr.left
        rhs = expr.comparators[0]
        op = expr.ops[0]
        if isinstance(left, ast.Call) and resolve(left.func) is expect:
            if left.keywords or len(left.args) != 1:
                raise TypeError("expect takes one positional expression")
            arg = left.args[0]
            actuals = ()
            if not premise and probability.reference is not None:
                if (
                    not isinstance(arg, ast.Call)
                    or arg.keywords
                    or resolve(arg.func) is not probability.reference
                ):
                    raise ValueError(
                        "expect must directly call the selected specification"
                    )
                actuals = tuple(emit(x) for x in arg.args)
                term = build(Apply, {"function": probability.reference}, actuals)
            else:
                term = emit(arg)
            children = (term, emit(rhs), *actuals)
            if type(op) not in RELATIONS and not dry:
                raise ValueError("unsupported comparison")
            return build(
                Moment,
                {"relation": RELATIONS.get(type(op)), "premise": premise},
                children,
            )
        if not premise:
            raise TypeError("expected ax.expect(expression) on the left")
        return binary(op, (emit(left), emit(rhs)), RELATIONS, "unsupported comparison")

    for stmt in body[:-1]:
        if probability is not None and isinstance(stmt, ast.Expr):
            from ..probability import assume

            node = stmt.value
            if (
                isinstance(node, ast.Call)
                and resolve(node.func) is assume
                and not node.keywords
                and len(node.args) == 1
            ):
                condition = comparison(node.args[0], True)
                statements.append(("assumption", build(Assume, {}, [condition])))
                continue
        if (
            not isinstance(stmt, ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
        ):
            raise ValueError("expected straight-line local assignments")
        env[stmt.targets[0].id] = emit(stmt.value)
        statements.append((stmt.targets[0].id, env[stmt.targets[0].id]))
    expr = body[-1].value
    if predicate and (not isinstance(expr, ast.Compare) or len(expr.ops) != 1):
        raise TypeError("expected a scalar comparison")
    result, value = comparison(expr) if probability is not None else emit(expr)
    if dry:
        return None
    for name, (node, _) in reversed(statements):
        result = Let(Var(name, node.sort), node, result)
    return value, Program(inputs, result)
