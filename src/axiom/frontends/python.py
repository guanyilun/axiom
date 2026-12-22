"""Read the supported source subset without executing user functions."""

import ast
import inspect
import sys
import textwrap
from dataclasses import dataclass
from hashlib import sha256

from ..array_ops import sum as vector_sum
from ..core import REAL, Binary, Constant, Expr, Let, Power, Unary, Var, Vector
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
