"""Read the supported source subset without executing user functions."""

import ast
import inspect
import textwrap
from dataclasses import dataclass
from hashlib import sha256

from .. import ops
from ..array_ops import CONDITIONS
from ..array_ops import size as vector_size
from ..array_ops import sum as vector_sum
from ..core import (
    BOOL,
    REAL,
    Apply,
    Binary,
    Cond,
    Constant,
    Expr,
    Index,
    Length,
    Let,
    Mask,
    Pointwise,
    Power,
    Rearrange,
    Transpose,
    Tuple,
    Unary,
    Var,
    Vector,
    condition,
    shape_of,
)
from ..program import Program
from ..shapes import SHAPINGS, Shaping, record, take
from .tracing import cond, constant_calls


class _Recorded:
    """A value being lowered from source, passed to composites such as mean.

    Arithmetic and the symbolic protocol of ``array_ops`` build nodes, so a
    composite written in Python lowers to the primitives it uses.
    """

    __slots__ = ("_binary", "_build", "_table", "pair")

    def __init__(self, pair, build, binary, table):
        self.pair, self._build, self._binary, self._table = pair, build, binary, table

    def _wrap(self, pair):
        return _Recorded(pair, self._build, self._binary, self._table)

    def _lift(self, other):
        if isinstance(other, _Recorded):
            return other.pair
        if type(other) in (int, float):
            return self._build(Constant, {"value": other}, [])
        raise TypeError(f"unsupported operand: {type(other).__name__}")

    def _op(self, op, other, reverse=False):
        a, b = self.pair, self._lift(other)
        if reverse:
            a, b = b, a
        return self._wrap(self._binary(op, [a, b], self._table, "unsupported operator"))

    def __add__(self, other):
        return self._op(ast.Add(), other)

    def __radd__(self, other):
        return self._op(ast.Add(), other, True)

    def __sub__(self, other):
        return self._op(ast.Sub(), other)

    def __rsub__(self, other):
        return self._op(ast.Sub(), other, True)

    def __mul__(self, other):
        return self._op(ast.Mult(), other)

    def __rmul__(self, other):
        return self._op(ast.Mult(), other, True)

    def __truediv__(self, other):
        return self._op(ast.Div(), other)

    def __rtruediv__(self, other):
        return self._op(ast.Div(), other, True)

    def __neg__(self):
        return self._wrap(self._build(Unary, {"op": "neg"}, [self.pair]))

    # Comparisons, for where(x < 0, ...) in a composite, as traced values have
    # them; a > b is b < a, as in the traced programs.
    def _compare(self, op, other, reverse=False):
        from ..backends.interpret import RELATIONS

        children = [self.pair, self._lift(other)]
        if reverse:
            children.reverse()
        return self._wrap(
            self._binary(op, children, RELATIONS, "unsupported comparison")
        )

    def __lt__(self, other):
        return self._compare(ast.Lt(), other)

    def __le__(self, other):
        return self._compare(ast.LtE(), other)

    def __gt__(self, other):
        return self._compare(ast.Lt(), other, True)

    def __ge__(self, other):
        return self._compare(ast.LtE(), other, True)

    def __eq__(self, other):
        return self._compare(ast.Eq(), other)

    def __ne__(self, other):
        return self._compare(ast.NotEq(), other)

    def __and__(self, other):
        return self._wrap(
            self._build(Binary, {"op": "and"}, [self.pair, self._lift(other)])
        )

    def __or__(self, other):
        return self._wrap(
            self._build(Binary, {"op": "or"}, [self.pair, self._lift(other)])
        )

    def __invert__(self):
        return self._wrap(self._build(Unary, {"op": "not"}, [self.pair]))

    def __pow__(self, exponent):
        if type(exponent) is not int:
            raise ValueError("power requires a literal integer")
        return self._wrap(self._build(Power, {"exponent": exponent}, [self.pair]))

    def _axiom_sum(self):
        return self._wrap(self._build(Unary, {"op": "sum"}, [self.pair]))

    def _axiom_quantify(self, op):
        node = self.pair
        if isinstance(node, Expr) and node.sort is BOOL:
            return self
        return self._wrap(self._build(Unary, {"op": op}, [node]))

    def _axiom_length(self):
        return self._wrap(self._build(Length, {}, [self.pair]))

    def _axiom_shape(self):
        node = self.pair if isinstance(self.pair, Expr) else self.pair[0]
        shape = shape_of(node.sort)
        if "n" in shape:
            raise TypeError("expected an array of fixed size")
        return shape

    def _axiom_rearrange(self, arrays, entries, shape):
        children = [self._lift(a) for a in arrays]
        if not shape:
            raise TypeError("expected an array")
        parameters = {"entries": entries, "shape": shape}
        return self._wrap(self._build(Rearrange, parameters, children))

    def _axiom_apply(self, name, args):
        children = [self._lift(a) for a in args]
        return self._wrap(self._build(Pointwise, {"name": name}, children))


_CONDITION_OPS = ("eq", "ne", "lt", "le", "gt", "ge", "and", "or")
_CORE = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}


def _static_int(node):
    """A composite's static parameter: a literal int in the source."""
    value = (
        ast.literal_eval(node) if isinstance(node, ast.Constant | ast.UnaryOp) else None
    )
    if type(value) is not int:
        raise ValueError("a static parameter takes a literal integer")
    return value


def _literal_index(node):
    """An integer or a slice with literal bounds."""
    if not isinstance(node, ast.Slice):
        return ast.literal_eval(node)
    parts = (node.lower, node.upper, node.step)
    bounds = [None if p is None else ast.literal_eval(p) for p in parts]
    if any(b is not None and type(b) is not int for b in bounds):
        raise ValueError("a slice takes literal integers")
    return slice(*bounds)


def _constant_call(name, args):
    """A registered function of constants inside a composite (arctan(1)), as a
    term rather than its float value."""
    node = Pointwise(name, tuple(Constant(a) for a in args))
    return _Recorded(node, _core_build, _core_binary, _CORE)


def _core_build(kind, parameters, children):
    """Build a core node directly, for composites in the source reader."""
    if kind is Constant:
        return Constant(parameters["value"])
    if kind is Binary and parameters["op"] in _CONDITION_OPS:
        return condition(parameters["op"], *children)
    if kind in (Binary, Unary):
        return kind(parameters["op"], *children)
    if kind is Power:
        return Power(*children, parameters["exponent"])
    if kind is Pointwise:
        return Pointwise(parameters["name"], tuple(children))
    return kind(*children)


def _core_binary(op, children, table, unsupported):
    if type(op) not in table:
        raise ValueError(unsupported)
    return _core_build(Binary, {"op": table[type(op)]}, children)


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
    """Shared source validation for array lowering."""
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
    from ..backends.interpret import RELATIONS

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

    def target(func):
        # Resolve by identity without executing arbitrary attribute lookups.
        # getclosurevars omits globals used only inside a lambda, as in cond.
        bindings = {**fn.__globals__, **inspect.getclosurevars(fn).nonlocals}
        match func:
            case ast.Name(id=name) if name not in env:
                return bindings.get(name)
            case ast.Attribute(value=value, attr=attr):
                owner = target(value)
                if ops.public_namespace(owner):
                    return vars(owner).get(attr)
        return None

    def is_sum(func):
        return target(func) is vector_sum

    def branch(node, operands, path):
        """The body of a function given to cond, applied to the operands."""
        saved = dict(env)
        if isinstance(node, ast.Lambda):
            a = node.args
            names = [p.arg for p in a.posonlyargs + a.args]
            if a.vararg or a.kwarg or a.kwonlyargs or a.defaults:
                raise ValueError("a branch takes positional operands only")
            body = node.body
        elif ops.of(target(node)) or ops.composite(target(node)):
            # A registered function by name, such as anp.log.
            names = [f"operand {k}" for k in range(len(operands))]
            args = [ast.copy_location(ast.Name(n, ast.Load()), node) for n in names]
            body = ast.copy_location(ast.Call(node, args, []), node)
        else:
            raise ValueError(
                f"branch at line {node.lineno} must be a lambda or an Axiom function"
            )
        if len(names) != len(operands):
            raise ValueError(
                f"branch at line {node.lineno} expects {len(names)} operands"
            )
        env.update(zip(names, operands, strict=True))
        try:
            return read(body, path)
        finally:
            env.clear()
            env.update(saved)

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
            case ast.Call(func=ast.Name(id="len") as func, args=[arg], keywords=[]) if (
                on_call is None and target(func) is None and "len" not in env
            ):
                return Length(read(arg, path + (0,)))
            case ast.Call(func=func, args=[arg], keywords=[]) if (
                on_call is None and target(func) is vector_size
            ):
                return Length(read(arg, path + (0,)))
            case ast.Call(func=func, args=args, keywords=[]) if (
                on_call is None and ops.composite(target(func)) is not None
            ):
                defined = ops.composite(target(func))
                recorded = [
                    _static_int(a)
                    if k in defined.static
                    else _Recorded(
                        read(a, path + (k,)), _core_build, _core_binary, _CORE
                    )
                    for k, a in enumerate(args)
                ]
                token = constant_calls.set(_constant_call)
                try:
                    result = ops.composite(target(func))(*recorded)
                finally:
                    constant_calls.reset(token)
                return result.pair if isinstance(result, _Recorded) else result
            case ast.Call(func=func, args=[pred, then, orelse, *args], keywords=[]) if (
                on_call is None and target(func) is cond
            ):
                chosen = read(pred, path + (0,))
                values = [read(a, path + (k,)) for k, a in enumerate(args, 3)]
                # Operands are evaluated once, whichever branch is selected.
                temps = tuple(Var("operand", v.sort) for v in values)
                result = Cond(
                    chosen,
                    branch(then, temps, path + (1,)),
                    branch(orelse, temps, path + (2,)),
                )
                for temp, value in reversed(tuple(zip(temps, values, strict=True))):
                    result = Let(temp, value, result)
                return result
            case ast.Call(func=func, args=args, keywords=[]) if on_call is None and any(
                target(func) is c for c in CONDITIONS
            ):
                recorded = [
                    _Recorded(read(a, path + (k,)), _core_build, _core_binary, _CORE)
                    for k, a in enumerate(args)
                ]
                return target(func)(*recorded).pair
            case ast.Call(func=func, args=args, keywords=[]) if (
                on_call is None and ops.of(target(func)) is not None
            ):
                function = ops.of(target(func))
                values = tuple(read(a, path + (k,)) for k, a in enumerate(args))
                if any(v.sort not in (REAL, BOOL, vector, Mask("n")) for v in values):
                    # Captured programs apply functions to scalars and vectors of length n.
                    raise TypeError(
                        f"{function.name} expects scalars or vectors of length n"
                    )
                return Pointwise(function.name, values)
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
                    return Let(temp, left, condition(_CMP[type(op)], right, temp))
                return condition(
                    _CMP[type(op)], read(a, path + (0,)), read(b, path + (1,))
                )
            case ast.Compare(left=a, ops=links, comparators=rest) if all(
                type(op) in RELATIONS for op in links
            ):
                # 0 < x < 1 holds when each link does. Each term is read once.
                terms = [read(t, path + (k,)) for k, t in enumerate((a, *rest))]
                temps = [Var("term", t.sort) for t in terms]
                result = None
                for op, left, right in zip(links, temps, temps[1:], strict=False):
                    link = condition(RELATIONS[type(op)], left, right)
                    result = link if result is None else Binary("and", result, link)
                for temp, term in reversed(tuple(zip(temps, terms, strict=True))):
                    result = Let(temp, term, result)
                return result
            case ast.BoolOp(op=ast.And(), values=parts):
                # Python's and takes truth values, so vectors need & instead.
                result = read(parts[0], path + (0,))
                for k, part in enumerate(parts[1:], 1):
                    result = Binary("and", result, read(part, path + (k,)))
                return result
            case ast.BinOp(left=a, op=ast.BitAnd() | ast.BitOr() as op, right=b):
                return condition(
                    "and" if isinstance(op, ast.BitAnd) else "or",
                    read(a, path + (0,)),
                    read(b, path + (1,)),
                )
            case ast.UnaryOp(op=ast.Invert(), operand=child):
                return Unary("not", read(child, path + (0,)))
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


def lower_program(fn, params, body, values, ctx, predicate, operators):
    """Lower the array subset of ``fn`` while evaluating it on ``values``.

    Returns the value and a typed program. Each statement is bound by a strict
    ``Let``; later uses share the statement's node, so an interpreter
    evaluates it once and a discarded statement still runs.
    """
    # Report unsupported source before any evaluation, as a separate parse would.
    _walk(fn, params, body, predicate, operators, None, None)
    return _walk(fn, params, body, predicate, operators, values, ctx)


def _walk(fn, params, body, predicate, operators, values, ctx):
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
    from .. import ops

    allowed = operators or ("sum", "size", *SHAPINGS, *ops.public_parts())

    def resolve(node):
        if isinstance(node, ast.Name) and node.id not in env:
            return bindings.get(node.id)
        if isinstance(node, ast.Attribute) and node.attr in allowed:
            owner = resolve(node.value)
            if ops.public_namespace(owner):
                return vars(owner).get(node.attr)
        return None

    def build(kind, parameters, children):
        """Evaluate first, so failures keep the interpreter's diagnostics."""
        if dry:
            return None, None
        nodes = tuple(n for n, _ in children)
        value = step(kind, parameters, tuple(v for _, v in children), ctx)
        if kind is Apply:
            node = Apply(parameters["function"], nodes, value_sort(value))
        elif kind is Constant:
            node = Constant(parameters["value"])
        elif kind in (Binary, Unary):
            node = kind(parameters["op"], *nodes)
        elif kind is Pointwise:
            node = Pointwise(parameters["name"], nodes)
        elif kind is Power:
            node = Power(*nodes, parameters["exponent"])
        elif kind is Index:
            node = Index(*nodes, parameters["index"])
        elif kind is Tuple:
            node = Tuple(nodes)
        elif kind is Rearrange:
            node = Rearrange(nodes, parameters["entries"], parameters["shape"])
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

    conditions = set()

    def rearrange(n, function):
        """Array arguments are expressions, and the others are literals."""
        if operators:
            raise TypeError(f"{function.name} is not an operator")
        if any(k.arg is None for k in n.keywords):
            raise ValueError("expected named arguments")
        keywords = {k.arg: ast.literal_eval(k.value) for k in n.keywords}
        given = list(n.args)
        if function.arrays == "many" and given:
            if not isinstance(given[0], ast.Tuple | ast.List):
                raise ValueError(f"{function.name} expects a literal tuple of arrays")
            given[0] = tuple(given[0].elts)
        arrays, literals = function.split(tuple(given), keywords)
        literals = {
            k: ast.literal_eval(v) if isinstance(v, ast.AST) else v
            for k, v in literals.items()
        }
        values = [emit(a) for a in arrays]
        if dry:
            return None, None
        recorded = [_Recorded(v, build, binary, ARITHMETIC) for v in values]
        return record(
            lambda *xs: function.apply(xs, literals), recorded, function.combine
        ).pair

    def emit(n):
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if operators and isinstance(n, ast.Tuple):
            return build(Tuple, {}, [emit(x) for x in n.elts])
        if isinstance(n, ast.Attribute) and n.attr == "T":
            return build(Transpose, {}, [emit(n.value)])
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "len"
            and resolve(n.func) is None
            and len(n.args) == 1
            and not operators
        ):
            return build(Length, {}, [emit(n.args[0])])
        if isinstance(n, ast.Call) and isinstance(resolve(n.func), Shaping):
            return rearrange(n, resolve(n.func))
        if isinstance(n, ast.Call) and not n.keywords:
            child = resolve(n.func)
            function = ops.of(child)
            if function is not None:
                # A boolean parameter, such as where's condition, takes a comparison.
                conditions.update(
                    id(x)
                    for x, p in zip(n.args, function.params, strict=False)
                    if p is BOOL
                )
            args = [emit(x) for x in n.args]
            if child is vector_sum:
                if operators or len(args) != 1:
                    raise TypeError("sum expects one array")
                return build(Unary, {"op": "sum"}, args)
            if child is vector_size:
                if operators or len(args) != 1:
                    raise TypeError("size expects one vector")
                return build(Length, {}, args)
            defined = ops.composite(child)
            if defined is not None:
                if operators:
                    raise TypeError(f"{defined.name} is not an operator")
                recorded = [
                    _static_int(n.args[k])
                    if k in defined.static
                    else _Recorded(a, build, binary, ARITHMETIC)
                    for k, a in enumerate(args)
                ]

                def constant_call(name, values):
                    constants = [build(Constant, {"value": v}, []) for v in values]
                    node = build(Pointwise, {"name": name}, constants)
                    return _Recorded(node, build, binary, ARITHMETIC)

                token = constant_calls.set(constant_call)
                try:
                    result = defined(*recorded)
                finally:
                    constant_calls.reset(token)
                return result.pair if isinstance(result, _Recorded) else result
            if function is not None:
                if operators or len(args) != len(function.params):
                    raise TypeError(
                        f"{function.name} expects {len(function.params)} arguments"
                    )
                return build(Pointwise, {"name": function.name}, args)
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
            and (
                operators or (predicate and n is body[-1].value) or id(n) in conditions
            )
        ):
            children = [emit(n.left), emit(n.comparators[0])]
            return binary(n.ops[0], children, RELATIONS, "unsupported comparison")
        if isinstance(n, ast.Compare) and id(n) in conditions:
            # A chain such as 0 < x < 1 holds when each link does.
            terms = [emit(n.left), *map(emit, n.comparators)]
            links = [
                binary(op, [a, b], RELATIONS, "unsupported comparison")
                for op, a, b in zip(n.ops, terms, terms[1:], strict=False)
            ]
            result = links[0]
            for link in links[1:]:
                result = build(Binary, {"op": "and"}, [result, link])
            return result
        if (
            isinstance(n, ast.BoolOp)
            and isinstance(n.op, ast.And)
            and id(n) in conditions
        ):
            result = emit(n.values[0])
            for value in n.values[1:]:
                result = build(Binary, {"op": "and"}, [result, emit(value)])
            return result
        if not operators:
            if isinstance(n, ast.Constant) and type(n.value) in (int, float):
                return build(Constant, {"value": n.value}, [])
            if isinstance(n, ast.Subscript) and any(
                isinstance(x, ast.Slice) for x in ast.walk(n.slice)
            ):
                parts = n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]
                index = tuple(map(_literal_index, parts))
                value = emit(n.value)
                if dry:
                    return None, None
                recorded = _Recorded(value, build, binary, ARITHMETIC)
                return record(lambda x: take(x, index), (recorded,)).pair
            if isinstance(n, ast.Subscript):
                index = ast.literal_eval(n.slice)
                indices = index if isinstance(index, tuple) else (index,)
                if not indices or any(type(i) is not int or i < 0 for i in indices):
                    raise ValueError("expected an in-bounds, nonnegative literal index")
                return build(Index, {"index": index}, [emit(n.value)])
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return build(Unary, {"op": "neg"}, [emit(n.operand)])
        raise ValueError(f"unsupported expression: {ast.unparse(n)}")

    for stmt in body[:-1]:
        if (
            not isinstance(stmt, ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
        ):
            raise ValueError("expected straight-line local assignments")
        env[stmt.targets[0].id] = emit(stmt.value)
        statements.append((stmt.targets[0].id, env[stmt.targets[0].id]))
    expr = body[-1].value
    if predicate:
        # Scalar comparisons, possibly chained or joined by and.
        def allow(n):
            if isinstance(n, ast.Compare):
                conditions.add(id(n))
            elif isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
                conditions.add(id(n))
                for value in n.values:
                    allow(value)
            else:
                raise TypeError("expected scalar comparisons joined by and")

        allow(expr)
    result, value = emit(expr)
    if dry:
        return None
    for name, (node, _) in reversed(statements):
        result = Let(Var(name, node.sort), node, result)
    return value, Program(inputs, result)
