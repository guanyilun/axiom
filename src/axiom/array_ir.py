"""Straight-line expression graphs shared by proof, exact and JAX interpreters."""

import ast
import inspect
from dataclasses import dataclass
from fractions import Fraction

from . import array_ops
from .series import Series, pointwise
from .terms import Sort, Term, fold


@dataclass(frozen=True)
class ArrayTerm(Term):
    op: str
    args: tuple
    sort: Sort
    value: object = None


def formal_sort(value):
    """Recover dimensions from the checked formal interpreter's values."""
    if isinstance(value, Series):
        return Sort("array", ("n",))
    if isinstance(value, tuple):
        children = tuple(map(formal_sort, value))
        if children and all(x == children[0] for x in children):
            return Sort("array", (len(value), *children[0].shape))
        return Sort("tuple", children)
    return Sort("real")


@dataclass(frozen=True)
class Program:
    arity: int
    statements: tuple[ArrayTerm, ...]
    expression: ArrayTerm

    def evaluate(
        self,
        inputs,
        call,
        *,
        arithmetic=None,
        reduction=None,
        literal=Fraction,
        obligations=None,
        expansions=None,
        capture=False,
        probability=None,
    ):
        if len(inputs) != self.arity:
            raise TypeError("wrong number of arguments")
        typed = {}

        def visit(node, args):
            op, value = node.op, node.value
            if op == "input":
                out = inputs[value]
            elif op == "call":
                out = call(value, args)
            elif op == "assume":
                out = args[0]
                probability.premises.append(out)
            elif op == "moment":
                operator, premise = value
                if not premise:
                    probability.arguments = tuple(args[2:])
                out = probability.moment(args[0], operator(), args[1], premise)
            elif op == "tuple":
                out = tuple(args)
            elif arithmetic is None:
                out = _formal(node, args, obligations, expansions)
            elif op == "literal":
                out = literal(value)
            elif op == "index":
                out = args[0][value]
            elif op == "transpose":
                if not hasattr(args[0], "T"):
                    raise TypeError("transpose expects an array or operator")
                out = args[0].T
            elif op == "sum":
                out = (
                    reduction(args[0])
                    if reduction
                    else Fraction(array_ops.sum(args[0]))
                )
            elif op == "neg":
                out = -args[0]
            elif op == "pow":
                out = arithmetic(ast.Pow(), args[0], value)
            else:
                out = arithmetic(value(), *args)
            if capture:
                sort = Sort("predicate") if op == "compare" else formal_sort(out)
                typed[id(node)] = ArrayTerm(
                    op, tuple(typed[id(arg)] for arg in node.args), sort, value
                )
            return out

        result = fold(self.expression, visit, statements=self.statements)
        if capture:
            return result, Program(
                self.arity,
                tuple(typed[id(x)] for x in self.statements),
                typed[id(self.expression)],
            )
        return result


def parse(fn, params, body, predicate, operators, *, probability=None):
    """Capture calls by identity once, before either backend runs."""
    pending = Sort("unresolved")
    env = {name: ArrayTerm("input", (), pending, i) for i, name in enumerate(params)}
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

            from . import numpy as axnp

            owner = resolve(node.value)
            if owner is axiom or (owner is axnp and node.attr == "sum"):
                return getattr(owner, node.attr)
        return None

    def push(op, args=(), value=None):
        return ArrayTerm(op, tuple(args), pending, value)

    def emit(n):
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if operators and isinstance(n, ast.Tuple):
            return push("tuple", map(emit, n.elts))
        if isinstance(n, ast.Attribute) and n.attr == "T":
            return push("transpose", [emit(n.value)])
        if isinstance(n, ast.Call) and not n.keywords:
            child = resolve(n.func)
            args = [emit(x) for x in n.args]
            if child is array_ops.sum:
                if operators or len(args) != 1:
                    raise TypeError("sum expects one array")
                return push("sum", args)
            if not inspect.isfunction(child):
                raise ValueError("expected a direct call to an Axiom function")
            return push("call", args, child)
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, ast.Pow):
                if (
                    operators
                    or not isinstance(n.right, ast.Constant)
                    or type(n.right.value) is not int
                ):
                    raise ValueError("power requires a literal integer")
                return push("pow", [emit(n.left)], n.right.value)
            return push("binary", [emit(n.left), emit(n.right)], type(n.op))
        if (
            isinstance(n, ast.Compare)
            and len(n.ops) == 1
            and (operators or (predicate and n is body[-1].value))
        ):
            return push(
                "compare", [emit(n.left), emit(n.comparators[0])], type(n.ops[0])
            )
        if not operators:
            if isinstance(n, ast.Constant) and type(n.value) in (int, float):
                return push("literal", value=n.value)
            if isinstance(n, ast.Subscript):
                index = ast.literal_eval(n.slice)
                indices = index if isinstance(index, tuple) else (index,)
                if not indices or any(type(i) is not int or i < 0 for i in indices):
                    raise ValueError("expected an in-bounds, nonnegative literal index")
                return push("index", [emit(n.value)], index)
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return push("neg", [emit(n.operand)])
        raise ValueError(f"unsupported expression: {ast.unparse(n)}")

    def comparison(expr, premise=False):
        from .probability import expect

        if not isinstance(expr, ast.Compare) or len(expr.ops) != 1:
            raise TypeError("expected a single comparison")
        left = expr.left
        rhs = expr.comparators[0]
        op = type(expr.ops[0])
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
                term = push("call", actuals, probability.reference)
            else:
                term = emit(arg)
            return push("moment", (term, emit(rhs), *actuals), (op, premise))
        if not premise:
            raise TypeError("expected ax.expect(expression) on the left")
        return push("compare", (emit(left), emit(rhs)), op)

    for stmt in body[:-1]:
        if probability is not None and isinstance(stmt, ast.Expr):
            from .probability import assume

            node = stmt.value
            if (
                isinstance(node, ast.Call)
                and resolve(node.func) is assume
                and not node.keywords
                and len(node.args) == 1
            ):
                statements.append(push("assume", [comparison(node.args[0], True)]))
                continue
        if (
            not isinstance(stmt, ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
        ):
            raise ValueError("expected straight-line local assignments")
        env[stmt.targets[0].id] = emit(stmt.value)
        statements.append(env[stmt.targets[0].id])
    expr = body[-1].value
    if predicate and (not isinstance(expr, ast.Compare) or len(expr.ops) != 1):
        raise TypeError("expected a scalar comparison")
    result = comparison(expr) if probability is not None else emit(expr)
    return Program(len(params), tuple(statements), result)


def _formal(node, args, obligations, expansions):
    op, value = node.op, node.value
    if op == "literal":
        v = Fraction(value)
        return (
            f"(({v.numerator} : ℝ) / {v.denominator})"
            if v.denominator != 1
            else f"({v.numerator} : ℝ)"
        )
    a = args[0]
    if op == "index":
        for i in value if isinstance(value, tuple) else (value,):
            if not isinstance(a, tuple) or i >= len(a):
                raise ValueError("expected an in-bounds, nonnegative literal index")
            a = a[i]
        return a
    if op == "transpose":
        if not isinstance(a, tuple):
            raise TypeError("transpose expects an array")
        return tuple(zip(*a, strict=True)) if isinstance(a[0], tuple) else a
    if op == "sum":
        if isinstance(a, Series):
            return a.total(expansions)
        if not isinstance(a, tuple):
            raise TypeError("sum expects an array")
        return array_ops.reduce_sum(a)
    if op == "neg":
        return (
            pointwise(ast.Sub(), "(0 : ℝ)", a, None)
            if isinstance(a, Series)
            else array_ops.negate(a)
        )
    if op == "compare":
        return comparison_text(a, value(), args[1])
    exponent = value if op == "pow" else None
    operator = ast.Pow() if op == "pow" else value()
    b = f"({value} : ℝ)" if op == "pow" else args[1]
    if isinstance(a, Series) or isinstance(b, Series):
        if isinstance(operator, ast.MatMult):
            if not isinstance(a, Series) or not isinstance(b, Series):
                raise TypeError("inner product needs two symbolic vectors")
            return pointwise(ast.Mult(), a, b, None).total(expansions)
        return pointwise(operator, a, b, exponent)
    return array_ops.binary(operator, a, b, exponent, obligations)


def comparison_text(a, operator, b):
    value = type(operator)
    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("expected scalar predicate operands")
    if value in (ast.Gt, ast.GtE):
        a, b = b, a
    symbol = {
        ast.Gt: "<",
        ast.Lt: "<",
        ast.GtE: "≤",
        ast.LtE: "≤",
        ast.Eq: "=",
        ast.NotEq: "≠",
    }.get(value)
    if not symbol:
        raise ValueError("unsupported comparison")
    return f"{a} {symbol} {b}"
