"""Equivalence of independently written, real arithmetic array programs."""

import ast
import inspect
import textwrap
from dataclasses import dataclass, replace
from fractions import Fraction

from . import array_ops
from .lean import Report, run_lean
from .series import Series, pointwise


@dataclass(frozen=True)
class _Shape:
    dims: tuple[int | str, ...]
    symmetric: bool = False

    def __post_init__(self):
        if self.dims == ("n",):
            return
        if any(type(n) is not int or n <= 0 for n in self.dims):
            raise ValueError("dimensions must be positive integers")


Real = _Shape(())


class Vector:
    def __class_getitem__(cls, n):
        return _Shape((n,))


class Matrix:
    def __class_getitem__(cls, dims):
        m, n = dims
        return _Shape((m, n))


class SymmetricMatrix:
    def __class_getitem__(cls, n):
        return _Shape((n, n), True)


def spec(fn):
    """Declare a mathematical reference function, preserving normal Python calls."""
    if (
        not inspect.isfunction(fn)
        or hasattr(fn, "__axiom_impl__")
        or hasattr(fn, "__axiom__")
    ):
        raise TypeError("expected a plain reference function")
    fn.__axiom_spec__ = True
    return fn


def implements(reference, *, requires=None, ensures=None):
    """Pair an implementation with a spec by positional argument order."""
    if not getattr(reference, "__axiom_spec__", False):
        raise TypeError("reference needs @ax.spec")

    def decorate(fn):
        if not inspect.isfunction(fn) or any(
            hasattr(fn, k) for k in ("__axiom__", "__axiom_spec__", "__axiom_impl__")
        ):
            raise TypeError("expected a plain implementation")
        fn.__axiom_requires__ = requires
        fn.__axiom_ensures__ = ensures
        fn.__axiom_impl__ = reference
        return fn

    return decorate


def _annotation(value):
    if isinstance(value, _Shape):
        return value
    # Postponed annotations are data. Never eval them.
    if isinstance(value, str):
        node = ast.parse(value, mode="eval").body
        if ast.unparse(node) in ("Real", "ax.Real", "axiom.Real"):
            return Real
        if isinstance(node, ast.Subscript):
            name = ast.unparse(node.value).removeprefix("ax.").removeprefix("axiom.")
            if name in ("Vector", "Matrix", "SymmetricMatrix"):
                return {
                    "Vector": Vector,
                    "Matrix": Matrix,
                    "SymmetricMatrix": SymmetricMatrix,
                }[name][ast.literal_eval(node.slice)]
    raise TypeError(
        "annotate spec inputs with ax.Real, ax.Vector[n], ax.Matrix[m,n] or ax.SymmetricMatrix[n]"
    )


def _program(fn):
    if hasattr(fn, "__wrapped__"):
        raise ValueError("wrapped functions are unsupported")
    nodes = ast.parse(textwrap.dedent(inspect.getsource(fn))).body
    if (
        len(nodes) != 1
        or not isinstance(nodes[0], ast.FunctionDef)
        or nodes[0].name != fn.__name__
    ):
        raise ValueError("expected a source-backed function")
    node = nodes[0]
    args = node.args
    if (
        args.kwonlyargs
        or args.vararg
        or args.kwarg
        or args.defaults
        or len(node.decorator_list) > 1
    ):
        raise ValueError(
            "expected positional inputs without defaults or extra decorators"
        )
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    if not body or not isinstance(body[-1], ast.Return):
        raise ValueError("expected a final return")
    return [a.arg for a in args.posonlyargs + args.args], body


def _lower(
    fn, values, call, obligations, expansions, predicate=False, *, arithmetic=None
):
    params, body = _program(fn)
    env = dict(zip(params, values, strict=True))
    scope = inspect.getclosurevars(fn)
    bindings = {**scope.globals, **scope.nonlocals}

    def resolve(node):
        if isinstance(node, ast.Name) and node.id not in env:
            return bindings.get(node.id)
        if isinstance(node, ast.Attribute) and node.attr == "sum":
            import axiom

            if resolve(node.value) is axiom:
                return axiom.sum
        return None

    def emit(n):
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            v = Fraction(n.value)
            if arithmetic:
                return v
            return (
                f"(({v.numerator} : ℝ) / {v.denominator})"
                if v.denominator != 1
                else f"({v.numerator} : ℝ)"
            )
        if isinstance(n, ast.Subscript):
            x = emit(n.value)
            if arithmetic:
                return x[ast.literal_eval(n.slice)]
            for i in n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]:
                if (
                    not isinstance(x, tuple)
                    or not isinstance(i, ast.Constant)
                    or type(i.value) is not int
                    or not 0 <= i.value < len(x)
                ):
                    raise ValueError("expected an in-bounds, nonnegative literal index")
                x = x[i.value]
            return x
        if isinstance(n, ast.Attribute) and n.attr == "T":
            x = emit(n.value)
            if arithmetic:
                return x.T
            if isinstance(x, tuple):
                return tuple(zip(*x, strict=True)) if isinstance(x[0], tuple) else x
        if isinstance(n, ast.Call) and not n.keywords:
            callee = resolve(n.func)
            args = [emit(x) for x in n.args]
            if arithmetic and callee is array_ops.sum:
                return Fraction(array_ops.sum(*args))
            if (
                callee is array_ops.sum
                and len(args) == 1
                and isinstance(args[0], Series)
            ):
                return args[0].total(expansions)
            if (
                callee is array_ops.sum
                and len(args) == 1
                and isinstance(args[0], tuple)
            ):
                return array_ops.reduce_sum(args[0])
            if inspect.isfunction(callee):
                return call(callee, args)
            raise ValueError("expected a direct call to an Axiom function")
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            item = emit(n.operand)
            if arithmetic:
                return -item
            if isinstance(item, Series):
                return pointwise(ast.Sub(), "(0 : ℝ)", item, None)
            return array_ops.negate(item)
        if isinstance(n, ast.BinOp):
            exponent = n.right.value if isinstance(n.right, ast.Constant) else None
            a, b = emit(n.left), emit(n.right)
            if arithmetic:
                return arithmetic(n.op, a, exponent if isinstance(n.op, ast.Pow) else b)
            if isinstance(a, Series) or isinstance(b, Series):
                if isinstance(n.op, ast.MatMult):
                    if not isinstance(a, Series) or not isinstance(b, Series):
                        raise TypeError("inner product needs two symbolic vectors")
                    return pointwise(ast.Mult(), a, b, None).total(expansions)
                return pointwise(n.op, a, b, exponent)
            return array_ops.binary(n.op, a, b, exponent, obligations)
        raise ValueError(f"unsupported expression: {ast.unparse(n)}")

    for stmt in body[:-1]:
        if (
            not isinstance(stmt, ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
        ):
            raise ValueError("expected straight-line local assignments")
        env[stmt.targets[0].id] = emit(stmt.value)
    expr = body[-1].value
    if not predicate:
        return emit(expr)
    if not isinstance(expr, ast.Compare) or len(expr.ops) != 1:
        raise TypeError("expected a scalar comparison")
    a, b = emit(expr.left), emit(expr.comparators[0])
    if arithmetic:
        return arithmetic(expr.ops[0], a, b)
    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("expected scalar predicate operands")
    op = type(expr.ops[0])
    if op in (ast.Gt, ast.GtE):
        a, b = b, a
    symbol = {
        ast.Gt: "<",
        ast.Lt: "<",
        ast.GtE: "≤",
        ast.LtE: "≤",
        ast.Eq: "=",
        ast.NotEq: "≠",
    }.get(op)
    if not symbol:
        raise ValueError("unsupported comparison")
    return f"{a} {symbol} {b}"


def _equal(a, b):
    if isinstance(a, str) and isinstance(b, str):
        return [f"{a} = {b}"]
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        return [goal for x, y in zip(a, b, strict=True) for goal in _equal(x, y)]
    raise ValueError("result shapes differ")


def _inputs(shapes):
    # Each independent entry gets its own universally quantified real.
    names = []

    def fresh():
        names.append(f"x{len(names)}")
        return names[-1]

    def array(shape):
        if shape.dims == ("n",):
            return Series.variable(fresh())
        if not shape.dims:
            return fresh()
        if len(shape.dims) == 1:
            return tuple(fresh() for _ in range(shape.dims[0]))
        m, n = shape.dims
        rows = []
        for i in range(m):
            rows.append(
                tuple(
                    rows[j][i] if shape.symmetric and j < i else fresh()
                    for j in range(n)
                )
            )
        return tuple(rows)

    values = [array(s) for s in shapes]
    return names, values


def _replace(x, bindings):
    if isinstance(x, str):
        return bindings[x]
    return tuple(_replace(y, bindings) for y in x)


def _shapes(ref, inputs=()):
    labels, _ = _program(ref)
    if inputs and any(k in ref.__annotations__ for k in labels):
        raise ValueError("explicit shapes cannot override a declared specification")
    shapes = inputs or tuple(_annotation(ref.__annotations__.get(k)) for k in labels)
    if (
        not labels
        or len(shapes) != len(labels)
        or not all(isinstance(s, _Shape) for s in shapes)
    ):
        raise ValueError("expected one shape per parameter")
    return labels, shapes


def _validate(value, shape):
    if isinstance(value, Series):
        if shape.dims != ("n",):
            raise ValueError("call argument shape mismatch")
        return
    dims = []
    item = value
    while isinstance(item, tuple):
        dims.append(len(item))
        item = item[0]
    if tuple(dims) != shape.dims:
        raise ValueError("call argument shape mismatch")
    if shape.symmetric and value != tuple(zip(*value, strict=True)):
        raise ValueError("call requires a structurally symmetric matrix")


@dataclass
class _Task:
    labels: list
    names: list
    values: list
    assumptions: list
    goals: list
    candidates: list
    children: list
    vectors: tuple
    expansions: tuple


def _compile(fn, ref, inputs, tasks, active):
    if fn in active:
        raise ValueError("recursive calls require induction")
    if fn in tasks:
        return
    labels, shapes = _shapes(ref, inputs)
    names, values = _inputs(shapes)
    vectors = tuple(v.terms[0][1][0] for v in values if isinstance(v, Series))
    expansions = {}
    children = []
    obligations = []
    stack = active | {fn}

    def lower(target, args, trail, allow_impl=False, predicate=False):
        if target in trail:
            raise ValueError("recursive calls require induction")

        def call(child, actual):
            spec = getattr(child, "__axiom_impl__", None)
            if spec is not None:
                if not allow_impl:
                    raise ValueError(
                        "mathematical specifications may only call other specs"
                    )
                _compile(child, spec, (), tasks, stack)
                if child not in children:
                    children.append(child)
            elif getattr(child, "__axiom_spec__", False):
                spec = child
            else:
                raise ValueError("call needs @ax.spec or @ax.implements")
            _, params = _shapes(spec)
            for arg, shape in zip(actual, params, strict=True):
                _validate(arg, shape)
            if child is not spec and child.__axiom_requires__ is not None:
                obligations.append(
                    lower(
                        child.__axiom_requires__,
                        actual,
                        trail | {target},
                        predicate=True,
                    )
                )
            return lower(spec, actual, trail | {target})

        return _lower(target, args, call, obligations, expansions, predicate)

    assumptions = []
    guard = getattr(fn, "__axiom_requires__", None)
    if guard is not None:
        assumptions.append(lower(guard, values, set(), predicate=True))
        if obligations:
            raise ValueError("preconditions must be total")
    reference = lower(ref, values, set())
    actual = lower(fn, values, set(), allow_impl=True)
    goals = _equal(reference, actual)
    post = getattr(fn, "__axiom_ensures__", None)
    if post is not None:
        extra = len(_program(post)[0]) - len(values) - 1
        if extra < 0:
            raise ValueError("postcondition needs inputs and result")
        arbitrary = [f"x{i}" for i in range(len(names), len(names) + extra)]
        names.extend(arbitrary)
        goals.append(
            lower(post, [*values, reference, *arbitrary], set(), predicate=True)
        )
    candidates = [reference] if isinstance(reference, str) and post is not None else []
    tasks[fn] = _Task(
        labels,
        names,
        values,
        assumptions,
        list(dict.fromkeys(obligations + goals)),
        candidates,
        children,
        vectors,
        tuple(expansions.items()),
    )


def _check(task, cache):
    from .real_proofs import prove

    key = tuple(map(tuple, (task.names, task.assumptions, task.goals, task.candidates)))
    key += (task.vectors, task.expansions)
    if key in cache:
        return replace(cache[key], reused=True)
    proof = prove(
        task.names,
        task.assumptions,
        task.goals,
        candidates=task.candidates,
        vectors=task.vectors,
        expansions=task.expansions,
    )
    if proof.status == "PROVED":
        cache[key] = proof
        return proof
    if (
        task.vectors
        or task.assumptions
        or task.candidates
        or any("≠" in g for g in task.goals)
    ):
        return proof
    names = task.names
    params = " ".join(names)
    goal = " ∧ ".join(task.goals)
    point = dict(zip(names, range(1, len(names) + 1), strict=True))
    args = " ".join(map(str, point.values()))
    negative = run_lean(
        f"""import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.Ring
theorem witness : ¬ (∀ ({params} : ℝ), {goal}) := by
  intro h
  have bad := h {args}
  norm_num at bad
#print axioms witness
""",
        "witness",
    )
    if negative.status == "PROVED":
        example = dict(
            zip(task.labels, (_replace(x, point) for x in task.values), strict=True)
        )
        return Report("REFUTED", negative.source, negative.diagnostics, example)
    return proof


def verify_equivalence(fn, inputs, ref, cache=None):
    if not getattr(ref, "__axiom_spec__", False):
        raise TypeError("against must reference an @ax.spec function")
    tasks = {}
    try:
        _compile(fn, ref, inputs, tasks, set())
    except (ValueError, TypeError, OSError, SyntaxError, OverflowError) as e:
        return Report("UNSUPPORTED", "", str(e))
    proofs = {}
    cache = {} if cache is None else cache
    for component, task in tasks.items():
        failed = next((c for c in task.children if proofs[c].status != "PROVED"), None)
        if failed is not None:
            proof = Report(
                "UNKNOWN",
                "",
                f"Unproved dependency {failed.__name__}: {proofs[failed].status}",
            )
        else:
            proof = _check(task, cache)
        proofs[component] = replace(
            proof,
            dependencies=tuple((c.__name__, proofs[c].status) for c in task.children),
            steps=tuple(proofs[c] for c in task.children),
        )
    return proofs[fn]
