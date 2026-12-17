"""Equivalence of independently written, real arithmetic array programs."""

import ast
import inspect
import textwrap
from dataclasses import dataclass, replace

from . import array_ir
from .ir import Expr
from .lean import Obligation, Report, describe, run_lean
from .series import Series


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
    return [a.arg for a in args.posonlyargs + args.args], body


def _lower(
    fn,
    values,
    call,
    obligations,
    expansions,
    predicate=False,
    *,
    arithmetic=None,
    operators=(),
    programs=None,
):
    if programs is None:
        programs = {}
    key = (fn, predicate)
    if key not in programs:
        programs[key] = array_ir.parse(fn, *_program(fn), predicate, operators)
    program = programs[key]
    capture = arithmetic is None and program.expression.sort.kind == "unresolved"
    result = program.evaluate(
        values,
        call,
        arithmetic=arithmetic,
        obligations=obligations,
        expansions=expansions,
        capture=capture,
    )
    if capture:
        result, programs[key] = result
    return result


def _equal(a, b):
    if isinstance(a, Series) and isinstance(b, Series):
        return [f"∀ i : Fin n, {a.expression} = {b.expression}"]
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
    kinds: dict
    expressions: tuple
    facts: tuple


def _compile(fn, ref, inputs, tasks, active, programs=None, *, original=None):
    if programs is None:
        programs = {}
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
    helper_guards = set()
    stack = active | {fn}

    def lower(target, args, trail, allow_impl=False, predicate=False, program=None):
        if target in trail:
            raise ValueError("recursive calls require induction")

        def call(child, actual):
            spec = getattr(child, "__axiom_impl__", None)
            if spec is not None:
                if not allow_impl:
                    raise ValueError(
                        "mathematical specifications may only call other specs"
                    )
                _compile(child, spec, (), tasks, stack, programs)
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
                helper_guards.add(obligations[-1])
            return lower(spec, actual, trail | {target})

        if program is not None:
            return program.evaluate(
                args, call, obligations=obligations, expansions=expansions
            )
        return _lower(
            target, args, call, obligations, expansions, predicate, programs=programs
        )

    assumptions = []
    guard = getattr(fn, "__axiom_requires__", None)
    if guard is not None:
        assumptions.append(lower(guard, values, set(), predicate=True))
        if obligations:
            raise ValueError("preconditions must be total")
    # Recheck a selected graph against the captured implementation, under
    # the same guard. Both sides must discharge their own partial operations.
    reference = (
        lower(ref, values, set())
        if original is None
        else lower(fn, values, set(), allow_impl=True, program=original)
    )
    actual = lower(fn, values, set(), allow_impl=True)
    goals = _equal(reference, actual)
    kinds = dict.fromkeys(goals, "equivalence")
    post = getattr(fn, "__axiom_ensures__", None) if original is None else None
    if post is not None:
        extra = len(_program(post)[0]) - len(values) - 1
        if extra < 0:
            raise ValueError("postcondition needs inputs and result")
        arbitrary = [f"x{i}" for i in range(len(names), len(names) + extra)]
        names.extend(arbitrary)
        goals.append(
            lower(post, [*values, reference, *arbitrary], set(), predicate=True)
        )
        kinds[goals[-1]] = "postcondition"
    for obligation in obligations:
        kinds[obligation] = (
            "precondition" if obligation in helper_guards else "definedness"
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
        kinds,
        (
            (original if original is not None else programs[ref, False]).expression,
            programs[fn, False].expression,
        ),
        (programs[guard, True].expression,) if guard is not None else (),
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


def verify_equivalence(fn, inputs, ref, cache=None, *, forall=()):
    if not getattr(ref, "__axiom_spec__", False):
        raise TypeError("against must reference an @ax.spec function")
    if any(isinstance(x, Expr) for x in inputs):
        from .operator_source import compile_operators

        try:
            c = compile_operators(fn, ref, inputs, forall)
            source = c.lean()
        except (ValueError, TypeError, OSError, SyntaxError) as e:
            return Report("UNSUPPORTED", "", str(e))
        if cache is not None and source in cache:
            return describe(c, replace(cache[source], reused=True))
        proof = run_lean(source, "program")
        if cache is not None and proof.status == "PROVED":
            cache[source] = proof
        return describe(c, proof)
    if forall:
        raise TypeError("explicit competitors require operator inputs")
    tasks = {}
    try:
        _compile(fn, ref, inputs, tasks, set())
    except (ValueError, TypeError, OSError, SyntaxError, OverflowError) as e:
        return Report("UNSUPPORTED", "", str(e))
    return check_tasks(fn, tasks, cache)


def _describe(task, proof, cache):
    items = []
    for goal in task.goals:
        status = proof.status
        if status != "PROVED" and len(task.goals) > 1:
            status = _check(replace(task, goals=[goal]), cache).status
        kind = task.kinds[goal]
        items.append(
            Obligation(
                kind,
                goal,
                tuple(task.assumptions),
                status,
                task.expressions if kind == "equivalence" else (),
                task.facts,
            )
        )
    return replace(proof, obligations=tuple(items))


def check_tasks(fn, tasks, cache=None):
    proofs = {}
    cache = {} if cache is None else cache
    for component, task in tasks.items():
        failed = next((c for c in task.children if proofs[c].status != "PROVED"), None)
        if failed is not None:
            proof = Report(
                "UNKNOWN",
                "",
                f"Unproved dependency {failed.__name__}: {proofs[failed].status}",
                obligations=tuple(
                    Obligation("dependency", child.__name__, (), proofs[child].status)
                    for child in task.children
                    if proofs[child].status != "PROVED"
                ),
            )
        else:
            proof = _describe(task, _check(task, cache), cache)
        proofs[component] = replace(
            proof,
            dependencies=tuple((c.__name__, proofs[c].status) for c in task.children),
            steps=tuple(proofs[c] for c in task.children),
        )
    return proofs[fn]
