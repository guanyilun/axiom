"""Equivalence of independently written, real arithmetic array programs."""

import ast
import inspect
from dataclasses import dataclass, replace

from .backends.lean import with_function_imports
from .claims import Theorem
from .core import COMPLEX, REAL, Operator, Var, array_of, size_text
from .frontends.python import from_source, lower_program
from .frontends.python import program as _program
from .helpers import helper
from .hints import NO_HINTS
from .interpret import Context, conditions, evaluate
from .lean import Obligation, Report, describe, run_lean
from .libraries import environment
from .packages import prove
from .program import Program
from .series import Series


@dataclass(frozen=True)
class _Shape:
    dims: tuple[int | str, ...]
    symmetric: bool = False
    complex: bool = False

    @property
    def sort(self):
        return array_of(self.dims, COMPLEX if self.complex else REAL)

    def __post_init__(self):
        if self.complex and not all(isinstance(n, str) for n in self.dims):
            raise ValueError("complex arrays have named sizes")
        if self.dims and all(isinstance(n, str) for n in self.dims):
            if self.symmetric:
                raise ValueError("a symmetric matrix has a fixed size")
            object.__setattr__(self, "dims", tuple(map(size_text, self.dims)))
            return
        if any(type(n) is not int or n <= 0 for n in self.dims):
            raise ValueError("dimensions must be all positive integers or all names")


Real = _Shape(())
Complex = _Shape((), complex=True)


class Vector:
    def __class_getitem__(cls, n):
        return _Shape((n,))


def _matrix(dims, complex=False):
    """Two sizes, or three for a stack of matrices counted by the first."""
    if not isinstance(dims, tuple) or len(dims) not in (2, 3):
        raise ValueError("a matrix has two sizes, and a stack of matrices three")
    if len(dims) == 3 and not all(isinstance(n, str) for n in dims):
        raise ValueError("a stack of matrices has named sizes")
    return _Shape(dims, complex=complex)


class Matrix:
    def __class_getitem__(cls, dims):
        return _matrix(dims)


class SymmetricMatrix:
    def __class_getitem__(cls, n):
        return _Shape((n, n), True)


class ComplexVector:
    def __class_getitem__(cls, n):
        return _Shape((n,), complex=True)


class ComplexMatrix:
    def __class_getitem__(cls, dims):
        return _matrix(dims, complex=True)


_NUMBER = {"Real": Real, "Complex": Complex}
_ARRAY = {
    c.__name__: c
    for c in (Vector, Matrix, SymmetricMatrix, ComplexVector, ComplexMatrix)
}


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
        array = isinstance(node, ast.Subscript)
        name = ast.unparse(node.value if array else node)
        name = name.removeprefix("ax.").removeprefix("axiom.")
        if array and name in _ARRAY:
            return _ARRAY[name][ast.literal_eval(node.slice)]
        if not array and name in _NUMBER:
            return _NUMBER[name]
    raise TypeError(
        "annotate spec inputs with ax.Real, ax.Vector[n], ax.Matrix[m,n],"
        " ax.SymmetricMatrix[n], ax.Complex, ax.ComplexVector[n] or"
        " ax.ComplexMatrix[m,n]"
    )


def input_shapes(fn):
    """The names of a function's inputs and the shape annotating each, or None."""
    labels = tuple(inspect.signature(fn).parameters)
    found = []
    for label in labels:
        try:
            found.append(_annotation(fn.__annotations__.get(label)))
        except (TypeError, ValueError, SyntaxError):
            found.append(None)
    return labels, tuple(found)


def _guard_args(guard, values):
    arity = len(_program(guard)[0])
    if arity > len(values):
        raise ValueError("precondition takes more arguments than the implementation")
    return values[:arity]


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
    ctx = Context(
        call,
        arithmetic,
        obligations=obligations,
        expansions=expansions,
    )
    key = (fn, predicate)
    if key in programs:
        return evaluate(programs[key], values, ctx)
    result, programs[key] = lower_program(
        fn,
        *_program(fn),
        values,
        ctx,
        predicate,
        operators,
    )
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
        if shape.complex:
            raise ValueError("complex numbers are not supported here")
        if shape.dims == ("n",):
            return Series.variable(fresh())
        if not shape.dims:
            return fresh()
        if any(isinstance(d, str) for d in shape.dims):
            raise ValueError("matrices and several named sizes need a program")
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
    if shape.complex:
        raise ValueError("complex numbers are not supported here")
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
                        _guard_args(child.__axiom_requires__, actual),
                        trail | {target},
                        predicate=True,
                    )
                )
                helper_guards.add(obligations[-1])
            return lower(spec, actual, trail | {target})

        if program is not None:
            ctx = Context(call, obligations=obligations, expansions=expansions)
            return evaluate(program, args, ctx)
        return _lower(
            target, args, call, obligations, expansions, predicate, programs=programs
        )

    assumptions = []
    claim = isinstance(fn, Theorem)
    guard = fn.requires if claim else getattr(fn, "__axiom_requires__", None)
    if guard is not None:
        # Each part of a conjunction is its own hypothesis.
        assumptions.extend(
            conditions(lower(guard, _guard_args(guard, values), set(), predicate=True))
        )
        if obligations:
            raise ValueError("preconditions must be total")
    reference = (
        lower(ref, values, set())
        if original is None
        else lower(fn, values, set(), allow_impl=True, program=original)
    )
    if claim:
        goals = []
        post = fn.ensures
        impl = fn.implementation
        if impl is not None:
            if getattr(impl, "__axiom_impl__", None) is not ref:
                raise ValueError("implementation no longer uses this specification")
            _compile(impl, ref, inputs, tasks, stack, programs)
            children.append(impl)
            required = impl.__axiom_requires__
            if required is not None and required is not guard:
                obligations.append(
                    lower(
                        required, _guard_args(required, values), set(), predicate=True
                    )
                )
                helper_guards.add(obligations[-1])
    else:
        actual = lower(fn, values, set(), allow_impl=True)
        goals = _equal(reference, actual)
        post = getattr(fn, "__axiom_ensures__", None) if original is None else None
    kinds = dict.fromkeys(goals, "equivalence")
    if post is not None:
        extra = len(_program(post)[0]) - len(values) - 1
        if extra < 0:
            raise ValueError("postcondition needs inputs and result")
        arbitrary = [f"x{i}" for i in range(len(names), len(names) + extra)]
        names.extend(arbitrary)
        # Each part of a conjunction is its own goal.
        post_value = lower(
            post, [*values, reference, *arbitrary], set(), predicate=True
        )
        for part in conditions(post_value):
            goals.append(part)
            kinds[part] = "postcondition"
    for obligation in obligations:
        kinds[obligation] = (
            "precondition" if obligation in helper_guards else "definedness"
        )
    candidates = [reference] if isinstance(reference, str) and post is not None else []
    # Compare expressions of different programs over one set of inputs.
    shared = (original or programs.get((fn, False)) or programs[ref, False]).inputs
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
        ()
        if claim
        else (
            (
                original if original is not None else programs[ref, False]
            ).expression_over(shared),
            programs[fn, False].expression_over(shared),
        ),
        (programs[guard, True].expression_over(shared),) if guard is not None else (),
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
        with_function_imports(f"""import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.Ring
theorem witness : ¬ (∀ ({params} : ℝ), {goal}) := by
  intro h
  have bad := h {args}
  norm_num at bad
#print axioms witness
"""),
        "witness",
    )
    if negative.status == "PROVED":
        example = dict(
            zip(task.labels, (_replace(x, point) for x in task.values), strict=True)
        )
        return replace(negative, status="REFUTED", counterexample=example)
    return proof


@dataclass(frozen=True)
class SourceClaim:
    """An implementation, its reference and guard as programs over shared inputs."""

    implementation: Program
    reference: Program
    guard: Program | None

    def verify(self, cache=None, hints=NO_HINTS) -> Report:
        from .backends.programs import verify_program

        report = verify_program(
            self.implementation,
            self.reference,
            self.guard,
            cache,
            hints=hints,
        )
        return replace(report, scope="source_equivalence")


def source_claim(fn, ref, inputs=()) -> SourceClaim:
    """The claim of an implementation of reals and arrays with named sizes, as programs.

    Conditions per entry, such as the domain of log(x), and branches exist only
    in programs. Programs do not state claims about fixed sizes, postconditions
    or calls of other specifications and implementations; those raise.
    """
    if isinstance(fn, Theorem) or getattr(fn, "__axiom_ensures__", None) is not None:
        raise ValueError("programs have no postconditions")
    labels, shapes = _shapes(ref, inputs)
    if any(isinstance(d, int) for s in shapes for d in s.dims):
        raise ValueError("programs take numbers and arrays with named sizes")
    variables = tuple(Var(k, s.sort) for k, s in zip(labels, shapes, strict=True))
    guard = getattr(fn, "__axiom_requires__", None)
    if guard is not None:
        condition = from_source(guard, _guard_args(guard, variables))
        guard = Program(variables, condition.body)
    claim = SourceClaim(from_source(fn, variables), from_source(ref, variables), guard)
    helper(claim.implementation, against=claim.reference, requires=guard)
    return claim


def verify_equivalence(
    fn, inputs, ref, cache=None, *, forall=(), hints=NO_HINTS, lemmas=()
):
    if not getattr(ref, "__axiom_spec__", False):
        raise TypeError("against must reference an @ax.spec function")
    if hints:
        # A loop over n steps is a program. Loops of other claims are written out.
        try:
            return source_claim(fn, ref, inputs).verify(cache, hints)
        except (ValueError, TypeError, OSError, SyntaxError) as e:
            return Report("UNSUPPORTED", "", str(e), scope="source_equivalence")
    if any(isinstance(x, Operator) for x in inputs):
        from .operator_source import compile_operators

        try:
            c = compile_operators(fn, ref, inputs, forall)
            source = c.lean()
        except (ValueError, TypeError, OSError, SyntaxError) as e:
            return Report("UNSUPPORTED", "", str(e), scope="source_equivalence")
        if lemmas:
            env = environment([s.proof.library for s in lemmas if s.proof], ())
            return prove(c, lemmas, env)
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
        try:
            claim = source_claim(fn, ref, inputs)
        except (ValueError, TypeError, OSError, SyntaxError, OverflowError) as other:
            reason = f"{e}\nAs a captured program: {other}"
            return Report("UNSUPPORTED", "", reason, scope="source_equivalence")
        return claim.verify(cache)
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
            scope="specification_property"
            if isinstance(component, Theorem)
            else "source_equivalence",
            assumptions=tuple(task.assumptions),
            dependencies=tuple((c.__name__, proofs[c].status) for c in task.children),
            steps=tuple(proofs[c] for c in task.children),
        )
    proof = proofs[fn]
    if (
        isinstance(fn, Theorem)
        and fn.implementation is not None
        and proof.status == "PROVED"
        and len(tasks[fn].values) == 1
        and isinstance(tasks[fn].values[0], str)
        and not any(child.steps for child in proof.steps[0].steps)
    ):
        from .composition import compose_scalar

        return compose_scalar(fn, proof, cache, tasks[fn.implementation].children)
    return proof
