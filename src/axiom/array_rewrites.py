"""Local array identities and independent certification of selected graphs."""

from dataclasses import dataclass, replace
from types import MappingProxyType

from .array_ir import ArrayTerm, Program
from .equivalence import _compile, _shapes, check_tasks
from .lean import Report
from .rewrites import alternatives, orientations
from .terms import Sort, fold, walk
from .transformations import search


@dataclass(frozen=True)
class ArrayRule:
    name: str
    directions: tuple
    proof: Report
    guard: ArrayTerm | None


@dataclass(frozen=True)
class ArrayApplication:
    name: str
    path: tuple
    result: ArrayTerm
    premises: tuple


@dataclass(frozen=True)
class ArrayPlan:
    program: Program
    applications: tuple[ArrayApplication, ...]
    _root: object
    _tasks: object

    @property
    def output(self):
        return self.program.expression

    @property
    def rules(self):
        return tuple(step.name for step in self.applications)

    def verify(self):
        return check_tasks(self._root, self._tasks)


def register_array(fn, inputs, direction):
    ref = fn.__axiom_impl__
    _, shapes = _shapes(ref, inputs)
    if any(s.symmetric for s in shapes):
        raise TypeError("array rules do not support symmetry assumptions")
    programs, tasks = {}, {}
    _compile(fn, ref, inputs, tasks, set(), programs)
    pair = tuple(programs[f, False].expression for f in (ref, fn))
    directions = orientations(pair, direction)
    guard = fn.__axiom_requires__
    premise = programs[guard, True].expression if guard is not None else None
    for expr in (*pair, premise) if premise is not None else pair:
        if any(node.op == "call" for node in walk(expr)):
            raise TypeError("array rule expressions must be free of helper calls")
    for pattern, _ in directions:
        if {node.value for node in walk(pattern) if node.op == "input"} != set(
            range(len(shapes))
        ):
            raise ValueError("every input must occur in the matching pattern")
    proof = check_tasks(fn, tasks)
    if proof.status != "PROVED":
        raise ValueError(f"unproved rewrite\n{proof.diagnostics}")
    return ArrayRule(fn.__name__, directions, proof, premise)


def _instantiate(rule, pattern, target, node, facts):
    bindings = {}
    length = None

    def match(p, x):
        nonlocal length
        if p.sort == Sort("array", ("n",)):
            if x.sort.kind != "array" or len(x.sort.shape) != 1:
                return False
            if length is None:
                length = x.sort.shape[0]
            if length != x.sort.shape[0]:
                return False
        elif p.sort != x.sort:
            return False
        if p.op == "input":
            return bindings.setdefault(p.value, x) == x
        return (
            p.op == x.op
            and p.value == x.value
            and len(p.args) == len(x.args)
            and all(match(a, b) for a, b in zip(p.args, x.args))
        )

    def build(t, args):
        if t.op == "input":
            return bindings[t.value]
        sort = Sort("array", (length,)) if t.sort.shape == ("n",) else t.sort
        return replace(t, args=args, sort=sort)

    if match(pattern, node):
        premises = ()
        if rule.guard is not None:
            guard = fold(rule.guard, build)
            if guard not in facts:
                return None
            premises = (guard,)
        result = fold(target, build)
        if result != node:
            return ArrayApplication(rule.name, (), result, premises)
    return None


def _operations(root):
    count = 0

    def visit(node, args):
        nonlocal count
        if node.op not in ("literal", "input"):
            count += 1

    fold(root, visit)
    return count


def plan_array(fn, inputs, rules, *, programs=None, max_candidates=32, cost=None):
    if programs is None:
        programs = {}
        _compile(fn, fn.__axiom_impl__, inputs, {}, set(), programs)
    paths = array_paths(fn, rules, programs, max_candidates)
    result = min(paths, key=cost or _operations)
    return array_plan(fn, inputs, programs, result, paths[result])


def array_paths(fn, rules, programs, max_candidates):
    rules = tuple(rules)
    if any(not isinstance(r, ArrayRule) or r.proof.status != "PROVED" for r in rules):
        raise TypeError("expected registered array rewrites")
    original = programs[fn, False]
    guard = fn.__axiom_requires__
    facts = (programs[guard, True].expression,) if guard is not None else ()
    return search(
        original.expression,
        lambda node: (
            alternatives(node, rules, facts, instantiate=_instantiate) if rules else ()
        ),
        max_candidates,
    )


def array_plan(fn, inputs, programs, result, steps):
    original = programs[fn, False]
    ref = fn.__axiom_impl__
    # Preserve the assignment sequence, including discarded partial operations.
    selected = replace(original, expression=result)
    captured = {**programs, (fn, False): selected}
    tasks = {}
    _compile(fn, ref, inputs, tasks, set(), captured, original=original)
    return ArrayPlan(selected, steps, fn, MappingProxyType(tasks))
