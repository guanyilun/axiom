"""Compare every layer with NumPy on random programs and exact inputs.

NumPy runs the source itself, so a mistake in reading, stating or compiling a
program shows up as a different value. Each layer is also broken on purpose, and
these tests must notice.
"""

import ast
import operator
import os
import re
import unittest
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import axiom as ax
from axiom import numerical
from axiom.backends import exact, jax_program, lean
from axiom.backends.exact import DomainError, evaluate
from axiom.core import REAL, Vector, obligations
from axiom.equivalence import _compile
from axiom.frontends import python, tracing
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.lean import run_lean

from .claims import load, signature
from .random_programs import INPUTS, Undefined, points, programs, run

UNDEFINED = "undefined"
HEADER = f"def f({', '.join(v.name for v in INPUTS)}):\n"
HAS_NUMPY = find_spec("numpy") is not None
HAS_JAX = HAS_NUMPY and find_spec("jax") is not None


def expected(source, point):
    """The value by NumPy, and whether rounding could change a decision."""
    try:
        return run(source, point)
    except Undefined:
        return UNDEFINED, False


def read(source, frontend, name="random"):
    """The program, or None if the frontend refuses it."""
    try:
        return frontend(load(name, source)["f"], INPUTS)
    except (TypeError, ValueError):
        return None


def defined(program, values):
    """Whether the conditions that Lean must prove hold."""
    try:
        return all(evaluate(c, values) for c in obligations(program.body))
    except DomainError:
        return False


def exact_mismatches(seed, count):
    """Programs whose exact value or domain differs from NumPy's."""
    found, checked = [], Counter()
    for source in programs(seed, count):
        for frontend in (capture, from_source):
            program = read(source, frontend)
            if program is None:
                checked["refused"] += 1
                continue
            checked["read"] += 1
            for point in points(source):
                want, _ = expected(source, point)
                values = dict(zip(INPUTS, point, strict=True))
                try:
                    got = evaluate(program.body, values)
                except DomainError:
                    got = UNDEFINED
                checked["undefined"] += want == UNDEFINED
                if got != want or defined(program, values) != (want != UNDEFINED):
                    found.append((frontend.__name__, source, point, want, got))
    return found, checked


def arrays(point):
    """The point as float64 inputs of a kernel."""
    import numpy as np

    n, m = len(point[0]), len(point[2])
    shapes = {REAL: ()}
    for value, var in zip(point, INPUTS, strict=True):
        shape = shapes.get(var.sort)
        if shape is None:
            shape = (len(value),) if isinstance(var.sort, Vector) else (m, n)
        yield np.array(value, dtype=float).reshape(shape)


def kernel_mismatches(seed, count):
    """Programs whose compiled kernels differ from the exact value."""
    import numpy as np

    def agrees(got, want):
        got, want = np.asarray(got), np.array(want, dtype=float)
        return got.shape == want.shape and np.allclose(got, want, 1e-9, 1e-9)

    found, checked = [], Counter()
    for source in programs(seed, count):
        body = source.removeprefix(HEADER)
        text = (
            f"@ax.spec\ndef reference({signature(INPUTS, True)}):\n{body}\n"
            f"@ax.implements(reference)\n{source}"
        )
        try:
            kernel = ax.jit(load("random", text)["f"])
        except (TypeError, ValueError):
            checked["refused"] += 1
            continue
        for point in points(source, 3):
            want, fragile = expected(source, point)
            if fragile:
                checked["fragile"] += 1
                continue
            checked["compared"] += 1
            args = tuple(arrays(point))
            valid, value = kernel.checked(*args)
            good = bool(valid) == (want != UNDEFINED)
            if good and valid:
                good = agrees(value, want) and agrees(kernel(*args), want)
            if not good:
                found.append((source, point, want, bool(valid), value))
    return found, checked


# What Lean needs to compute with short arrays.
RULES = ", ".join(
    [
        "Fin.sum_univ_succ, Fin.prod_univ_succ, Fin.forall_fin_succ",
        "Fin.exists_fin_succ, Finset.card_filter",
        *(
            f"AxiomEval.{m}_{k}"
            for m in ("max", "min", "sum_upto", "prod_upto")
            for k in ("one", "two", "three")
        ),
        "AxiomLoop.run_zero",
        "AxiomEval.run_one, AxiomEval.run_two, AxiomEval.run_three",
        "AxiomLoop.get, AxiomIndex.put",
        "AxiomMatrix.mulVec, AxiomMatrix.mul, AxiomMatrix.T",
    ]
)


def number(value):
    return f"({value.numerator} / {value.denominator} : ℝ)"


def lean_vector(values):
    return f"(![{', '.join(map(number, values))}] : Fin {len(values)} → ℝ)"


def lean_arguments(point):
    """The sizes and inputs, in the order of the generated definitions."""
    x, y, u, rows, c, d = point
    matrix = ", ".join(map(lean_vector, rows))
    matrix = f"(![{matrix}] : Fin {len(rows)} → Fin {len(x)} → ℝ)"
    vectors = map(lean_vector, (x, y, u))
    sizes = str(len(x)), str(len(u))
    return " ".join((*sizes, *vectors, matrix, number(c), number(d)))


class Facts:
    """Lean definitions with claims about their values, checked in one file."""

    def __init__(self):
        self.parts, self.about = [], {}

    def claim(self, text, about, *unfold):
        name = f"fact{len(self.about)}"
        self.about[name] = about
        proof = f"by norm_num [{', '.join(unfold)}, {RULES}]"
        self.parts.append(f"theorem {name} : {text} := {proof}\n")

    def value(self, function, args, want, about):
        """Claim the value of a function with these arguments, by entry."""
        entries = enumerate(want) if isinstance(want, tuple) else [(None, want)]
        for i, value in entries:
            at = "" if i is None else f" ⟨{i}, by norm_num⟩"
            self.claim(f"{function} {args}{at} = {number(value)}", about, function)

    def check(self):
        """The claims Lean refutes, those it cannot decide, and their number."""
        rules = Path(__file__).with_name("evaluation.lean").read_text()
        source = lean.with_function_imports(
            lean.imports_for(INPUTS)
            + "set_option linter.all false\nset_option maxRecDepth 4000\n"
            + rules
            + "".join(self.parts)
            + "theorem finished : True := trivial\n#print axioms finished\n"
        )
        report = run_lean(source, "finished")
        lines = source.splitlines()
        refuted, undecided = [], []
        # An error starts with its position, and the goals that remain follow.
        for error in re.split(
            r"^(?=\S+\.lean:\d+:)", report.diagnostics, flags=re.MULTILINE
        ):
            where = re.match(r"\S+\.lean:(\d+):\d+: error", error)
            if where is None:
                continue
            name = re.match(r"theorem (fact\d+) ", lines[int(where[1]) - 1])
            if name is None:
                raise AssertionError(f"generated Lean is not accepted: {error}")
            found = refuted if "⊢ False" in error else undecided
            found.append((self.about[name[1]], error))
        return refuted, undecided, len(self.about)


def lean_mismatches(seed, count, alter=lambda text: text):
    """Compare the definitions made for programs with their exact values."""
    facts = Facts()
    for k, source in enumerate(programs(seed, count)):
        program = read(source, capture)
        if program is None:
            continue
        text = alter(lean.definitions(program.body, program.inputs))
        facts.parts.append(f"namespace P{k}\n{text}end P{k}\n")
        for point in points(source, 3):
            want, _ = expected(source, point)
            args, about = lean_arguments(point), (source, point, want)
            holds = "¬ " if want == UNDEFINED else ""
            facts.claim(f"{holds}P{k}.defined {args}", about, f"P{k}.defined")
            if want != UNDEFINED:
                facts.value(f"P{k}.result", args, want, about)
    return facts.check()


def decorated_mismatches(seed, count):
    """The same for the claims made from decorated functions of one size."""
    facts, used = Facts(), [v for v in INPUTS if v.name not in "uA"]
    header = f"def f({', '.join(v.name for v in used)}):\n"
    for source in programs(seed, count):
        body = source.removeprefix(HEADER)
        if re.search(r"\b[uA]\b", body):
            continue
        text = (
            f"@ax.spec\ndef reference({signature(used, True)}):\n{body}\n"
            f"@ax.implements(reference)\n{header}{body}"
        )
        function, tasks = load("random", text)["f"], {}
        try:
            _compile(function, function.__axiom_impl__, (), tasks, set())
        except (TypeError, ValueError):
            continue
        task, k = tasks[function], len(facts.parts)
        kinds = {kind: [] for kind in ("definedness", "equivalence")}
        for goal in task.goals:
            kinds[task.kinds[goal]].append(goal)
        # Both sides are the same program, so the claim reads "a = a".
        (goal,) = kinds["equivalence"]
        each = "∀ i : Fin n, "
        index = " (i : Fin n)" if goal.startswith(each) else ""
        goal = goal.removeprefix(each)
        value = goal[: (len(goal) - 3) // 2]
        assert goal == f"{value} = {value}"
        names = " ".join(task.vectors), " ".join(set(task.names) - {*task.vectors})
        for name, sort, term in (
            ("defined", " : Prop", " ∧ ".join(kinds["definedness"]) or "True"),
            ("result", f"{index} : ℝ", value),
        ):
            facts.parts.append(
                f"noncomputable def {name}{k} (n : ℕ) ({names[0]} : Fin n → ℝ) "
                f"({names[1]} : ℝ){sort} := {term}\n"
            )
        for point in points(source, 3):
            want, _ = expected(source, point)
            about = (source, point, want)
            x, y, _, _, c, d = point
            given = dict(zip(task.names, (x, y, c, d), strict=True))
            args = " ".join(
                f"({name} := {lean_vector(v) if type(v) is tuple else number(v)})"
                for name, v in given.items()
            )
            args = f"(n := {len(x)}) {args}"
            holds = "¬ " if want == UNDEFINED else ""
            facts.claim(f"{holds}defined{k} {args}", about, f"defined{k}")
            if want != UNDEFINED:
                facts.value(f"result{k}", args, want, about)
    return facts.check()


def lowering(change):
    """Lower correctly, then change every instruction, inside blocks too."""
    original = numerical.lower

    def instruction(step):
        def inside(value):
            if isinstance(value, numerical.Block):
                return replace(value, instructions=block(value.instructions))
            return tuple(map(inside, value)) if type(value) is tuple else value

        return change(replace(step, literal=inside(step.literal)))

    def block(steps):
        return tuple(map(instruction, steps))

    def broken(*args, **kwargs):
        plan = original(*args, **kwargs)
        return replace(plan, instructions=block(plan.instructions))

    return patch.object(numerical, "lower", broken)


def change(op, **new):
    """Change the fields of one kind of instruction."""

    def apply(step):
        if step.op != op:
            return step
        return replace(step, **{k: f(getattr(step, k)) for k, f in new.items()})

    return lowering(apply)


# Mistakes in the exact meaning or in reading source, by name.
BROKEN_EXACT = {
    "< read as <=": lambda: patch.dict(python._CMP, {ast.Lt: "le"}),
    "- read as +": lambda: patch.dict(python._ARITH, {ast.Sub: "add"}),
    "1 - x traced as x - 1": lambda: patch.object(
        tracing._Proxy, "__rsub__", lambda a, b: a._binary("sub", b)
    ),
    "<= computed as <": lambda: patch.dict(exact._BINARY, {"le": operator.lt}),
}
# Mistakes in compiling.
BROKEN_KERNELS = {
    "< compiled as <=": lambda: patch.dict(
        jax_program._OPERATORS, {"each_lt": operator.le, "lt": operator.le}
    ),
    "operands of - swapped": lambda: change("sub", args=lambda a: a[::-1]),
    "square dropped": lambda: change("pow", literal=lambda k: 1),
    "other axis": lambda: change(
        "reduce", literal=lambda r: (r[0], r[1] and 1 - r[1], r[2])
    ),
    "running sum reduced": lambda: change(
        "reduce", literal=lambda r: ("prod" if r[0] == "sum" else r[0], *r[1:])
    ),
    "index shifted": lambda: change("get", literal=lambda k: k - 1),
    "branches swapped": lambda: change("cond", literal=lambda b: b[::-1]),
    "constant changed": lambda: change("literal", literal=lambda v: v or 1.0),
}
# Mistakes in stating a program in Lean, as changes of the text.
BROKEN_STATEMENTS = {
    "< stated as ≤": (r" < ", " ≤ "),
    "- stated as +": (r" - ", " + "),
    "max stated as min": (r"AxiomReduce\.max", "AxiomReduce.min"),
    "running sum too short": (r"Finset\.Iic", "Finset.Iio"),
    "condition dropped": (r"≠ \(0 : ℝ\)", "= (0 : ℝ) ∨ True"),
}


@unittest.skipUnless(HAS_NUMPY, "requires NumPy")
class Exact(unittest.TestCase):
    def test_frontends_and_exact_values(self):
        found, checked = exact_mismatches("exact", 800)
        self.assertEqual(found, [])
        # The test means little if it compares little.
        self.assertGreater(checked["read"], 1500)
        self.assertGreater(checked["undefined"], 300)

    def test_cases_found_by_random_programs(self):
        empty = ((), (), (), (), Fraction(1), Fraction(1))
        # No rows remain, but the largest entry of each is still undefined.
        program = read(HEADER + "    return anp.max(A, axis=1)\n", capture)
        with self.assertRaises(DomainError):
            evaluate(program.body, dict(zip(INPUTS, empty, strict=True)))
        # A branch that is not chosen adds no condition, even one without a value.
        text = (
            "    return lax.cond(c > d, lambda: anp.max(x.at[1].set(c)), lambda: d)\n"
        )
        program = read(HEADER + text, capture)
        values = dict(zip(INPUTS, empty, strict=True))
        self.assertEqual(evaluate(program.body, values), 1)
        self.assertTrue(defined(program, values))

    def test_a_program_is_reproducible(self):
        few, many = programs("same", 3), programs("same", 5)
        self.assertEqual(list(few), list(many)[:3])

    def test_mistakes_are_found(self):
        for name, broken in BROKEN_EXACT.items():
            with self.subTest(name), broken():
                # Other programs: reading the same source twice reads it once.
                self.assertTrue(exact_mismatches(name, 200)[0])


@unittest.skipUnless(HAS_JAX, "requires JAX")
class Kernels(unittest.TestCase):
    def setUp(self):
        import jax

        self.enterContext(jax.enable_x64(True))

    def test_kernels(self):
        for part in range(2):
            with self.subTest(part):
                found, checked = kernel_mismatches(f"kernel-{part}", 40)
                self.assertEqual(found, [])
                self.assertGreater(checked["compared"], 80)


class _BrokenKernels:
    """Checks of some mistakes, in groups that can run at the same time."""

    part: int

    def setUp(self):
        import jax

        self.enterContext(jax.enable_x64(True))

    def test_mistakes_are_found(self):
        for name, broken in list(BROKEN_KERNELS.items())[self.part :: 3]:
            with self.subTest(name), broken():
                # Stop at the first group of programs that shows the mistake.
                groups = (kernel_mismatches(f"broken-{k}", 5)[0] for k in range(30))
                self.assertTrue(any(groups))


@unittest.skipUnless(HAS_JAX, "requires JAX")
class BrokenKernels0(_BrokenKernels, unittest.TestCase):
    part = 0


@unittest.skipUnless(HAS_JAX, "requires JAX")
class BrokenKernels1(_BrokenKernels, unittest.TestCase):
    part = 1


@unittest.skipUnless(HAS_JAX, "requires JAX")
class BrokenKernels2(_BrokenKernels, unittest.TestCase):
    part = 2


@unittest.skipUnless(HAS_NUMPY and os.getenv("AXIOM_LEAN"), "requires Lean")
class Statements(unittest.TestCase):
    def test_lean_computes_the_same_values(self):
        refuted, undecided, facts = lean_mismatches("lean", 60)
        self.assertEqual(refuted, [])
        self.assertGreater(facts, 300)
        self.assertLess(len(undecided), facts / 50, undecided[:3])

    def test_lean_computes_the_same_values_for_decorated_functions(self):
        refuted, undecided, facts = decorated_mismatches("decorated", 800)
        self.assertEqual(refuted, [])
        self.assertGreater(facts, 200)
        self.assertLess(len(undecided), facts / 50, undecided[:3])

    def test_mistakes_are_found(self):
        for name, (old, new) in BROKEN_STATEMENTS.items():
            with self.subTest(name):

                def alter(text, old=old, new=new):
                    return re.sub(old, new, text)

                groups = (lean_mismatches(f"{k}", 40, alter)[0] for k in range(5))
                self.assertTrue(any(groups))


if __name__ == "__main__":
    unittest.main()
