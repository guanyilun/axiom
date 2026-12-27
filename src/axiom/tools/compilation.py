"""Build a JAX function and optional Lean check from the same captured program."""

from dataclasses import dataclass
from functools import partial
from types import MappingProxyType

from ..backends.jax_program import passed
from ..core import Operator
from ..equivalence import (
    _compile,
    _shapes,
    check_tasks,
    source_claim,
)
from ..frontends.loops import loop_hints
from ..lean import Report, check_contract
from ..modular import Session
from ..operator_calls import trace_graph
from ..operator_source import compile_operators
from ..recording import component_calls as _calls
from ..source_contracts import is_source_contract, source_contract
from .array_rewrites import ArrayPlan, plan_array
from .transformations import Plan, plan


@dataclass(frozen=True)
class ArrayProgram:
    root: object
    reference: object
    guard: object
    shapes: tuple
    programs: object

    @property
    def expression(self):
        return self.programs[self.root, False].expression


@dataclass(frozen=True)
class OperatorProgram:
    inputs: tuple
    contract: object
    reference: object

    @property
    def expression(self):
        return self.contract.output


@dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class Kernel:
    """Transformable JIT function. The proof applies only to the captured math.

    A function that JAX can trace can replace a matrix, if the program uses the
    matrix only in products. The proof then assumes that the function is linear.
    """

    ir: ArrayProgram | OperatorProgram
    proof: Report
    dtype: object
    plan: Plan | ArrayPlan | None
    rewrite_proof: Report | None
    _compiled: object
    _verify: object
    _checked: object

    def __call__(self, *args):
        return self._compiled(*passed(args))

    def checked(self, *args):
        """Return ``(valid, value)``. ``valid`` is false if a represented value was
        non-finite or subnormal, a divisor was zero, a requirement failed, or a
        result was flushed to zero when its operands rule out an exact zero."""
        return self._checked(*passed(args))

    def lower(self, *args):
        return self._compiled.lower(*passed(args))

    def audit(self, cases, **kwargs):
        from .numerics import audit

        return audit(self, cases, **kwargs)


def _operators(fn, inputs, forall):
    if not all(isinstance(x, Operator) for x in (*inputs, *forall)):
        raise TypeError("expected symbolic operator inputs")
    if hasattr(fn, "__axiom__"):
        graph = trace_graph(fn, inputs, None, None, forall, _calls)
        contract = graph[-1].target

        def prove():
            with Session() as session:
                return session._verify_operators(graph)

        reference = contract.output
    elif hasattr(fn, "__axiom_impl__"):
        contract, reference = compile_operators(
            fn, fn.__axiom_impl__, inputs, forall, with_reference=True
        )
        prove = partial(check_contract, contract)
    else:
        raise TypeError("expected an @ax.verified or @ax.implements operator")
    return OperatorProgram(inputs, contract, reference), prove


def _same(report, cache=None):
    return report


def jit(
    fn=None,
    *inputs,
    verify=False,
    dtype=None,
    forall=(),
    optimize=False,
    rules=(),
    max_candidates=32,
    cost=None,
    invariant=None,
    decreases=None,
):
    """JIT an implementation. Supply symbolic arguments for operator contracts.

    ``invariant`` and ``decreases`` help ``verify`` prove loops, as in ``ax.verify``.
    """
    rules = tuple(rules)
    hints = loop_hints(invariant, decreases)
    if fn is None:
        return partial(
            jit,
            verify=verify,
            dtype=dtype,
            forall=forall,
            optimize=optimize,
            rules=rules,
            max_candidates=max_candidates,
            cost=cost,
            invariant=invariant,
            decreases=decreases,
        )
    try:
        import jax

        from ..backends import jax_program as backend
    except ModuleNotFoundError as exc:
        if exc.name not in ("jax", "jaxlib"):
            raise
        raise ImportError("ax.jit requires the optional 'jax' extra") from exc

    dtype = backend.precision(dtype)
    optimization = None
    if any(isinstance(x, Operator) for x in inputs):
        ir, prove = _operators(fn, inputs, tuple(forall))
        output = ir.contract.output
        if optimize or rules:
            optimization = plan(
                inputs,
                output,
                rules=rules,
                requires=ir.contract.requires,
                optimize=optimize,
                cost=cost,
                max_candidates=max_candidates,
            )
            output = optimization.output
        execute, checked = (
            backend.operator_executor(inputs, output, dtype, check=check)
            for check in (False, True)
        )
    elif is_source_contract(fn):
        if inputs or forall or optimize or rules:
            raise TypeError("a function on annotated arrays takes no such options")
        contract = source_contract(fn.__axiom__)
        prove = partial(contract.verify, hints=hints)
        ir = ArrayProgram(
            fn,
            None,
            contract.guard,
            contract.shapes,
            MappingProxyType({(fn, False): contract.implementation}),
        )
        execute, checked = (
            backend.array_executor(fn, ir.programs, ir.shapes, dtype, check=check)
            for check in (False, True)
        )
    else:
        if optimize and not rules:
            raise TypeError("array optimization requires registered array rules")
        if forall or not hasattr(fn, "__axiom_impl__"):
            raise TypeError(
                "expected an @ax.implements function or explicit symbolic operators"
            )
        ref = fn.__axiom_impl__
        tasks, programs = {}, {}
        prove = partial(check_tasks, fn, tasks)
        if hints:
            # Read the source now, so a later proof is about the compiled program.
            try:
                prove = partial(source_claim(fn, ref, inputs).verify, hints=hints)
            except (ValueError, TypeError) as error:
                report = Report(
                    "UNSUPPORTED", "", str(error), scope="source_equivalence"
                )
                prove = partial(_same, report)
        try:
            _compile(fn, ref, inputs, tasks, set(), programs)
        except (ValueError, TypeError) as error:
            if rules:
                raise
            try:
                claim = source_claim(fn, ref, inputs)
            except (ValueError, TypeError) as other:
                error.add_note(f"As a captured program: {other}")
                raise error from other
            programs = {(fn, False): claim.implementation}
            prove = partial(claim.verify, hints=hints)
        _, shapes = _shapes(ref, inputs)
        ir = ArrayProgram(
            fn, ref, fn.__axiom_requires__, shapes, MappingProxyType(programs)
        )
        execution = ir.programs
        if rules:
            optimization = plan_array(
                fn,
                inputs,
                rules,
                programs=programs,
                cost=cost,
                max_candidates=max_candidates,
            )
            execution = MappingProxyType(
                {**programs, (fn, False): optimization.program}
            )
        execute, checked = (
            backend.array_executor(fn, execution, shapes, dtype, check=check)
            for check in (False, True)
        )
    report = prove() if verify else Report("NOT_CHECKED", "", "")
    if verify and report.status != "PROVED":
        raise ValueError(
            f"verification required before JIT: {report.status}\n{report.diagnostics}"
        )
    rewrite = None
    if optimization is not None:
        rewrite = optimization.verify() if verify else Report("NOT_CHECKED", "", "")
        if verify and rewrite.status != "PROVED":
            raise ValueError(
                f"rewrite verification failed: {rewrite.status}\n{rewrite.diagnostics}"
            )
    return Kernel(
        ir,
        report,
        dtype,
        optimization,
        rewrite,
        jax.jit(execute),
        prove,
        jax.jit(checked),
    )
