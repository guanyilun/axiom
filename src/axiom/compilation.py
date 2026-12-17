"""Build a JAX function and optional Lean check from the same captured program."""

from dataclasses import dataclass
from functools import partial
from types import MappingProxyType

from .equivalence import _compile, _shapes, check_tasks
from .ir import Expr
from .lean import Report, run_lean
from .modular import Session, _calls
from .operator_calls import trace_graph
from .operator_source import compile_operators


@dataclass(frozen=True)
class ArrayProgram:
    root: object
    reference: object
    guard: object
    shapes: tuple
    programs: object


@dataclass(frozen=True)
class OperatorProgram:
    inputs: tuple
    contract: object
    reference: object


@dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class Kernel:
    """Transformable JIT function. The proof applies only to the captured math."""

    ir: ArrayProgram | OperatorProgram
    proof: Report
    dtype: object
    _compiled: object
    _verify: object

    def __call__(self, *args):
        return self._compiled(*args)

    def lower(self, *args):
        return self._compiled.lower(*args)

    def audit(self, cases, **kwargs):
        from .numerics import audit

        return audit(self, cases, **kwargs)


def _operators(fn, inputs, forall):
    if not all(isinstance(x, Expr) for x in (*inputs, *forall)):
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
        prove = partial(run_lean, contract.lean(), "program")
    else:
        raise TypeError("expected an @ax.verified or @ax.implements operator")
    return OperatorProgram(inputs, contract, reference), prove


def jit(fn=None, *inputs, verify=False, dtype=None, forall=()):
    """JIT an implementation. Supply symbolic arguments for operator contracts."""
    if fn is None:
        return partial(jit, verify=verify, dtype=dtype, forall=forall)
    try:
        import jax

        from .backends import jax as backend
    except ModuleNotFoundError as exc:
        if exc.name not in ("jax", "jaxlib"):
            raise
        raise ImportError("ax.jit requires the optional 'jax' extra") from exc

    dtype = backend.precision(dtype)
    if any(isinstance(x, Expr) for x in inputs):
        ir, prove = _operators(fn, inputs, tuple(forall))
        execute = backend.operator_kernel(inputs, ir.contract.output, dtype)
    else:
        if forall or not hasattr(fn, "__axiom_impl__"):
            raise TypeError(
                "expected an @ax.implements function or explicit symbolic operators"
            )
        ref = fn.__axiom_impl__
        tasks, programs = {}, {}
        _compile(fn, ref, inputs, tasks, set(), programs)
        _, shapes = _shapes(ref, inputs)
        ir = ArrayProgram(
            fn, ref, fn.__axiom_requires__, shapes, MappingProxyType(programs)
        )
        prove = partial(check_tasks, fn, tasks)
        execute = backend.array_kernel(fn, ir.programs, shapes, dtype)
    report = prove() if verify else Report("NOT_CHECKED", "", "")
    if verify and report.status != "PROVED":
        raise ValueError(
            f"verification required before JIT: {report.status}\n{report.diagnostics}"
        )
    return Kernel(ir, report, dtype, jax.jit(execute), prove)
