"""Audit the actual JIT output against exact arithmetic on the supplied inputs."""

from dataclasses import replace

import jax
import numpy as np
import sympy as sp

from ..backends.jax_program import dimensions
from ..core import ONE
from ..exact import evaluate
from ..interpret import Context
from ..interpret import evaluate as evaluate_program
from .compilation import ArrayProgram
from .numerics import (
    Audit,
    Execution,
    NumericalReport,
    _arithmetic,
    _compare,
    _rational,
)


def _expected(ir, inputs):
    exact = []
    for value in inputs:
        if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
            raise ValueError("expected finite real inputs")
        exact.append(
            np.vectorize(_rational, otypes=[object])(value)
            if value.ndim
            else _rational(value.item())
        )
    if isinstance(ir, ArrayProgram):
        length = None
        for a, shape in zip(inputs, ir.shapes, strict=True):
            dims = shape.dims
            if dims == ("n",) and a.ndim == 1:
                length = len(a) if length is None else length
                dims = (length,)
            if a.shape != dims or (shape.symmetric and not np.array_equal(a, a.T)):
                raise ValueError("input violates shape or symmetry contract")

        def run(fn, args, predicate=False):
            ctx = Context(run, arithmetic=_arithmetic)
            return evaluate_program(ir.programs[fn, predicate], args, ctx)

        guard = ir.programs.get((ir.guard, True))
        if guard is not None and not run(ir.guard, exact[: len(guard.inputs)], True):
            raise ZeroDivisionError("Precondition is false")
        return run(ir.reference, exact)

    dims, _ = dimensions(ir.inputs, inputs)
    dims = {s.name: n for s, n in dims.items() if s != ONE}
    env = {v.name: sp.Matrix(a) for v, a in zip(ir.inputs, exact, strict=True)}
    # Competitors are proof binders, not arguments to the executable.
    from ..contracts import walk

    requirements = tuple(
        p
        for p in ir.contract.defined
        if all(getattr(t, "op", None) != "var" or t in ir.inputs for t in walk(p))
    )
    domain = replace(ir.contract, inputs=ir.inputs, defined=requirements, ensures=())
    if domain.check(env, dims) != "CHECKED":
        raise ZeroDivisionError("Precondition or definedness obligation is false")
    return evaluate(ir.reference, env, dims)


def compiled_audit(kernel, cases, rtol, atol):
    rel, absolute = map(_rational, (rtol, atol))
    if min(rel, absolute) < 0:
        raise ValueError("tolerances must be nonnegative")
    if isinstance(kernel.ir, ArrayProgram) and kernel.ir.reference is None:
        raise TypeError(
            "an audit compares with a reference, and this function has none. Use"
            " ax.check_against to compare it with other code"
        )
    if (
        isinstance(kernel.ir, ArrayProgram)
        and (kernel.ir.reference, False) not in kernel.ir.programs
    ):
        raise TypeError(
            "an audit does not support this program, such as one with a loop or with"
            " complex numbers. Use ax.check_against to compare it with other code"
        )
    formal = kernel.proof if kernel.proof.status == "PROVED" else kernel._verify()
    rewrite = kernel.rewrite_proof
    if kernel.plan is not None and rewrite.status != "PROVED":
        rewrite = kernel.plan.verify()
    executions = {}
    count = 0
    for count, case in enumerate(cases, 1):
        args = tuple(case)
        inputs = tuple(map(np.asarray, args))
        try:
            expected = np.asarray(_expected(kernel.ir, inputs), dtype=object)
        except ZeroDivisionError as exc:
            report = NumericalReport(
                "OUT_OF_DOMAIN", args, detail=str(exc) or "Reference divides by zero"
            )
            break
        result = kernel(*args)
        computed = np.asarray(result.block_until_ready())
        metadata = Execution(
            "jax",
            jax.__version__,
            tuple(sorted(str(d) for d in result.devices())),
            str(computed.dtype),
            tuple(x.shape for x in inputs),
            jax.config.x64_enabled,
        )
        executions[metadata] = None
        report = _compare(args, expected, computed, rel, absolute)
        if report.status != "PASSED":
            break
    if not count:
        raise ValueError("expected at least one numerical case")
    snapshot = tuple(
        x.copy() if isinstance(x, np.ndarray) else x for x in report.inputs
    )
    report = replace(report, inputs=snapshot, rtol=rel, atol=absolute)
    return Audit(formal, report, count, tuple(executions), rewrite)
