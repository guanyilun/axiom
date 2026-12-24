"""Select among proved rewrites using exact audits and synchronized JAX calls."""

from dataclasses import dataclass, replace
from statistics import median
from time import perf_counter_ns

from ..lean import Report
from .array_rewrites import array_paths, array_plan
from .compilation import ArrayProgram, Kernel, jit
from .numerics import Audit
from .transformations import operator_paths, operator_plan


@dataclass(frozen=True)
class Trial:
    rules: tuple[str, ...]
    proof: Report
    audit: Audit | None
    samples_ns: tuple[int, ...] = ()

    @property
    def median_ns(self):
        return median(self.samples_ns) if self.samples_ns else None


@dataclass(frozen=True)
class Optimization:
    kernel: Kernel | None
    trials: tuple[Trial, ...]
    selected: int | None


def _plans(ir, inputs, rules, limit):
    if isinstance(ir, ArrayProgram):
        paths = array_paths(ir.root, rules, ir.programs, limit)
        for result, steps in paths.items():
            if steps:
                yield array_plan(ir.root, inputs, ir.programs, result, steps)
        return

    output = ir.expression
    facts, paths = operator_paths(output, rules, ir.contract.requires, limit)
    seen = {output}
    for result, steps in paths.items():
        for lower in (False, True):
            if len(seen) == limit:
                return
            plan = operator_plan(inputs, output, result, facts, steps, lower)
            if plan.output not in seen:
                seen.add(plan.output)
                yield plan


def _compile_candidate(base, plan, proof):
    import jax

    from ..backends import jax_program as backend

    ir = base.ir
    if isinstance(ir, ArrayProgram):
        programs = {**ir.programs, (ir.root, False): plan.program}
        run, checked = (
            backend.array_executor(ir.root, programs, ir.shapes, base.dtype, check=c)
            for c in (False, True)
        )
    else:
        run, checked = (
            backend.operator_executor(ir.inputs, plan.output, base.dtype, check=c)
            for c in (False, True)
        )
    return replace(
        base,
        plan=plan,
        rewrite_proof=proof,
        _compiled=jax.jit(run),
        _checked=jax.jit(checked),
    )


def _measure(kernel, cases, repeats):
    def run():
        for args in cases:
            kernel(*args).block_until_ready()

    run()
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        run()
        samples.append(perf_counter_ns() - start)
    return tuple(samples)


def optimize(
    fn,
    *inputs,
    cases,
    rules=(),
    dtype=None,
    forall=(),
    max_candidates=8,
    repeats=7,
    rtol=1e-6,
    atol=0,
):
    """Benchmark the baseline and bounded alternatives on one supplied workload."""
    cases = tuple(tuple(case) for case in cases)
    if not cases:
        raise ValueError("expected at least one numerical case")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    base = jit(fn, *inputs, verify=True, dtype=dtype, forall=forall)
    trials = []
    selected = winner = None

    def consider(kernel, names, proof):
        nonlocal selected, winner
        audit = kernel.audit(cases, rtol=rtol, atol=atol)
        samples = ()
        if audit.numerical.status == "PASSED":
            samples = _measure(kernel, cases, repeats)
        trial = Trial(names, proof, audit, samples)
        if samples and (
            selected is None or trial.median_ns < trials[selected].median_ns
        ):
            selected, winner = len(trials), kernel
        trials.append(trial)

    consider(base, (), base.proof)
    for plan in _plans(base.ir, inputs, tuple(rules), max_candidates):
        proof = plan.verify()
        if proof.status != "PROVED":
            trials.append(Trial(plan.rules, proof, None))
            continue
        consider(_compile_candidate(base, plan, proof), plan.rules, proof)
    return Optimization(winner, tuple(trials), selected)
