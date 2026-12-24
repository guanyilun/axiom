"""Total correctness for two closed real programs under one input guard."""

from dataclasses import replace

from .. import ops
from ..helpers import helper
from ..hints import NO_HINTS
from ..lean import Report, run_lean
from ..program import Program
from . import loops
from .calls import assemble
from .lean import binders, domain_tactic, with_function_imports
from .rewrites import assumptions, certificate


def _standalone(step):
    # A rewrite can preserve a partial domain. An implementation must also
    # be defined throughout the guard, even when both bodies are identical.
    params, args = binders(step.source.inputs)
    source = certificate(step)
    domain = f" | {domain_tactic(ops.lemmas_for(source), source)}"
    return with_function_imports(
        source
        + f"""
theorem programCorrect {params} (hg : G0.result{args}) :
    P0.defined{args} ∧ P1.defined{args} ∧ P0.result{args} = P1.result{args} := by
  have same := preserved{args} hg
  have hd : P0.defined{args} := by
    unfold G0.result at hg
    unfold P0.defined
    first | trivial | (simp_all <;> grind){domain} | grind
  exact ⟨hd, same.1.mp hd, same.2 hd⟩
#print axioms programCorrect
"""
    )


def _statement(implementation, reference, guard, hints):
    step = helper(implementation, against=reference, requires=guard).contract
    if hints and not loops.found(implementation.body):
        raise TypeError("the implementation has no loop for this hint")

    def standalone(part):
        if any(loops.found(p.body) for p in (part.source, part.target)):
            return loops.certificate(part, hints if part is step else NO_HINTS)
        return _standalone(part)

    source, dependencies = assemble(step, standalone)
    return step, standalone, source, dependencies


def claim_source(implementation: Program, reference, guard, hints=NO_HINTS) -> str:
    """The Lean file that ``verify_program`` checks."""
    return _statement(implementation, reference, guard, hints)[2]


def verify_program(
    implementation: Program,
    reference,
    guard,
    cache=None,
    artifact_dir=None,
    hints=NO_HINTS,
) -> Report:
    """Hints are for the loops of the implementation. Lean proves them, so they
    add no assumption."""
    step, standalone, source, dependencies = _statement(
        implementation, reference, guard, hints
    )
    key = ("programCorrect", source)
    if cache is not None and key in cache:
        return replace(cache[key], reused=True)
    if dependencies and artifact_dir is not None:
        from .artifacts import check_with_artifacts

        proof = check_with_artifacts(
            step, dependencies, standalone, source, artifact_dir
        )
    else:
        proof = run_lean(source, "programCorrect")
    if dependencies:
        # A failed caller need not imply a failed helper. Recheck only
        # dependencies for which we have no independent evidence.
        checked = {item.helper for item in proof.artifacts}
        statuses = []
        for dep, name in dependencies.items():
            status = "PROVED" if name in checked else proof.status
            if status != "PROVED":
                child, _ = assemble(dep, standalone)
                prior = (
                    cache.get(("programCorrect", child)) if cache is not None else None
                )
                status = (prior or run_lean(child, "programCorrect")).status
            statuses.append((name, status))
        proof = replace(
            proof,
            composition_checked=proof.status == "PROVED",
            dependencies=tuple(statuses),
        )
    proof = replace(
        proof,
        scope="program_correctness",
        assumptions=assumptions(step),
        dependency_guards=tuple(
            (name, assumptions(dep)) for dep, name in dependencies.items()
        ),
    )
    if cache is not None and proof.status == "PROVED":
        cache[key] = proof
    return proof
