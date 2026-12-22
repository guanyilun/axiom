"""Transport an integrable first moment using a pointwise program theorem."""

from dataclasses import replace

from .array_ops import comparison_text as _comparison
from .backends.calls import split_imports
from .backends.programs import verify_program
from .core import REAL, Vector
from .frontends.python import from_source
from .lean import Report
from .probability import _binders, _check
from .series import Series


def _actuals(ctx, inputs):
    args = []
    for value, var in zip(ctx.arguments, inputs, strict=True):
        if isinstance(value, Series) and var.sort == Vector("n"):
            args.append(f"(fun i : Fin n => {value.expression})")
        elif isinstance(value, str) and var.sort is REAL:
            args.append(f"({value})")
        else:
            raise TypeError("estimator argument sort mismatch")
    if any(isinstance(v.sort, Vector) for v in inputs):
        args.insert(0, "n")
    return " ".join(args)


def _certificate(ctx, obligations, moment, program, actual):
    moment_imports, proof = split_imports(moment)
    impl_imports, estimator = split_imports(program)
    imports = "\n".join(dict.fromkeys(moment_imports + impl_imports))
    params = (["n"] if ctx.vector else []) + [f"x{i}" for i in range(len(ctx.params))]
    params += [f"h{i}" for i in range(len(ctx.premises))]
    reference, op, target = ctx.conclusion
    computed = f"Estimator.P0.result {actual}"
    guard = f"Estimator.G0.result {actual}"
    defined = f"Estimator.P0.defined {actual}"
    goals = [
        f"∀ ω : Ω, {guard} ∧ {defined}",
        *obligations,
        f"Integrable (fun ω : Ω => {computed}) μ",
        _comparison(f"(∫ ω, {computed} ∂μ)", op, target),
    ]
    statement = " ∧\n    ".join(f"({g})" for g in goals)
    return f"""{imports}
namespace Estimator
{estimator}
end Estimator
{proof}
set_option maxHeartbeats 1000000 in
theorem implementedMoment {_binders(ctx)} :
    {statement} := by
  have hg : ∀ ω : Ω, {guard} := by
    intro ω
    simp only [Estimator.G0.result, pow_two] at * <;> first | assumption | trivial | linarith | grind
  have pointwise := fun ω : Ω => Estimator.programCorrect {actual} (hg ω)
  have same : (fun ω : Ω => {computed}) = (fun ω : Ω => {reference}) := by
    funext ω
    refine (pointwise ω).2.2.trans ?_
    first | rfl | simp only [Estimator.P1.result, pow_two]
  refine ⟨fun ω => ⟨hg ω, (pointwise ω).1⟩, ?_⟩
  rw [same]
  exact momentProof μ {" ".join(params)}
#print axioms implementedMoment
"""


def transfer(claim, ctx, obligations, source, premises, cache, artifact_dir):
    program = claim.implementation
    actual = _actuals(ctx, program.inputs)
    reference = from_source(claim.reference, program.inputs)
    if reference.body.sort is not REAL:
        raise TypeError("expected a real estimator")
    estimator = verify_program(program, reference, claim.guard, cache, artifact_dir)
    moment = _check(source, "momentProof", "first_moment", premises, cache)
    steps = (moment, estimator)
    deps = (("momentProof", moment.status), ("programCorrect", estimator.status))
    scope = "implementation_moment"
    if any(child.status != "PROVED" for child in steps):
        result = Report(
            "UNKNOWN",
            "",
            "Unproved first moment or program dependency",
            scope=scope,
            assumptions=premises,
        )
    else:
        combined = _certificate(ctx, obligations, source, estimator.source, actual)
        result = _check(combined, "implementedMoment", scope, premises, cache)
    return replace(
        result,
        dependencies=deps,
        steps=steps,
        composition_checked=result.status == "PROVED",
        dependency_guards=(
            ("momentProof", premises),
            ("programCorrect", estimator.assumptions),
        ),
    )
