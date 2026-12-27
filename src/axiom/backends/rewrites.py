"""Replay a chain of exact rewrites in one Lean unit."""

from dataclasses import replace

from .. import ops
from ..core import mappable
from ..lean import Report, run_lean
from ..transforms.exact import UNRESTRICTED, ExactStep
from .lean import (
    SUM_ALGEBRA,
    _term,
    binders,
    branch_proofs,
    complex_proofs,
    definitions,
    domain_tactic,
    entrywise_proofs,
    function_proofs,
    given_equations,
    imports_for,
    index_proofs,
    matrix_proofs,
    reduction_proofs,
    row_proofs,
    row_sum_proofs,
    shared,
    with_function_imports,
)


def assumptions(step):
    if step.guard == UNRESTRICTED:
        return ()
    env = {v: f"x{i}" for i, v in enumerate(step.source.inputs)}
    return (_term(step.guard, env),)


def _claim(i, j, args):
    a, b = f"P{i}", f"P{j}"
    return (
        f"({a}.defined{args} ↔ {b}.defined{args}) ∧\n"
        f"    ({a}.defined{args} → {a}.result{args} = {b}.result{args})"
    )


def value_proofs(text: str, inputs, name: str) -> tuple[str, str]:
    """Alternatives after "first | rfl" that prove equal results, and definitions
    that they use, whose names start with this one. The text is that of the programs
    over these inputs."""
    # First, since on these goals the others take long to fail.
    proofs = row_sum_proofs(text)
    if any(mappable(x.sort) for x in inputs):
        proofs += (
            """
    | (funext i; ring1)
    | (apply Finset.sum_congr rfl; intro i _; ring1)
    | ring1
    | """
            + SUM_ALGEBRA
            # Equal arguments of the same function, such as sqrt of two
            # forms of one variance.
            + "\n    | ((try simp only [Pi.pow_apply] at *) <;> congr 1 <;> "
            + SUM_ALGEBRA
            + ")"
        )
    proofs += (
        function_proofs(text)
        + branch_proofs(text)
        + entrywise_proofs(text)
        + matrix_proofs(text)
        + reduction_proofs(text)
        + index_proofs(text)
    )
    steps, defined = shared(f"{name}_steps", proofs)
    parts, more = shared(f"{name}_parts", complex_proofs(text, steps))
    proofs = steps + parts
    return proofs + row_proofs(text, proofs), defined + more


def certificate(first: ExactStep, *rest: ExactStep) -> str:
    """Use the first guard as the chain's domain. Check all later guards."""
    steps = (first, *rest)
    inputs = first.source.inputs
    params, args = binders(inputs)
    parts = [imports_for(inputs)]
    if any(mappable(x.sort) for x in inputs):
        parts.append("import Mathlib.Tactic.Ring\n")

    def define(name, expr):
        parts.append(f"namespace {name}\n{definitions(expr, inputs)}end {name}\n")

    define("P0", first.source.body)
    before = parts[-1]
    for i, step in enumerate(steps):
        if i and steps[i - 1].target != step.source:
            raise ValueError(f"disconnected rewrite at step {i}")
        j = i + 1
        define(f"P{j}", step.target.body)
        define(f"G{i}", step.guard)
        # Facts of the functions in this step's programs, for its domain and value.
        text = "".join((before, *parts[-2:]))
        before = parts[-2]
        given = given_equations(parts[-1], text)
        text += given
        lemmas = ops.lemmas_for(text)
        domain_proof = (
            f" | (constructor <;> intro hdom <;> {domain_tactic(lemmas, text)})"
        )
        value_proof, defined = value_proofs(text, inputs, f"edge{i}")
        parts.append(f"""
{defined}theorem edge{i} {params} (hg : G{i}.result{args}) :
    {_claim(i, j, args)} := by
  unfold G{i}.result at hg
{given}  unfold P{i}.defined P{j}.defined P{i}.result P{j}.result
  constructor
  · first | rfl | (simp_all <;> grind){domain_proof} | grind
  · intro hd
    first
    | rfl{value_proof}
    | (simp_all <;> grind) | grind
""")
    parts.append(f"""
theorem preserved {params} (hg : G0.result{args}) :
    {_claim(0, len(steps), args)} := by
  have e0 := edge0{args} hg
""")
    for i in range(1, len(steps)):
        parts.append(f"""  have cover{i} : G{i}.result{args} := by
    unfold G0.result at hg
    unfold G{i}.result
    first | exact hg | (simp_all <;> grind) | grind
  have e{i} := edge{i}{args} cover{i}
""")
    parts.append(
        "  refine ⟨?_, ?_⟩\n  · exact "
        + " |>.trans ".join(f"e{i}.1" for i in range(len(steps)))
        + "\n  · intro h0\n"
    )
    for i in range(len(rest)):
        parts.append(f"    have h{i + 1} := e{i}.1.mp h{i}\n")
    parts.append(
        "    exact "
        + " |>.trans ".join(f"(e{i}.2 h{i})" for i in range(len(steps)))
        + "\n#print axioms preserved\n"
    )
    return with_function_imports("".join(parts))


def check(first: ExactStep, *rest: ExactStep) -> Report:
    """Rebuild every child statement from its program before checking."""
    proof = run_lean(certificate(first, *rest), "preserved")
    return replace(proof, scope="rewrite_preservation", assumptions=assumptions(first))
