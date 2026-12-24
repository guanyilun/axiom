"""Proof search for the real arithmetic fragment. Lean checks each candidate."""

from . import ops
from .backends.lean import with_function_imports
from .lean import run_lean

IMPORTS = """import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
"""


def _tactic(goal, assumptions, candidates, competitor, statement=""):
    # A common certificate of a minimum is a positive multiple of a square.
    # Try each positive coefficient supplied by the contract. No inference
    # depends on the heuristic succeeding without Lean checking the identity.
    if " ≤ " in goal and candidates:
        lhs, rhs = goal.split(" ≤ ")
        for i, premise in enumerate(assumptions):
            if premise.startswith("(0 : ℝ) < "):
                coefficient = premise.split(" < ")[1]
                square = f"({competitor} - {candidates[0]}) ^ 2"
                return f"""first
      | apply sub_nonneg.mp
        have identity : {rhs} - {lhs} = {coefficient} * {square} := by
          generalize {coefficient} = curvature at h{i} ⊢
          have nz := ne_of_gt h{i}
          field_simp [nz]
          ring
        rw [identity]
        exact mul_nonneg (le_of_lt h{i}) (sq_nonneg _)
      | first | assumption | positivity | linarith | nlinarith | grind"""
    if goal.startswith("∀ i : Fin n, "):
        return "intro i; first | rfl | ring1 | (field_simp <;> ring1)"
    if " = " in goal:
        tactic = "first | assumption | rfl | ring1 | (field_simp <;> ring1) | linarith"
        if assumptions:
            # Nonlinear polynomial identities that need the hypotheses, e.g.
            # tracelessness.  Try only after the cheap linear tactics fail.
            hypotheses = ", ".join(f"h{i}" for i in range(len(assumptions)))
            tactic += f" | (field_simp <;> nlinarith [{hypotheses}])"
        # Identities of registered functions, e.g. exp (a + b) = exp a * exp b:
        # rewrite with the facts each function supplies, then normalize. A
        # strict hypothesis 0 < t also supplies t ≠ 0, which log_mul needs.
        lemmas = ops.lemmas_for(goal)
        expansions = ops.expansions_for(goal)
        hypotheses = tuple(f"h{i}.ne'" for i, a in enumerate(assumptions) if " < " in a)
        # The functions' identities first; then also their definitional
        # expansions, which would hide those identities if tried at once.
        stages = [lemmas] + ([(*lemmas, *expansions)] if expansions else [])
        for stage in stages if lemmas or expansions else ():
            facts = ", ".join(("zero_sub", *stage, *hypotheses))
            # Each alternative must close the goal (`done`): one that only makes
            # progress would end `first` before the later ones are tried.
            tactic += (
                f" | ((simp only [{facts}] <;> ring_nf) <;> done)"
                f" | ((ring_nf <;> simp [{facts}] <;> ring_nf) <;> done)"
                f" | ((simp [{facts}] <;> ring_nf) <;> done)"
            )
        # Functions such as max and where bring a case split.
        tactic += "".join(f" | (({t}) <;> done)" for t in ops.tactics_for(goal))
        # `grind` handles nonlinear polynomial identities that need a
        # hypothesis (e.g. trace = 0) and rational coefficients.
        return tactic + " | grind"
    # Definedness, e.g. cos (0 - x) ≠ 0 from cos x ≠ 0: rewrite with the facts
    # of the functions involved, then close from the hypotheses. The facts come
    # from the whole statement: the domain of logit (sigmoid x) mentions only
    # sigmoid's terms, but logit supplies the fact that sigmoid x < 1.
    lemmas = ", ".join(("zero_sub", *ops.lemmas_for(statement or goal)))
    return (
        "first | assumption | positivity | linarith | nlinarith"
        # A quotient or product of factors the hypotheses make positive, such
        # as 0 < (1 + x) / (1 - x) from -1 < x < 1.
        " | (apply div_pos <;> linarith) | (apply mul_pos <;> linarith)"
        f" | (simp only [{lemmas}] at * <;> first | assumption | positivity | linarith)"
        " | grind"
    )


def prove(names, assumptions, goals, *, candidates=(), vectors=(), expansions=()):
    binders = " ".join(f"(h{i} : {p})" for i, p in enumerate(assumptions))
    statement = " ∧\n    ".join(f"({g})" for g in goals)
    params = "(n : ℕ) (" + " ".join(vectors) + " : Fin n → ℝ)" if vectors else ""
    scalars = [x for x in names if x not in vectors]
    if scalars:
        params += f" ({' '.join(scalars)} : ℝ)"
    rewrites = ""
    guard_rewrite = "  try rewrite [expansion] at h0" if assumptions else ""
    # Rewrite outer sums first, before simplifying any nested scalar sums.
    for old, new in sorted(expansions, key=lambda e: -len(e[0])):
        rewrites += f"""  have expansion : {old} = {new} := by
    try simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    all_goals
      apply Finset.sum_congr rfl
      intro i _
      ring
{guard_rewrite}
  try rewrite [expansion]
  clear expansion
"""
        assumptions, goals, candidates = (
            [v.replace(old, new) for v in seq]
            for seq in (assumptions, goals, candidates)
        )
    # Split exactly the listed goals, one bullet each; a goal that is itself a
    # conjunction (a two-sided domain such as -1 ≤ x ∧ x ≤ 1) splits inside
    # its bullet, so bullets and goals always line up.
    split = (
        "  refine ⟨" + ", ".join("?_" for _ in goals) + "⟩\n" if len(goals) > 1 else ""
    )
    steps = "\n".join(
        "  · (repeat' apply And.intro) <;> ("
        + _tactic(g, assumptions, candidates, names[-1], statement)
        + ")"
        for g in goals
    )
    source = (
        IMPORTS
        + f"""
set_option maxHeartbeats 2000000 in
theorem realProof {params} {binders} :
    {statement} := by
{rewrites}{split}{steps}
#print axioms realProof
"""
    )
    # Functions such as Real.sqrt bring their own modules (and definitions).
    return run_lean(with_function_imports(source), "realProof")
