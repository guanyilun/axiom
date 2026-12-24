"""State in Lean that a kernel, read back as a program, equals the reference.

One file holds the proof of the claim, the proof that the kernel's program
equals the implementation at the traced sizes, and the theorem that joins them,
so Lean checks that all three are about the same inputs and guard.
"""

from .. import ops
from ..hints import NO_HINTS
from ..program import Program
from .lean import (
    binders,
    definitions,
    domain_tactic,
    size_text,
    with_function_imports,
)
from .programs import claim_source
from .rewrites import value_proofs

THEOREM = "kernelCorrect"
# The part about the kernel alone.
STEP = "kernelStep"


def kernel_source(
    implementation: Program,
    reference: Program,
    guard: Program | None,
    kernel: Program,
    sizes: dict[str, int],
    hints=NO_HINTS,
) -> str:
    """The Lean file whose last theorem says that under the guard, at these
    sizes, every operation of the kernel is defined and it equals the reference."""
    if kernel.inputs != implementation.inputs:
        raise ValueError("the kernel must take the implementation's ordered inputs")
    claim = claim_source(implementation, reference, guard, hints)
    params, args = binders(kernel.inputs)
    read = definitions(kernel.body, kernel.inputs)
    text = definitions(implementation.body, kernel.inputs) + read
    named = [(f"s{k}", size_text(d), n) for k, (d, n) in enumerate(sizes.items())]
    given = " ".join(f"({s} : {d} = {n})" for s, d, n in named)
    names = " ".join(s for s, _, _ in named)
    # The kernel contains the sizes as real numbers. The equations of natural
    # numbers must go: with them a tactic could write out all the entries.
    casts = "".join(
        f"  have c{s} : ({d} : ℝ) = {n} := by rw [{s}]; norm_num\n" for s, d, n in named
    )
    if named:
        facts = ", ".join(f"c{s}" for s, _, _ in named)
        casts += f"  clear {names}\n  try simp only [{facts}] at hg\n"
        casts += f"  try simp only [{facts}] at hd\n  try simp only [{facts}]\n"
    domain = domain_tactic(ops.lemmas_for(text), text)
    return with_function_imports(
        claim
        + f"""
namespace Kernel
{read}end Kernel

theorem {STEP} {params} (hg : G0.result{args}) {given}
    (hd : P0.defined{args}) :
    Kernel.defined{args} ∧ P0.result{args} = Kernel.result{args} := by
  unfold G0.result at hg
  unfold P0.defined at hd
  unfold P0.result Kernel.defined Kernel.result
{casts}  constructor
  · first | trivial | exact hd | {domain} | (simp_all <;> grind)
  · first
    | with_reducible rfl
    | (dsimp only <;> with_reducible rfl)
    | rfl{value_proofs(text, kernel.inputs)}
    | (simp_all <;> grind) | grind

theorem {THEOREM} {params} (hg : G0.result{args}) {given} :
    Kernel.defined{args} ∧ Kernel.result{args} = P1.result{args} := by
  have claim := programCorrect{args} hg
  have step := {STEP}{args} hg {names} claim.1
  exact ⟨step.1, step.2.symm.trans claim.2.2⟩
#print axioms {THEOREM}
"""
    )
