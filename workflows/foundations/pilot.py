"""Check the proposed transfer contract with a fixed statement and negative controls."""

from axiom.lean import run_lean

HEADER = """set_option autoImplicit false
theorem transfer {X Y : Type} (D G : X → Prop) (f g : X → Y) (P : X → Y → Prop)
    (covers : ∀ x, D x → G x)
    (refines : ∀ x, G x → f x = g x)
    (property : ∀ x, D x → P x (g x)) :
    ∀ x, D x → P x (f x) := by
"""
BODY = """  intro x hx
  rw [refines x (covers x hx)]
  exact property x hx
"""
FOOTER = "#print axioms transfer\n"


def main():
    cases = {
        "valid": HEADER + BODY,
        "missing guard implication": HEADER.replace(
            "    (covers : ∀ x, D x → G x)\n", ""
        )
        + BODY,
        "wrong implementation": HEADER.replace("f g :", "f g other :").replace(
            "P x (f x)", "P x (other x)"
        )
        + BODY,
        "partial": HEADER + "  intro x hx\n",
        "empty": "",
        "admitted": HEADER + "  sorry\n",
    }
    for name, source in cases.items():
        proof = run_lean(source + FOOTER, "transfer")
        print(name, proof.status)
        if (proof.status == "PROVED") != (name == "valid"):
            raise SystemExit(proof.diagnostics or "unexpected verdict")


if __name__ == "__main__":
    main()
