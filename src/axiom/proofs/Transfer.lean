theorem transfer {X Y : Type} (D G : X → Prop) (f g : X → Y) (P : X → Y → Prop)
    (covers : ∀ x, D x → G x)
    (refines : ∀ x, G x → f x = g x)
    (property : ∀ x, D x → P x (g x)) :
    ∀ x, D x → P x (f x) := by
  intro x hx
  rw [refines x (covers x hx)]
  exact property x hx
