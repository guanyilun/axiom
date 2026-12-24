namespace AxiomFn

noncomputable def fmod (x y : ℝ) : ℝ :=
  x - (if 0 ≤ x / y then (⌊x / y⌋ : ℝ) else (⌈x / y⌉ : ℝ)) * y

end AxiomFn
