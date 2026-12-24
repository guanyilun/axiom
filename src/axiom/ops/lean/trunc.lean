namespace AxiomFn

noncomputable def trunc (x : ℝ) : ℝ := if 0 ≤ x then (⌊x⌋ : ℝ) else (⌈x⌉ : ℝ)

theorem trunc_of_nonneg (x : ℝ) (h : 0 ≤ x) : trunc x = (⌊x⌋ : ℝ) := by
  simp [trunc, h]

theorem trunc_of_neg (x : ℝ) (h : x < 0) : trunc x = (⌈x⌉ : ℝ) := by
  have hn : ¬ 0 ≤ x := by linarith
  simp [trunc, hn]

end AxiomFn
