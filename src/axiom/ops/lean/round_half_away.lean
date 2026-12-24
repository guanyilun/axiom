namespace AxiomFn

noncomputable def roundHalfAway (x : ℝ) : ℝ :=
  if x < 0 then -((Int.floor (-x + 1 / 2) : ℤ) : ℝ)
  else ((Int.floor (x + 1 / 2) : ℤ) : ℝ)

theorem roundHalfAway_nonnegative (x : ℝ) (h : 0 ≤ x) :
    roundHalfAway x = ((Int.floor (x + 1 / 2) : ℤ) : ℝ) := by
  unfold roundHalfAway
  have hn : ¬ x < 0 := by linarith
  simp [hn]

theorem roundHalfAway_neg (x : ℝ) : roundHalfAway (-x) = -roundHalfAway x := by
  unfold roundHalfAway
  rcases lt_trichotomy x 0 with h | h | h
  · have hn : ¬ -x < 0 := by linarith
    simp [hn, h]
  · subst x
    norm_num [roundHalfAway]
  · have hn : -x < 0 := by linarith
    simp [hn, not_lt.mpr h.le]

end AxiomFn
