namespace AxiomFn

/-- The real cube root: odd, and the inverse of x ↦ x ^ 3 on all of ℝ. -/
noncomputable def cbrt (x : ℝ) : ℝ :=
  if x < 0 then -((-x) ^ ((1 : ℝ) / 3)) else x ^ ((1 : ℝ) / 3)

theorem cbrt_neg (x : ℝ) : cbrt (-x) = -cbrt x := by
  unfold cbrt
  rcases lt_trichotomy x 0 with h | h | h
  · have h' : ¬ (-x < 0) := by linarith
    simp [h, h']
  · subst h; simp
  · have h' : -x < 0 := by linarith
    simp [h', not_lt.mpr h.le]

private theorem rpow_third_cube {y : ℝ} (hy : 0 ≤ y) :
    y ^ ((1 : ℝ) / 3) * y ^ ((1 : ℝ) / 3) * y ^ ((1 : ℝ) / 3) = y := by
  rw [← Real.rpow_add' hy (by norm_num), ← Real.rpow_add' hy (by norm_num)]
  norm_num

theorem cbrt_cube (x : ℝ) : cbrt x * cbrt x * cbrt x = x := by
  unfold cbrt
  split_ifs with h
  · have := rpow_third_cube (y := -x) (by linarith)
    linarith [this, show -(-x) ^ ((1 : ℝ) / 3) * -(-x) ^ ((1 : ℝ) / 3) * -(-x) ^ ((1 : ℝ) / 3)
      = -((-x) ^ ((1 : ℝ) / 3) * (-x) ^ ((1 : ℝ) / 3) * (-x) ^ ((1 : ℝ) / 3)) by ring]
  · exact rpow_third_cube (not_lt.mp h)

theorem cbrt_zero : cbrt 0 = 0 := by simp [cbrt]

end AxiomFn
