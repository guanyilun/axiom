namespace AxiomFn

/-- Base-2 log-add-exp, written using the natural exponential. -/
noncomputable def logaddexp2 (x y : ℝ) : ℝ :=
  Real.log (Real.exp (x * Real.log 2) + Real.exp (y * Real.log 2)) / Real.log 2

theorem logaddexp2_symm (x y : ℝ) : logaddexp2 x y = logaddexp2 y x := by
  unfold logaddexp2
  rw [add_comm]

theorem logaddexp2_self (x : ℝ) : logaddexp2 x x = x + 1 := by
  unfold logaddexp2
  let b := Real.log 2
  have hb : b ≠ 0 := by
    dsimp [b]
    exact ne_of_gt (Real.log_pos (by norm_num))
  have he : Real.exp (x * b) ≠ 0 := ne_of_gt (Real.exp_pos _)
  have hsum : Real.exp (x * b) + Real.exp (x * b) = Real.exp (x * b) * 2 := by ring
  rw [hsum, Real.log_mul he (by norm_num : (2 : ℝ) ≠ 0), Real.log_exp]
  dsimp [b]
  field_simp
  <;> ring

theorem exp_logaddexp2 (x y : ℝ) :
    Real.exp (logaddexp2 x y * Real.log 2) =
      Real.exp (x * Real.log 2) + Real.exp (y * Real.log 2) := by
  unfold logaddexp2
  let b := Real.log 2
  have hb : b ≠ 0 := by
    dsimp [b]
    exact ne_of_gt (Real.log_pos (by norm_num))
  have hs : 0 < Real.exp (x * b) + Real.exp (y * b) := add_pos (Real.exp_pos _) (Real.exp_pos _)
  rw [div_mul_cancel₀ _ hb, Real.exp_log hs]

end AxiomFn
