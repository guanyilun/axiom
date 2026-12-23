namespace AxiomFn

/-- logaddexp: the log of a sum of exponentials, log (exp x + exp y), total. -/
noncomputable def logaddexp (x y : ℝ) : ℝ :=
  Real.log (Real.exp x + Real.exp y)

theorem logaddexp_comm (x y : ℝ) : logaddexp x y = logaddexp y x := by
  unfold logaddexp
  rw [add_comm (Real.exp x) (Real.exp y)]

theorem exp_logaddexp (x y : ℝ) : Real.exp (logaddexp x y) = Real.exp x + Real.exp y := by
  unfold logaddexp
  rw [Real.exp_log (by linarith [Real.exp_pos x, Real.exp_pos y])]

theorem logaddexp_self (x : ℝ) : logaddexp x x = x + Real.log 2 := by
  unfold logaddexp
  have hsum : Real.exp x + Real.exp x = Real.exp x * 2 := by ring
  rw [hsum, Real.log_mul (Real.exp_ne_zero x) (show (2 : ℝ) ≠ 0 from by norm_num),
    Real.log_exp]

end AxiomFn
