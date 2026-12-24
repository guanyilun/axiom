namespace AxiomFn

/-- 2 ^ x for real x, as exp (x log 2). -/
noncomputable def exp2 (x : ℝ) : ℝ :=
  Real.exp (x * Real.log 2)

theorem exp2_add (x y : ℝ) : exp2 (x + y) = exp2 x * exp2 y := by
  unfold exp2; rw [add_mul, Real.exp_add]

theorem exp2_two_mul (x : ℝ) : exp2 (2 * x) = exp2 x * exp2 x := by
  rw [two_mul, exp2_add]

theorem log_exp2 (x : ℝ) : Real.log (exp2 x) = x * Real.log 2 := by
  unfold exp2; rw [Real.log_exp]

theorem exp2_pos (x : ℝ) : 0 < exp2 x := by
  unfold exp2; exact Real.exp_pos _

end AxiomFn
