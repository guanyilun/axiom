namespace AxiomFn

/-- The Euclidean hypotenuse `Real.sqrt (x * x + y * y)`, total. -/
noncomputable def hypot (x y : ℝ) : ℝ :=
  Real.sqrt (x * x + y * y)

theorem hypot_mul_self (x y : ℝ) : hypot x y * hypot x y = x * x + y * y := by
  unfold hypot
  exact Real.mul_self_sqrt (add_nonneg (mul_self_nonneg x) (mul_self_nonneg y))

theorem hypot_comm (x y : ℝ) : hypot x y = hypot y x := by
  unfold hypot
  rw [add_comm (x * x) (y * y)]

theorem hypot_zero (x : ℝ) : hypot x 0 = |x| := by
  unfold hypot
  rw [zero_mul, add_zero, Real.sqrt_mul_self_eq_abs]

end AxiomFn
