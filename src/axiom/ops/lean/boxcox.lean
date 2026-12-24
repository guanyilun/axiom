namespace AxiomFn

/-- The Box-Cox transform: log x at lambda = 0, (x ^ lambda - 1) / lambda otherwise. -/
noncomputable def boxcox (x l : ℝ) : ℝ :=
  if l = 0 then Real.log x else (x ^ l - 1) / l

theorem boxcox_zero (x : ℝ) : boxcox x 0 = Real.log x := by
  simp [boxcox]

theorem boxcox_one (x : ℝ) : boxcox x 1 = x - 1 := by
  simp [boxcox]

end AxiomFn
