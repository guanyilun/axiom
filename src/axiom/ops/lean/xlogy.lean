namespace AxiomFn

/-- x log y, zero when x is zero (Real.log is total, so no case split is needed). -/
noncomputable def xlogy (x y : ℝ) : ℝ :=
  x * Real.log y

theorem xlogy_zero_left (y : ℝ) : xlogy 0 y = 0 := by
  unfold xlogy; simp

end AxiomFn
