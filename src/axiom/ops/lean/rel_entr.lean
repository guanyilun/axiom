namespace AxiomFn

/-- SciPy's rel_entr, x log(x / y) on its domain, written x log x - x log y:
the same there, and 0 at x = 0 since Lean's Real.log 0 = 0. -/
noncomputable def rel_entr (x y : ℝ) : ℝ :=
  x * Real.log x - x * Real.log y

theorem rel_entr_self (x : ℝ) : rel_entr x x = 0 := by
  unfold rel_entr; ring

theorem rel_entr_zero_left (y : ℝ) : rel_entr 0 y = 0 := by
  unfold rel_entr; simp

end AxiomFn
