namespace AxiomFn

/-- SciPy's entr, -x log x; Lean's Real.log 0 = 0 gives entr 0 = 0. -/
noncomputable def entr (x : ℝ) : ℝ :=
  -x * Real.log x

theorem entr_zero : entr 0 = 0 := by
  unfold entr; simp

end AxiomFn
