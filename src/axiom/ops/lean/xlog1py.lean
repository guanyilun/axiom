namespace AxiomFn

/-- x log(1 + y), zero when x is zero (Real.log is total). -/
noncomputable def xlog1py (x y : ℝ) : ℝ :=
  x * Real.log (1 + y)

theorem xlog1py_zero (y : ℝ) : xlog1py 0 y = 0 := by
  unfold xlog1py; simp

end AxiomFn
