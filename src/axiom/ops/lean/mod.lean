namespace AxiomFn

noncomputable def mod (x y : ℝ) : ℝ := x - (⌊x / y⌋ : ℝ) * y

theorem mod_periodic (x y : ℝ) (hy : y ≠ 0) : mod (x + y) y = mod x y := by
  unfold mod
  have hdiv : (x + y) / y = x / y + 1 := by
    rw [add_div, div_self hy, add_comm]
  rw [hdiv, Int.floor_add_one]
  push_cast
  ring

end AxiomFn
