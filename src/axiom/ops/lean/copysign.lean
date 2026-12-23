namespace AxiomFn

noncomputable def copysign (x y : ℝ) : ℝ := if 0 ≤ y then abs x else -abs x

theorem copysign_nonneg (x y : ℝ) (hy : 0 ≤ y) : copysign x y = abs x := by
  simp [copysign, hy]

theorem copysign_neg (x y : ℝ) (hy : y < 0) : copysign x y = -abs x := by
  simp [copysign, not_le.mpr hy]

theorem abs_copysign (x y : ℝ) : abs (copysign x y) = abs x := by
  by_cases hy : 0 ≤ y <;> simp [copysign, hy]

theorem copysign_self (x : ℝ) : copysign x x = x := by
  by_cases hx : 0 ≤ x
  · simp [copysign, hx, abs_of_nonneg hx]
  · have hneg : x < 0 := lt_of_not_ge hx
    simp [copysign, hx, abs_of_neg hneg]

end AxiomFn
