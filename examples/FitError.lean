
-- a and b are the computed denominator and numerator, z is the returned estimate.
theorem fitError (m a b z ea eb ed : ℝ)
    (lower : m ≤ curvature x w) (margin : ea < m)
    (den : |a - curvature x w| ≤ ea)
    (num : |b - crossTerm x y w| ≤ eb)
    (division : |z - b / a| ≤ ed) :
    |z - result n x y w| ≤ ed + (eb + |result n x y w| * ea) / (m - ea) := by
  have pos : 0 < curvature x w := by linarith [abs_nonneg (a - curvature x w)]
  have safe : m - ea ≤ a := by linarith [(abs_le.mp den).1]
  have gap : 0 < m - ea := sub_pos.mpr margin
  have ha := lt_of_lt_of_le gap safe
  let r := result n x y w
  have normal : r * curvature x w = crossTerm x y w := by
    unfold r
    rw [((weightedFit x y w).2 pos).1, div_mul_cancel₀ _ (ne_of_gt pos)]
  have residual : |b - r * a| ≤ eb + |r| * ea := by
    rw [show b - r * a = (b - crossTerm x y w) - r * (a - curvature x w) by
      rw [← normal]
      ring]
    refine (abs_sub _ _).trans (add_le_add num ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left den (abs_nonneg r)
  refine (abs_sub_le z (b / a) r).trans (add_le_add division ?_)
  rw [div_sub' (ne_of_gt ha), mul_comm a r, abs_div, abs_of_pos ha]
  exact div_le_div₀ ((abs_nonneg _).trans residual) residual gap safe

#print axioms fitError
