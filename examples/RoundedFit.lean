
-- Both multiplication orders for the curvature use the same absolute mass.
noncomputable def budget (u : ℝ) (p q r : Fin n → ℝ) :=
  ((1 + u) ^ (n + 1) - 1) * ∑ i, |p i * q i * r i|

theorem roundedFit (u g a b z : ℝ) (hu : 0 ≤ u)
    (execution : FitExecution n x y w u g a b z)
    (margin : budget u w x x < curvature x w) :
    0 < g ∧ 0 < a ∧ defined n x y w ∧
    |z - result n x y w| ≤
      u * ((|crossTerm x y w| + budget u w x y) / (curvature x w - budget u w x x))
      + (budget u w x y + |result n x y w| * budget u w x x) /
          (curvature x w - budget u w x x) := by
  obtain ⟨guard, den, num, finalOp⟩ := execution
  have hg : |g - curvature x w| ≤ budget u w x x := by
    simpa [curvature, budget, mul_assoc, mul_comm, mul_left_comm] using guard.bound hu
  have ha : |a - curvature x w| ≤ budget u w x x := by
    simpa [curvature, budget, mul_assoc] using den.bound hu
  have hb : |b - crossTerm x y w| ≤ budget u w x y := by
    simpa [crossTerm, budget] using num.bound hu
  have lower : curvature x w - budget u w x x ≤ a := by linarith [(abs_le.mp ha).1]
  have gap := sub_pos.mpr margin
  have pos := lt_of_lt_of_le gap lower
  have hex : 0 < curvature x w := by linarith [abs_nonneg (a - curvature x w)]
  refine ⟨by linarith [(abs_le.mp hg).1], pos, (weightedFit x y w).1.mpr hex, ?_⟩
  apply fitError x y w (curvature x w) a b z _ _ _ le_rfl margin ha hb
  apply finalOp.trans
  apply mul_le_mul_of_nonneg_left _ hu
  rw [abs_div, abs_of_pos pos]
  have size : |b| ≤ |crossTerm x y w| + budget u w x y := by
    have tri := abs_add_le (b - crossTerm x y w) (crossTerm x y w)
    rw [sub_add_cancel] at tri
    linarith
  exact div_le_div₀ ((abs_nonneg _).trans size) size gap lower

#print axioms roundedFit
