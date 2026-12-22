
-- Appended to the generated definitions of defined and result.
variable {n : ℕ} (x y w : Fin n → ℝ)

noncomputable def curvature := ∑ i, w i * (x i * x i)
noncomputable def crossTerm := ∑ i, w i * x i * y i
noncomputable def loss (t : ℝ) := ∑ i, w i * (y i - t * x i)^2

theorem weightedFit :
    (defined n x y w ↔ 0 < curvature x w) ∧
    (0 < curvature x w →
      result n x y w = crossTerm x y w / curvature x w ∧
      (∑ i, w i * x i * (y i - result n x y w * x i)) = 0 ∧
      ∀ t : ℝ, loss x y w (result n x y w) ≤ loss x y w t) := by
  have same : (∑ i, w i * x i * x i) = curvature x w := by
    simp [curvature, mul_assoc]
  constructor
  · change (0 < curvature x w ∧ (∑ i, w i * x i * x i) ≠ 0) ↔ _
    rw [same]
    exact ⟨And.left, fun h => ⟨h, ne_of_gt h⟩⟩
  intro h
  have formula : result n x y w = crossTerm x y w / curvature x w := by
    change crossTerm x y w / (∑ i, w i * x i * x i) = _
    rw [same]
  have normal : (∑ i, w i * x i * (y i - result n x y w * x i)) = 0 := by
    calc
      _ = crossTerm x y w - result n x y w * curvature x w := by
        unfold crossTerm curvature
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = 0 := by rw [formula, div_mul_cancel₀ _ (ne_of_gt h), sub_self]
  refine ⟨formula, normal, ?_⟩
  intro t
  let r := result n x y w
  have gap : loss x y w t - loss x y w r =
      curvature x w * (t - r)^2 - 2 * (t - r) *
        (∑ i, w i * x i * (y i - r * x i)) := by
    unfold loss curvature
    rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib,
      ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  apply sub_nonneg.mp
  change 0 ≤ loss x y w t - loss x y w r
  rw [gap, show (∑ i, w i * x i * (y i - r * x i)) = 0 from normal,
      mul_zero, sub_zero]
  exact mul_nonneg h.le (sq_nonneg _)

#print axioms weightedFit
