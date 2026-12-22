
namespace Rounding

-- The backend assumption applies to one operation at a time.
def Local (u exact rounded : ℝ) : Prop := |rounded - exact| ≤ u * |exact|

lemma step {u a b c k m : ℝ} (hu : 0 ≤ u) (size : |a| ≤ m)
    (prev : |b - a| ≤ (k - 1) * m) (localErr : Local u b c) :
    |c - a| ≤ ((1 + u) * k - 1) * m := by
  have hb : |b| ≤ k * m := by
    have h := abs_add_le (b - a) a
    rw [sub_add_cancel] at h
    linarith
  unfold Local at localErr
  linarith [abs_sub_le c b a, mul_le_mul_of_nonneg_left hb hu]

-- Each leaf computes (p*q)*r with two individually rounded products.
-- A branch joins disjoint nonempty sets, so no summand is omitted or duplicated.
inductive Dot {ι : Type} [DecidableEq ι] (u : ℝ) (p q r : ι → ℝ) :
    Finset ι → ℝ → Prop where
  | leaf (i : ι) (t v : ℝ) (first : Local u (p i * q i) t)
      (second : Local u (t * r i) v) : Dot u p q r {i} v
  | join {s t : Finset ι} {a b c : ℝ} (left : Dot u p q r s a)
      (right : Dot u p q r t b) (disj : Disjoint s t)
      (add : Local u (a + b) c) : Dot u p q r (s ∪ t) c

variable {ι : Type} [DecidableEq ι] {u : ℝ} {p q r : ι → ℝ}
  {s : Finset ι} {v : ℝ}

lemma Dot.nonempty (d : Dot u p q r s v) : s.Nonempty := by
  induction d with
  | leaf => exact Finset.singleton_nonempty _
  | join _ _ _ _ ih _ => exact ih.mono Finset.subset_union_left

lemma Dot.bound (d : Dot u p q r s v) (hu : 0 ≤ u) :
    |v - ∑ i ∈ s, p i * q i * r i| ≤
      ((1 + u) ^ (s.card + 1) - 1) * ∑ i ∈ s, |p i * q i * r i| := by
  induction d with
  | leaf i t v h1 h2 =>
    simp only [Finset.sum_singleton, Finset.card_singleton]
    rw [show 1 + 1 = (2 : ℕ) by rfl, pow_two]
    apply step hu le_rfl _ h2
    rw [← sub_mul, abs_mul, abs_mul (p i * q i), add_sub_cancel_left, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right h1 (abs_nonneg _)
  | @join s t a b c left right disj add ihs iht =>
    have hs := Finset.card_pos.mpr left.nonempty
    have ht := Finset.card_pos.mpr right.nonempty
    have h1 : 1 ≤ 1 + u := by linarith
    rw [Finset.card_union_of_disjoint disj, Finset.sum_union disj, Finset.sum_union disj,
        pow_succ, mul_comm _ (1 + u)]
    apply step hu _ _ add
    · exact (abs_add_le _ _).trans (add_le_add
        (Finset.abs_sum_le_sum_abs ..) (Finset.abs_sum_le_sum_abs ..))
    rw [add_sub_add_comm, mul_add]
    apply (abs_add_le _ _).trans
    apply add_le_add
    · exact ihs.trans (mul_le_mul_of_nonneg_right
        (sub_le_sub_right (pow_le_pow_right₀ h1 (by omega)) _) (Finset.sum_nonneg fun _ _ => abs_nonneg _))
    · exact iht.trans (mul_le_mul_of_nonneg_right
        (sub_le_sub_right (pow_le_pow_right₀ h1 (by omega)) _) (Finset.sum_nonneg fun _ _ => abs_nonneg _))

end Rounding
