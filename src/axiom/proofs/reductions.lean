namespace AxiomReduce

variable {n : ℕ}

/-- The largest entry. Meaningful only for a nonempty vector. -/
noncomputable def max (x : Fin n → ℝ) : ℝ := ⨆ i, x i

/-- The smallest entry. Meaningful only for a nonempty vector. -/
noncomputable def min (x : Fin n → ℝ) : ℝ := ⨅ i, x i

theorem le_max (x : Fin n → ℝ) (i : Fin n) : x i ≤ max x :=
  le_ciSup (Set.finite_range x).bddAbove i

theorem min_le (x : Fin n → ℝ) (i : Fin n) : min x ≤ x i :=
  ciInf_le (Set.finite_range x).bddBelow i

theorem nonempty (h : (0 : ℝ) < n) : Nonempty (Fin n) :=
  Fin.pos_iff_nonempty.mp (Nat.cast_pos.mp h)

theorem max_eq (h : (0 : ℝ) < n) (x : Fin n → ℝ) : ∃ i, max x = x i := by
  have := nonempty h
  obtain ⟨i, hi⟩ := exists_eq_ciSup_of_finite (f := x)
  exact ⟨i, hi.symm⟩

theorem min_eq (h : (0 : ℝ) < n) (x : Fin n → ℝ) : ∃ i, min x = x i := by
  have := nonempty h
  obtain ⟨i, hi⟩ := exists_eq_ciInf_of_finite (f := x)
  exact ⟨i, hi.symm⟩

theorem min_le_max (h : (0 : ℝ) < n) (x : Fin n → ℝ) : min x ≤ max x := by
  obtain ⟨i⟩ := nonempty h
  exact (min_le x i).trans (le_max x i)

/-- A nondecreasing function moves out of a maximum. -/
theorem max_map (h : (0 : ℝ) < n) (x : Fin n → ℝ) (f : ℝ → ℝ)
    (hf : ∀ a b, a ≤ b → f a ≤ f b) : max (fun i => f (x i)) = f (max x) := by
  obtain ⟨i, hi⟩ := max_eq h x
  obtain ⟨j, hj⟩ := max_eq h fun i => f (x i)
  apply le_antisymm
  · rw [hj]; exact hf _ _ (le_max x j)
  · rw [hi]; exact le_max (fun i => f (x i)) i

theorem min_map (h : (0 : ℝ) < n) (x : Fin n → ℝ) (f : ℝ → ℝ)
    (hf : ∀ a b, a ≤ b → f a ≤ f b) : min (fun i => f (x i)) = f (min x) := by
  obtain ⟨i, hi⟩ := min_eq h x
  obtain ⟨j, hj⟩ := min_eq h fun i => f (x i)
  apply le_antisymm
  · rw [hi]; exact min_le (fun i => f (x i)) i
  · rw [hj]; exact hf _ _ (min_le x j)

theorem max_neg (x : Fin n → ℝ) : max (fun i => -x i) = -min x := by
  rcases Nat.eq_zero_or_pos n with h | h
  · subst h; simp [max, min]
  · have h' : (0 : ℝ) < n := by exact_mod_cast h
    obtain ⟨i, hi⟩ := min_eq h' x
    obtain ⟨j, hj⟩ := max_eq h' fun i => -x i
    apply le_antisymm
    · rw [hj]; exact neg_le_neg (min_le x j)
    · rw [hi]; exact le_max (fun i => -x i) i

theorem min_neg (x : Fin n → ℝ) : min (fun i => -x i) = -max x := by
  have := max_neg fun i => -x i
  simp only [neg_neg] at this
  rw [this, neg_neg]

theorem max_const (h : (0 : ℝ) < n) (c : ℝ) : max (fun _ : Fin n => c) = c :=
  (max_eq h _).choose_spec

theorem min_const (h : (0 : ℝ) < n) (c : ℝ) : min (fun _ : Fin n => c) = c :=
  (min_eq h _).choose_spec

theorem max_add (h : (0 : ℝ) < n) (x : Fin n → ℝ) (c : ℝ) :
    max (fun i => x i + c) = max x + c :=
  max_map h x (· + c) fun _ _ h => add_le_add_left h c

theorem min_add (h : (0 : ℝ) < n) (x : Fin n → ℝ) (c : ℝ) :
    min (fun i => x i + c) = min x + c :=
  min_map h x (· + c) fun _ _ h => add_le_add_left h c

theorem max_add' (h : (0 : ℝ) < n) (x : Fin n → ℝ) (c : ℝ) :
    max (fun i => c + x i) = c + max x :=
  max_map h x (c + ·) fun _ _ h => by linarith

theorem min_add' (h : (0 : ℝ) < n) (x : Fin n → ℝ) (c : ℝ) :
    min (fun i => c + x i) = c + min x :=
  min_map h x (c + ·) fun _ _ h => by linarith

theorem max_sub (h : (0 : ℝ) < n) (x : Fin n → ℝ) (c : ℝ) :
    max (fun i => x i - c) = max x - c :=
  max_map h x (· - c) fun _ _ h => by linarith

theorem min_sub (h : (0 : ℝ) < n) (x : Fin n → ℝ) (c : ℝ) :
    min (fun i => x i - c) = min x - c :=
  min_map h x (· - c) fun _ _ h => by linarith

theorem max_mul (h : (0 : ℝ) < n) (x : Fin n → ℝ) (c : ℝ) (hc : 0 ≤ c) :
    max (fun i => c * x i) = c * max x :=
  max_map h x (c * ·) fun _ _ h => mul_le_mul_of_nonneg_left h hc

theorem min_mul (h : (0 : ℝ) < n) (x : Fin n → ℝ) (c : ℝ) (hc : 0 ≤ c) :
    min (fun i => c * x i) = c * min x :=
  min_map h x (c * ·) fun _ _ h => mul_le_mul_of_nonneg_left h hc

theorem max_mul' (h : (0 : ℝ) < n) (x : Fin n → ℝ) (c : ℝ) (hc : 0 ≤ c) :
    max (fun i => x i * c) = max x * c :=
  max_map h x (· * c) fun _ _ h => mul_le_mul_of_nonneg_right h hc

theorem min_mul' (h : (0 : ℝ) < n) (x : Fin n → ℝ) (c : ℝ) (hc : 0 ≤ c) :
    min (fun i => x i * c) = min x * c :=
  min_map h x (· * c) fun _ _ h => mul_le_mul_of_nonneg_right h hc

/-- Shares of a positive total add up to 1. -/
theorem shares (h : (0 : ℝ) < n) (x : Fin n → ℝ) (hx : ∀ i, 0 < x i) :
    ∑ i, x i / ∑ j, x j = 1 := by
  have := nonempty h
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (Finset.sum_pos (fun i _ => hx i) Finset.univ_nonempty))

end AxiomReduce
