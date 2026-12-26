namespace AxiomFourier

/-- The sum over k of exp(2 pi i m k / n), a geometric series. -/
theorem expsum (n : ℕ) (hn : n ≠ 0) (m : ℤ) :
    ∑ k : Fin n, Complex.exp (2 * Real.pi * Complex.I * m / n * (k : ℕ)) =
      if (n : ℤ) ∣ m then (n : ℂ) else 0 := by
  have hz := Complex.isPrimitiveRoot_exp n hn
  set r := Complex.exp (2 * Real.pi * Complex.I * m / n) with hr
  have hrm : r = Complex.exp (2 * Real.pi * Complex.I / n) ^ m := by
    rw [hr, ← Complex.exp_int_mul]; congr 1; ring
  have h1 : ∀ k : Fin n,
      Complex.exp (2 * Real.pi * Complex.I * m / n * (k : ℕ)) = r ^ (k : ℕ) := fun k => by
    rw [hr, ← Complex.exp_nat_mul]; congr 1; ring
  simp only [h1]
  rw [Fin.sum_univ_eq_sum_range (fun k => r ^ k) n]
  split_ifs with h
  · have : r = 1 := by rw [hrm]; exact (hz.zpow_eq_one_iff_dvd m).mpr h
    simp [this]
  · have hne : r ≠ 1 := fun e => h ((hz.zpow_eq_one_iff_dvd m).mp (hrm ▸ e))
    have hp : r ^ n = 1 := by
      rw [hrm, ← zpow_natCast, ← zpow_mul, mul_comm m (n : ℤ), zpow_mul,
        zpow_natCast, hz.pow_eq_one, one_zpow]
    rw [geom_sum_eq hne, hp]; simp

theorem cossum (n : ℕ) (hn : n ≠ 0) (m : ℤ) :
    ∑ k : Fin n, Real.cos (2 * Real.pi * m / n * (k : ℕ)) =
      if (n : ℤ) ∣ m then (n : ℝ) else 0 := by
  have h := congrArg Complex.re (expsum n hn m)
  rw [Complex.re_sum] at h
  convert h using 1
  · refine Finset.sum_congr rfl fun k _ => ?_
    rw [← Complex.exp_ofReal_mul_I_re]; congr 2; push_cast; ring
  · split_ifs <;> simp

theorem sinsum (n : ℕ) (hn : n ≠ 0) (m : ℤ) :
    ∑ k : Fin n, Real.sin (2 * Real.pi * m / n * (k : ℕ)) = 0 := by
  have h := congrArg Complex.im (expsum n hn m)
  rw [Complex.im_sum] at h
  have h0 : (if (n : ℤ) ∣ m then (n : ℂ) else 0).im = 0 := by split_ifs <;> simp
  rw [h0] at h
  convert h using 1
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← Complex.exp_ofReal_mul_I_im]; congr 2; push_cast; ring

/-- The symmetric matrix of the transform. -/
noncomputable def hartley (n : ℕ) (i j : Fin n) : ℝ :=
  (Real.cos (2 * Real.pi * (i : ℕ) * (j : ℕ) / n) +
    Real.sin (2 * Real.pi * (i : ℕ) * (j : ℕ) / n)) / Real.sqrt n

theorem hartley_symm (n : ℕ) (i j : Fin n) : hartley n i j = hartley n j i := by
  unfold hartley; rw [mul_right_comm]

theorem hartley_orth (n : ℕ) (i j : Fin n) :
    ∑ k : Fin n, hartley n i k * hartley n k j = if i = j then 1 else 0 := by
  have hn : n ≠ 0 := fun h => by subst h; exact i.elim0
  have hp : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
  have key : ∀ k : Fin n, hartley n i k * hartley n k j =
      (Real.cos (2 * Real.pi * ((i : ℤ) - (j : ℤ) : ℤ) / n * (k : ℕ)) +
       Real.sin (2 * Real.pi * ((i : ℤ) + (j : ℤ) : ℤ) / n * (k : ℕ))) / n := fun k => by
    rw [hartley_symm n k j]; unfold hartley
    rw [div_mul_div_comm, Real.mul_self_sqrt hp.le]
    have e1 : 2 * Real.pi * ((i : ℤ) - (j : ℤ) : ℤ) / n * (k : ℕ) =
      2 * Real.pi * (i : ℕ) * (k : ℕ) / n - 2 * Real.pi * (j : ℕ) * (k : ℕ) / n := by push_cast; ring
    have e2 : 2 * Real.pi * ((i : ℤ) + (j : ℤ) : ℤ) / n * (k : ℕ) =
      2 * Real.pi * (i : ℕ) * (k : ℕ) / n + 2 * Real.pi * (j : ℕ) * (k : ℕ) / n := by push_cast; ring
    rw [e1, e2, Real.cos_sub, Real.sin_add]; ring
  simp only [key]
  rw [← Finset.sum_div, Finset.sum_add_distrib, cossum n hn, sinsum n hn, add_zero]
  by_cases h : i = j
  · subst h; simp [hp.ne']
  · have : ¬ (n : ℤ) ∣ (i : ℤ) - (j : ℤ) := fun hd => by
      have := Int.eq_zero_of_abs_lt_dvd hd (by rw [abs_lt]; constructor <;> omega)
      exact h (Fin.ext (by omega))
    simp [h, this]

theorem T_hartley (n : ℕ) : AxiomMatrix.T (hartley n) = hartley n := by
  funext i j; exact hartley_symm n j i

theorem hartley_hartley (n : ℕ) :
    AxiomMatrix.mul (hartley n) (hartley n) = fun i j => if i = j then 1 else 0 := by
  funext i j; exact hartley_orth n i j

/-! The transform is its own inverse, for vectors and for rows and columns of a
matrix. -/

theorem mulVec_cancel (n : ℕ) (x : Fin n → ℝ) :
    AxiomMatrix.mulVec (hartley n) (AxiomMatrix.mulVec (hartley n) x) = x := by
  rw [← AxiomMatrix.mul_mulVec, hartley_hartley]
  funext i; simp [AxiomMatrix.mulVec]

theorem mul_cancel_left (n m : ℕ) (X : Fin n → Fin m → ℝ) :
    AxiomMatrix.mul (hartley n) (AxiomMatrix.mul (hartley n) X) = X := by
  rw [← AxiomMatrix.mul_mul, hartley_hartley]
  funext i j; simp [AxiomMatrix.mul]

theorem mul_cancel_right (n m : ℕ) (X : Fin m → Fin n → ℝ) :
    AxiomMatrix.mul X (AxiomMatrix.mul (hartley n) (hartley n)) = X := by
  rw [hartley_hartley]
  funext i j; simp [AxiomMatrix.mul]

end AxiomFourier
