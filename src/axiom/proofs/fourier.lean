namespace AxiomFourier

/-! The discrete Fourier transform as a symmetric matrix, and its inverse. -/

open AxiomMatrix (T mul mulVec)

variable {m : ℕ}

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

noncomputable def fft (n : ℕ) (i j : Fin n) : ℂ :=
  Complex.exp (-(2 * Real.pi * Complex.I * (i : ℕ) * (j : ℕ) / n))

noncomputable def ifft (n : ℕ) (i j : Fin n) : ℂ :=
  Complex.exp (2 * Real.pi * Complex.I * (i : ℕ) * (j : ℕ) / n) / n

theorem T_fft (n : ℕ) : T (fft n) = fft n := by
  funext i j; simp only [T, fft]; rw [mul_right_comm]

theorem T_ifft (n : ℕ) : T (ifft n) = ifft n := by
  funext i j; simp only [T, ifft]; rw [mul_right_comm]

theorem size_ne_zero {n : ℕ} (i : Fin n) : (n : ℂ) ≠ 0 := by
  have : n ≠ 0 := fun h => by subst h; exact i.elim0
  exact_mod_cast this

theorem conj_ifft (n : ℕ) (i j : Fin n) :
    starRingEnd ℂ (ifft n i j) = (n : ℂ)⁻¹ * fft n i j := by
  unfold fft ifft
  rw [map_div₀, ← Complex.exp_conj, div_eq_inv_mul]
  simp only [map_div₀, map_mul, Complex.conj_I, Complex.conj_ofReal, Complex.conj_ofNat,
    Complex.conj_natCast]
  congr 2; ring

theorem conj_fft (n : ℕ) (i j : Fin n) :
    starRingEnd ℂ (fft n i j) = (n : ℂ) * ifft n i j := by
  have h := congrArg (starRingEnd ℂ) (conj_ifft n i j)
  simp only [Complex.conj_conj, map_mul, map_inv₀, Complex.conj_natCast] at h
  rw [h, mul_inv_cancel_left₀ (size_ne_zero i)]

theorem ifft_fft (n : ℕ) : mul (ifft n) (fft n) = fun i j => if i = j then 1 else 0 := by
  funext i j
  have hc := size_ne_zero i
  have hn : n ≠ 0 := by exact_mod_cast hc
  have e : ∀ k : Fin n, ifft n i k * fft n k j = Complex.exp (2 * Real.pi * Complex.I *
      (((i : ℕ) - (j : ℕ) : ℤ) : ℂ) / n * (k : ℕ)) / n := fun k => by
    unfold ifft fft
    rw [div_mul_eq_mul_div, ← Complex.exp_add]; congr 2; push_cast; ring
  simp only [mul, e]
  rw [← Finset.sum_div, expsum n hn]
  by_cases h : i = j
  · subst h; simp [hc]
  · have : ¬ (n : ℤ) ∣ ((i : ℕ) - (j : ℕ) : ℤ) := fun hd => by
      have := Int.eq_zero_of_abs_lt_dvd hd (by rw [abs_lt]; constructor <;> omega)
      exact h (Fin.ext (by omega))
    simp [h, this]

theorem fft_ifft (n : ℕ) : mul (fft n) (ifft n) = fun i j => if i = j then 1 else 0 := by
  have h := congrArg T (ifft_fft n)
  rw [AxiomMatrix.T_mul, T_fft, T_ifft] at h
  rw [h]; funext i j; simp only [T, eq_comm]

/-! One after the other, on a vector and on the columns and rows of a matrix. -/

theorem ifft_fft_mulVec (n : ℕ) (x : Fin n → ℂ) :
    mulVec (ifft n) (mulVec (fft n) x) = x := by
  rw [← AxiomMatrix.mul_mulVec, ifft_fft]; funext i; simp [mulVec]

theorem fft_ifft_mulVec (n : ℕ) (x : Fin n → ℂ) :
    mulVec (fft n) (mulVec (ifft n) x) = x := by
  rw [← AxiomMatrix.mul_mulVec, fft_ifft]; funext i; simp [mulVec]

theorem ifft_fft_mul (n : ℕ) (X : Fin n → Fin m → ℂ) :
    mul (ifft n) (mul (fft n) X) = X := by
  rw [← AxiomMatrix.mul_mul, ifft_fft]; funext i j; simp [mul]

theorem fft_ifft_mul (n : ℕ) (X : Fin n → Fin m → ℂ) :
    mul (fft n) (mul (ifft n) X) = X := by
  rw [← AxiomMatrix.mul_mul, fft_ifft]; funext i j; simp [mul]

theorem mul_ifft_fft (n : ℕ) (X : Fin m → Fin n → ℂ) :
    mul X (mul (ifft n) (fft n)) = X := by
  rw [ifft_fft]; funext i j; simp [mul]

theorem mul_fft_ifft (n : ℕ) (X : Fin m → Fin n → ℂ) :
    mul X (mul (fft n) (ifft n)) = X := by
  rw [fft_ifft]; funext i j; simp [mul]

/-! The transform of a conjugate is the conjugate of the other transform, up to the
length. This moves a transform across a sum of products. -/

theorem ifft_conj (n : ℕ) (x : Fin n → ℂ) (k : Fin n) :
    mulVec (ifft n) (fun j => starRingEnd ℂ (x j)) k =
      (n : ℂ)⁻¹ * starRingEnd ℂ (mulVec (fft n) x k) := by
  simp only [mulVec, map_sum, map_mul, conj_fft, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mul_assoc, inv_mul_cancel_left₀ (size_ne_zero k)]

theorem fft_conj (n : ℕ) (x : Fin n → ℂ) (k : Fin n) :
    mulVec (fft n) (fun j => starRingEnd ℂ (x j)) k =
      (n : ℂ) * starRingEnd ℂ (mulVec (ifft n) x k) := by
  simp only [mulVec, map_sum, map_mul, conj_ifft, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mul_assoc, mul_inv_cancel_left₀ (size_ne_zero k)]

theorem dot_ifft (n : ℕ) (x y : Fin n → ℂ) :
    ∑ i, starRingEnd ℂ (x i) * mulVec (ifft n) y i =
      ∑ k, (n : ℂ)⁻¹ * (starRingEnd ℂ (mulVec (fft n) x k) * y k) := by
  rw [AxiomMatrix.dot_mulVec, T_ifft]
  exact Finset.sum_congr rfl fun k _ => by rw [ifft_conj, mul_assoc]

theorem dot_fft (n : ℕ) (x y : Fin n → ℂ) :
    ∑ i, starRingEnd ℂ (x i) * mulVec (fft n) y i =
      ∑ k, (n : ℂ) * (starRingEnd ℂ (mulVec (ifft n) x k) * y k) := by
  rw [AxiomMatrix.dot_mulVec, T_fft]
  exact Finset.sum_congr rfl fun k _ => by rw [fft_conj, mul_assoc]

theorem ifft_dot (n : ℕ) (x y : Fin n → ℂ) :
    ∑ i, starRingEnd ℂ (mulVec (ifft n) y i) * x i =
      ∑ k, (n : ℂ)⁻¹ * (starRingEnd ℂ (y k) * mulVec (fft n) x k) := by
  have h := congrArg (starRingEnd ℂ) (dot_ifft n x y)
  simp only [map_sum, map_mul, Complex.conj_conj, map_inv₀, Complex.conj_natCast] at h
  simpa only [mul_comm] using h

theorem fft_dot (n : ℕ) (x y : Fin n → ℂ) :
    ∑ i, starRingEnd ℂ (mulVec (fft n) y i) * x i =
      ∑ k, (n : ℂ) * (starRingEnd ℂ (y k) * mulVec (ifft n) x k) := by
  have h := congrArg (starRingEnd ℂ) (dot_fft n x y)
  simp only [map_sum, map_mul, Complex.conj_conj, Complex.conj_natCast] at h
  simpa only [mul_comm] using h

/-- The real part of a product of one conjugate, by its parts. -/
theorem re_conj_mul (a b : ℂ) :
    (starRingEnd ℂ a * b).re = a.re * b.re + a.im * b.im := by
  simp [Complex.mul_re]

/-- A real array times the real part of an inverse transform, as after a filter. -/
theorem dot_re_ifft (n : ℕ) (x : Fin n → ℝ) (y : Fin n → ℂ) :
    ∑ i, x i * (mulVec (ifft n) y i).re =
      ∑ k, (n : ℝ)⁻¹ * ((mulVec (fft n) (fun i => (x i : ℂ)) k).re * (y k).re +
        (mulVec (fft n) (fun i => (x i : ℂ)) k).im * (y k).im) := by
  have h := congrArg Complex.re (dot_ifft n (fun i => (x i : ℂ)) y)
  simp only [Complex.re_sum, Complex.conj_ofReal, Complex.re_ofReal_mul] at h
  rw [h]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [show (n : ℂ)⁻¹ = (((n : ℝ)⁻¹ : ℝ) : ℂ) by push_cast; rfl, Complex.re_ofReal_mul,
    re_conj_mul]

theorem re_ifft_dot (n : ℕ) (x : Fin n → ℝ) (y : Fin n → ℂ) :
    ∑ i, (mulVec (ifft n) y i).re * x i =
      ∑ k, (n : ℝ)⁻¹ * ((mulVec (fft n) (fun i => (x i : ℂ)) k).re * (y k).re +
        (mulVec (fft n) (fun i => (x i : ℂ)) k).im * (y k).im) := by
  rw [← dot_re_ifft]; exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

theorem mul_fft_apply (n : ℕ) (X : Fin m → Fin n → ℂ) (i : Fin m) (k : Fin n) :
    mul X (fft n) i k = mulVec (fft n) (X i) k := by
  unfold mul mulVec
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [show fft n j k = fft n k j from congrFun (congrFun (T_fft n) k) j, mul_comm]

theorem mul_ifft_apply (n : ℕ) (X : Fin m → Fin n → ℂ) (i : Fin m) (k : Fin n) :
    mul X (ifft n) i k = mulVec (ifft n) (X i) k := by
  unfold mul mulVec
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [show ifft n j k = ifft n k j from congrFun (congrFun (T_ifft n) k) j, mul_comm]

/-- The transform keeps the sum of squares, up to the length. -/
theorem sum_squares (n : ℕ) (x : Fin n → ℂ) :
    ∑ k, ((mulVec (fft n) x k).re * (mulVec (fft n) x k).re +
        (mulVec (fft n) x k).im * (mulVec (fft n) x k).im) =
      n * ∑ i, ((x i).re * (x i).re + (x i).im * (x i).im) := by
  have h := congrArg Complex.re (fft_dot n (mulVec (fft n) x) x)
  rw [ifft_fft_mulVec] at h
  simpa only [Complex.re_sum, re_conj_mul, ← Complex.ofReal_natCast (n := n),
    Complex.re_ofReal_mul, ← Finset.mul_sum] using h

theorem inv_re (n : ℕ) : ((n : ℂ)⁻¹).re = (n : ℝ)⁻¹ := by
  rw [show (n : ℂ)⁻¹ = (((n : ℝ)⁻¹ : ℝ) : ℂ) by push_cast; rfl, Complex.ofReal_re]

theorem inv_im (n : ℕ) : ((n : ℂ)⁻¹).im = 0 := by
  rw [show (n : ℂ)⁻¹ = (((n : ℝ)⁻¹ : ℝ) : ℂ) by push_cast; rfl, Complex.ofReal_im]

/-- Entry 0 of the transform is the sum of the entries. -/
theorem fft_zero (n : ℕ) (hn : 0 < n) (x : Fin n → ℂ) :
    mulVec (fft n) x ⟨0, hn⟩ = ∑ i, x i := by
  simp [mulVec, fft]

/-! Real data times an inverse transform, as one inner product per frequency: of columns,
then of rows. -/

theorem columns_dot (n : ℕ) (X : Fin n → Fin m → ℝ) (Z : Fin n → Fin m → ℂ) :
    ∑ i, ∑ j, X i j * (mul (ifft n) Z i j).re =
      ∑ k : Fin n, (n : ℝ)⁻¹ * AxiomComplex.dot (mul (fft n) (fun i j => (X i j : ℂ)) k) (Z k) := by
  rw [Finset.sum_comm]
  simp only [AxiomComplex.dot, Finset.mul_sum]
  rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin n)))]
  exact Finset.sum_congr rfl fun j _ => dot_re_ifft n (fun i => X i j) (fun k => Z k j)

theorem dot_columns (n : ℕ) (X : Fin n → Fin m → ℝ) (Z : Fin n → Fin m → ℂ) :
    ∑ i, ∑ j, (mul (ifft n) Z i j).re * X i j =
      ∑ k : Fin n, (n : ℝ)⁻¹ * AxiomComplex.dot (Z k) (mul (fft n) (fun i j => (X i j : ℂ)) k) := by
  simp only [mul_comm (Complex.re _), columns_dot, AxiomComplex.dot_comm (Z _)]

theorem rows_dot (n : ℕ) (X : Fin m → Fin n → ℝ) (Z : Fin n → Fin m → ℂ) :
    ∑ i, ∑ j, X i j * (mul (T Z) (ifft n) i j).re =
      ∑ k : Fin n, (n : ℝ)⁻¹ * AxiomComplex.dot (mul (fft n) (fun i j => Complex.ofReal (T X i j)) k) (Z k) := by
  rw [← columns_dot, Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
  rw [mul_ifft_apply]; rfl

theorem dot_rows (n : ℕ) (X : Fin m → Fin n → ℝ) (Z : Fin n → Fin m → ℂ) :
    ∑ i, ∑ j, (mul (T Z) (ifft n) i j).re * X i j =
      ∑ k : Fin n, (n : ℝ)⁻¹ * AxiomComplex.dot (Z k) (mul (fft n) (fun i j => Complex.ofReal (T X i j)) k) := by
  simp only [mul_comm (Complex.re _), rows_dot, AxiomComplex.dot_comm (Z _)]

end AxiomFourier
