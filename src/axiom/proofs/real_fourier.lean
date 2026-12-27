
namespace AxiomRealFourier

/-! The transform of real data, which keeps the frequencies up to n / 2: the others are
conjugates of these. Its inverse is the real part of a product with a matrix. -/

open AxiomMatrix (T mul mulVec)

variable {m : ℕ}

/-- How often entry k of the half spectrum occurs in the whole one. -/
def times (n k : ℕ) : ℕ := if k = 0 ∨ 2 * k = n then 1 else 2

theorem fold_sum (n : ℕ) (hn : 0 < n) (f : ℕ → ℝ)
    (hf : ∀ k, 0 < k → k < n → f (n - k) = f k) :
    ∑ k ∈ Finset.range n, f k = ∑ k ∈ Finset.range (n / 2 + 1), times n k * f k := by
  obtain ⟨m, rfl | rfl⟩ : ∃ m, n = 2 * m + 1 ∨ n = 2 * (m + 1) := ⟨(n - 1) / 2, by omega⟩
  · have e : (2 * m + 1) / 2 + 1 = m + 1 := by omega
    rw [e, Finset.sum_range_succ', Finset.sum_range_succ' (fun k => times _ k * f k),
      show 2 * m = m + m by ring, Finset.sum_range_add,
      ← Finset.sum_range_reflect (fun k => f (m + k + 1)) m, ← Finset.sum_add_distrib]
    congr 1
    · refine Finset.sum_congr rfl fun k hk => ?_
      have := Finset.mem_range.mp hk
      have h := hf (k + 1) (by omega) (by omega)
      rw [times, ite_eq_right (by omega), show m + (m - 1 - k) + 1 = 2 * m + 1 - (k + 1) by omega, h]
      ring
    · simp [times]
  · have e : 2 * (m + 1) / 2 + 1 = m + 1 + 1 := by omega
    rw [e, show 2 * (m + 1) = (m + 1 + m) + 1 by ring, Finset.sum_range_succ',
      Finset.sum_range_succ' (fun k => times _ k * f k), Finset.sum_range_add,
      Finset.sum_range_succ (fun k => f (k + 1)) m,
      Finset.sum_range_succ (fun k => times _ (k + 1) * f (k + 1)) m,
      ← Finset.sum_range_reflect (fun k => f (m + 1 + k + 1)) m]
    have h1 : ∑ k ∈ Finset.range m, times (m + 1 + m + 1) (k + 1) * f (k + 1) =
        ∑ k ∈ Finset.range m, f (k + 1) +
          ∑ k ∈ Finset.range m, f (m + 1 + (m - 1 - k) + 1) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k hk => ?_
      have := Finset.mem_range.mp hk
      have h := hf (k + 1) (by omega) (by omega)
      rw [times, ite_eq_right (by omega),
        show m + 1 + (m - 1 - k) + 1 = 2 * (m + 1) - (k + 1) by omega, h]
      ring
    have h2 : times (m + 1 + m + 1) (m + 1) = 1 := by rw [times, ite_eq_left (by omega)]
    have h3 : times (m + 1 + m + 1) 0 = 1 := by simp [times]
    rw [h1, h2, h3]; ring

noncomputable def rfft (n : ℕ) (k : Fin (n / 2 + 1)) (j : Fin n) : ℂ :=
  Complex.exp (-(2 * Real.pi * Complex.I * (k : ℕ) * (j : ℕ) / n))

noncomputable def irfft (n : ℕ) (j : Fin n) (k : Fin (n / 2 + 1)) : ℂ :=
  (((times n k : ℝ) / n : ℝ) : ℂ) * Complex.exp (2 * Real.pi * Complex.I * (k : ℕ) * (j : ℕ) / n)

theorem conj_rfft (n : ℕ) (k : Fin (n / 2 + 1)) (j : Fin n) :
    starRingEnd ℂ (rfft n k j) =
      Complex.exp (2 * Real.pi * Complex.I * (k : ℕ) * (j : ℕ) / n) := by
  unfold rfft
  rw [← Complex.exp_conj]
  simp only [map_neg, map_div₀, map_mul, Complex.conj_I, Complex.conj_ofReal,
    Complex.conj_ofNat, Complex.conj_natCast]
  congr 1; ring

/-- The adjoint of irfft: all claims about symmetric and positive filters. -/
theorem dot_irfft (n : ℕ) (x : Fin n → ℝ) (z : Fin (n / 2 + 1) → ℂ) :
    ∑ j, x j * (∑ k, irfft n j k * z k).re =
      ∑ k : Fin (n / 2 + 1), times n k / n * (starRingEnd ℂ (∑ j, rfft n k j * (x j : ℂ)) * z k).re := by
  simp only [Complex.re_sum, map_sum, map_mul, Complex.conj_ofReal, conj_rfft,
    Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => ?_
  rw [← Complex.re_ofReal_mul, ← Complex.re_ofReal_mul]
  unfold irfft; congr 1; ring

theorem irfft_rfft_entry (n : ℕ) (i j : Fin n) :
    ∑ k, (irfft n i k * rfft n k j).re = if i = j then 1 else 0 := by
  have hn : 0 < n := i.pos
  have hc : (n : ℂ) ≠ 0 := by exact_mod_cast hn.ne'
  set f : ℕ → ℂ := fun k =>
    Complex.exp (2 * Real.pi * Complex.I * (((i : ℕ) - (j : ℕ) : ℤ) : ℂ) / n * (k : ℕ)) with hf
  have e : ∀ k : Fin (n / 2 + 1),
      (irfft n i k * rfft n k j).re = times n k * (f k).re / n := fun k => by
    unfold irfft rfft
    rw [mul_assoc, ← Complex.exp_add, Complex.re_ofReal_mul, div_mul_eq_mul_div]
    congr 4; push_cast; ring
  simp only [e]
  rw [← Finset.sum_div, Fin.sum_univ_eq_sum_range (fun k => times n k * (f k).re),
    ← fold_sum n hn (fun k => (f k).re)]
  · have h := AxiomFourier.expsum n hn.ne' ((i : ℕ) - (j : ℕ) : ℤ)
    rw [Fin.sum_univ_eq_sum_range f n] at h
    rw [← Complex.re_sum, h]
    by_cases hij : i = j
    · subst hij; simp [hn.ne']
    · have : ¬ (n : ℤ) ∣ ((i : ℕ) - (j : ℕ) : ℤ) := fun hd => by
        have := Int.eq_zero_of_abs_lt_dvd hd (by rw [abs_lt]; constructor <;> omega)
        exact hij (Fin.ext (by omega))
      simp [this, hij]
  · intro k _ hk
    have : f (n - k) = starRingEnd ℂ (f k) := by
      simp only [hf]
      rw [← Complex.exp_conj, Complex.exp_eq_exp_iff_exists_int]
      refine ⟨(i : ℕ) - (j : ℕ), ?_⟩
      simp only [map_div₀, map_mul, Complex.conj_I, Complex.conj_ofReal, Complex.conj_ofNat,
        Complex.conj_natCast, map_intCast]
      rw [Nat.cast_sub hk.le]; field_simp; push_cast; ring
    simp [this]

/-- irfft undoes rfft, for even and odd lengths. -/
theorem irfft_rfft (n : ℕ) (x : Fin n → ℝ) (i : Fin n) :
    (∑ k, irfft n i k * ∑ j, rfft n k j * (x j : ℂ)).re = x i := by
  have : (∑ k, irfft n i k * ∑ j, rfft n k j * (x j : ℂ)).re =
      ∑ j, x j * ∑ k, (irfft n i k * rfft n k j).re := by
    simp only [Complex.re_sum, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
    rw [← Complex.re_ofReal_mul]; congr 1; ring
  rw [this]; simp only [irfft_rfft_entry]; simp

/-- fold_sum for the terms of a spectrum with real ends. -/
theorem fold_complex (n : ℕ) (hn : 0 < n) (f : ℕ → ℂ) (h0 : (f 0).im = 0)
    (hf : ∀ k, 0 < k → k < n → f (n - k) = starRingEnd ℂ (f k)) :
    ∑ k ∈ Finset.range n, f k =
      ((∑ k ∈ Finset.range (n / 2 + 1), times n k * (f k).re : ℝ) : ℂ) := by
  apply Complex.ext
  · rw [Complex.re_sum, Complex.ofReal_re, ← fold_sum n hn (fun k => (f k).re)]
    intro k h1 h2; simp [hf k h1 h2]
  · rw [Complex.im_sum, Complex.ofReal_im]
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    rw [Finset.sum_range_succ', h0, add_zero]
    have h := Finset.sum_range_reflect (fun k => (f (k + 1)).im) m
    have h' : ∑ k ∈ Finset.range m, (f (m - 1 - k + 1)).im =
        -∑ k ∈ Finset.range m, (f (k + 1)).im := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun k hk => ?_
      have := Finset.mem_range.mp hk
      rw [show m - 1 - k + 1 = m + 1 - (k + 1) by omega, hf (k + 1) (by omega) (by omega)]
      simp
    linarith

/-- The whole spectrum with this half. -/
noncomputable def whole (n : ℕ) (z : Fin (n / 2 + 1) → ℂ) (k : ℕ) : ℂ :=
  if h : k < n / 2 + 1 then z ⟨k, h⟩
  else if h : n - k < n / 2 + 1 then starRingEnd ℂ (z ⟨n - k, h⟩) else 0

/-- rfft undoes irfft if the entries that a real array makes real are real. -/
theorem rfft_irfft (n : ℕ) (hn : 0 < n) (z : Fin (n / 2 + 1) → ℂ)
    (h0 : (z ⟨0, by omega⟩).im = 0) (h1 : 2 ∣ n → (z ⟨n / 2, by omega⟩).im = 0)
    (l : Fin (n / 2 + 1)) :
    ∑ j, rfft n l j * (((∑ k, irfft n j k * z k).re : ℝ) : ℂ) = z l := by
  have hw : ∀ k, 0 < k → k < n → whole n z (n - k) = starRingEnd ℂ (whole n z k) := by
    intro k hk hk'
    unfold whole
    by_cases ha : k < n / 2 + 1
    · by_cases hb : n - k < n / 2 + 1
      · have hk2 : k = n / 2 := by omega
        have hd : 2 ∣ n := by omega
        have : n - k = n / 2 := by omega
        rw [dite_eq_left hb, dite_eq_left ha, show (⟨n - k, hb⟩ : Fin (n / 2 + 1)) = ⟨n / 2, by omega⟩
          from Fin.ext this, show (⟨k, ha⟩ : Fin (n / 2 + 1)) = ⟨n / 2, by omega⟩ from Fin.ext hk2]
        exact (Complex.conj_eq_iff_im.mpr (h1 hd)).symm
      · have hn' : n - (n - k) = k := by omega
        rw [dite_eq_right hb, dite_eq_left (by omega : n - (n - k) < n / 2 + 1), dite_eq_left ha]
        congr 2; exact Fin.ext hn'
    · have hb : n - k < n / 2 + 1 := by omega
      rw [dite_eq_left hb, dite_eq_right ha, dite_eq_left hb, Complex.conj_conj]
  have hl : (l : ℕ) < n ∨ n = 1 := by omega
  have hln : (l : ℕ) < n := by omega
  have hi : ∀ j : Fin n, (((∑ k, irfft n j k * z k).re : ℝ) : ℂ) =
      ∑ k : Fin n, AxiomFourier.ifft n j k * whole n z k := by
    intro j
    set f : ℕ → ℂ := fun k =>
      Complex.exp (2 * Real.pi * Complex.I * (j : ℕ) * (k : ℕ) / n) / n * whole n z k with hf
    have hc : (n : ℂ) ≠ 0 := by exact_mod_cast hn.ne'
    have hs := fold_complex n hn f (by simp [hf, whole]; exact Or.inr h0) (by
      intro k hk hk'
      simp only [hf, hw k hk hk', map_mul, map_div₀, Complex.conj_natCast]
      congr 2
      rw [← Complex.exp_conj, Complex.exp_eq_exp_iff_exists_int]
      refine ⟨(j : ℕ), ?_⟩
      simp only [map_div₀, map_mul, Complex.conj_I, Complex.conj_ofReal, Complex.conj_ofNat,
        Complex.conj_natCast]
      rw [Nat.cast_sub hk'.le]; field_simp; push_cast; ring)
    have hr : ∑ k : Fin n, AxiomFourier.ifft n j k * whole n z k = ∑ k ∈ Finset.range n, f k := by
      rw [← Fin.sum_univ_eq_sum_range f n]; rfl
    rw [hr, hs, ← Fin.sum_univ_eq_sum_range (fun k => times n k * (f k).re) (n / 2 + 1),
      Complex.re_sum]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    have hz : whole n z k = z k := by unfold whole; rw [dite_eq_left k.isLt]
    simp only [hf, hz]
    rw [← Complex.re_ofReal_mul]
    unfold irfft
    congr 1; push_cast
    rw [mul_right_comm (2 * (Real.pi : ℂ) * Complex.I) ((j : ℕ) : ℂ)]; ring
  simp only [hi]
  have h := congrFun (AxiomFourier.fft_ifft_mulVec n (fun k => whole n z k)) ⟨l, hln⟩
  have hz : whole n z l = z l := by unfold whole; rw [dite_eq_left l.isLt]
  exact Eq.trans rfl (h.trans hz)


/-! The same facts for products, as programs write them. -/

theorem undo (n : ℕ) (x : Fin n → ℝ) (i : Fin n) :
    (mulVec (irfft n) (mulVec (rfft n) (fun j => Complex.ofReal (x j))) i).re = x i :=
  irfft_rfft n x i

theorem undo_mulVec (n : ℕ) (A : Fin n → Fin m → ℝ) (x : Fin m → ℝ) (i : Fin n) :
    (mulVec (irfft n) (mulVec (rfft n) (mulVec (fun i j => Complex.ofReal (A i j))
      (fun j => Complex.ofReal (x j)))) i).re = mulVec A x i := by
  rw [← irfft_rfft n (mulVec A x) i]
  simp only [AxiomComplex.ofReal_mulVec]; rfl

theorem mul_T_rfft_apply (n : ℕ) (X : Fin m → Fin n → ℂ) (i : Fin m) (k : Fin (n / 2 + 1)) :
    mul X (T (rfft n)) i k = mulVec (rfft n) (X i) k := by
  unfold mul mulVec; exact Finset.sum_congr rfl fun j _ => mul_comm _ _

theorem mul_T_irfft_apply (n : ℕ) (X : Fin m → Fin (n / 2 + 1) → ℂ) (i : Fin m) (j : Fin n) :
    mul X (T (irfft n)) i j = mulVec (irfft n) (X i) j := by
  unfold mul mulVec; exact Finset.sum_congr rfl fun k _ => mul_comm _ _

/-- Rows of real data. -/
theorem undo_rows (n : ℕ) (X : Fin m → Fin n → ℝ) (i : Fin m) (j : Fin n) :
    (mul (fun i j => Complex.ofReal (X i j)) (mul (T (rfft n)) (T (irfft n))) i j).re =
      X i j := by
  rw [← AxiomMatrix.mul_mul, mul_T_irfft_apply]
  simp only [funext (mul_T_rfft_apply n _ i)]
  exact irfft_rfft n (X i) j

theorem undo_row (n : ℕ) (X : Fin m → Fin n → ℝ) (i : Fin m) (j : Fin n) :
    (mulVec (irfft n) (mul (fun i j => Complex.ofReal (X i j)) (T (rfft n)) i) j).re =
      X i j := by
  rw [show mul _ (T (rfft n)) i = _ from funext (mul_T_rfft_apply n _ i)]
  exact irfft_rfft n (X i) j

/-- The same after the real part has moved past the data. -/
theorem undo_matrix (n : ℕ) (X : Fin m → Fin n → ℝ) :
    mul X (fun i j => (mul (T (rfft n)) (T (irfft n)) i j).re) = X := by
  funext i j; rw [← AxiomComplex.re_mul]; exact undo_rows n X i j

theorem undo_matrix_rows (n : ℕ) (X : Fin m → Fin n → ℝ) :
    mul X (fun i j => (mulVec (irfft n) (T (rfft n) i) j).re) = X := by
  simp only [← mul_T_irfft_apply]; exact undo_matrix n X

theorem undo_columns (n : ℕ) (X : Fin n → Fin m → ℝ) (i : Fin n) (j : Fin m) :
    (mul (irfft n) (mul (rfft n) (fun i j => Complex.ofReal (X i j))) i j).re = X i j :=
  irfft_rfft n (fun i => X i j) i

/-- The first entry and, for even n, the last are real, as for the transform of real data. -/
def Ends (n : ℕ) (z : Fin (n / 2 + 1) → ℂ) : Prop :=
  (z ⟨0, by omega⟩).im = 0 ∧ (2 ∣ n → (z ⟨n / 2, by omega⟩).im = 0)

theorem redo (n : ℕ) (z : Fin (n / 2 + 1) → ℂ) (hn : 0 < n) (h : Ends n z) (l : Fin (n / 2 + 1)) :
    mulVec (rfft n) (fun j => Complex.ofReal (mulVec (irfft n) z j).re) l = z l :=
  rfft_irfft n hn z h.1 h.2 l

theorem get_first {α : Type} [Zero α] {n : ℕ} (z : Fin (n / 2 + 1) → α) :
    AxiomLoop.get z 0 = z ⟨0, by omega⟩ := dite_eq_left (by omega)

theorem get_last {α : Type} [Zero α] {n : ℕ} (z : Fin (n / 2 + 1) → α) :
    AxiomLoop.get z (n / 2) = z ⟨n / 2, by omega⟩ := dite_eq_left (by omega)

theorem ends_of (n : ℕ) (z : Fin (n / 2 + 1) → ℂ) (h0 : (z ⟨0, by omega⟩).im = 0)
    (h1 : (z ⟨n / 2, by omega⟩).im = 0) : Ends n z := ⟨h0, fun _ => h1⟩

theorem ends_get (n : ℕ) (z : Fin (n / 2 + 1) → ℂ) (h0 : (AxiomLoop.get z 0).im = 0)
    (h1 : (AxiomLoop.get z (n / 2 + 1 - 1)).im = 0) : Ends n z := by
  rw [Nat.add_sub_cancel, get_last] at h1; rw [get_first] at h0; exact ⟨h0, fun _ => h1⟩

theorem ends_real (n : ℕ) (x : Fin (n / 2 + 1) → ℝ) : Ends n (fun k => Complex.ofReal (x k)) :=
  ⟨Complex.ofReal_im _, fun _ => Complex.ofReal_im _⟩

theorem ends_const (n : ℕ) (c : ℂ) (h : c.im = 0) : Ends n (fun _ => c) := ⟨h, fun _ => h⟩

theorem ends_rfft_of (n : ℕ) (x : Fin n → ℂ) (hx : ∀ j, (x j).im = 0) :
    Ends n (mulVec (rfft n) x) := by
  have e : ∀ k : Fin (n / 2 + 1), (∀ j : Fin n, (rfft n k j).im = 0) →
      (mulVec (rfft n) x k).im = 0 := fun k h => by
    unfold mulVec; rw [Complex.im_sum]
    exact Finset.sum_eq_zero fun j _ => by simp [Complex.mul_im, h, hx]
  refine ⟨e _ fun j => by simp [rfft], fun hd => e _ fun j => ?_⟩
  obtain ⟨m, rfl⟩ := hd
  have hm : (m : ℂ) ≠ 0 := by have := j.pos; exact_mod_cast (by omega : m ≠ 0)
  have : -(2 * Real.pi * Complex.I * ((2 * m / 2 : ℕ) : ℂ) * (j : ℕ) / ((2 * m : ℕ) : ℂ)) =
      ((-(Real.pi * (j : ℕ)) : ℝ) : ℂ) * Complex.I := by
    rw [Nat.mul_div_cancel_left m (by norm_num)]; push_cast; field_simp
  show (Complex.exp _).im = 0
  rw [this, Complex.exp_ofReal_mul_I_im, Real.sin_neg, mul_comm, Real.sin_nat_mul_pi, neg_zero]

theorem ends_rfft (n : ℕ) (x : Fin n → ℝ) :
    Ends n (mulVec (rfft n) (fun j => Complex.ofReal (x j))) :=
  ends_rfft_of n _ fun _ => Complex.ofReal_im _

theorem ends_rfft_row (n : ℕ) (X : Fin m → Fin n → ℂ) (i : Fin m)
    (hx : ∀ j, (X i j).im = 0) : Ends n (mul X (T (rfft n)) i) := by
  rw [show mul X (T (rfft n)) i = _ from funext (mul_T_rfft_apply n X i)]
  exact ends_rfft_of n _ hx

section
variable {n : ℕ} {y z : Fin (n / 2 + 1) → ℂ}

theorem ends_map (f : ℂ → ℂ) (hf : ∀ a, a.im = 0 → (f a).im = 0) (hz : Ends n z) :
    Ends n (fun k => f (z k)) := ⟨hf _ hz.1, fun h => hf _ (hz.2 h)⟩

theorem ends_map₂ (f : ℂ → ℂ → ℂ) (hf : ∀ a b, a.im = 0 → b.im = 0 → (f a b).im = 0)
    (hy : Ends n y) (hz : Ends n z) : Ends n (fun k => f (y k) (z k)) :=
  ⟨hf _ _ hy.1 hz.1, fun h => hf _ _ (hy.2 h) (hz.2 h)⟩

theorem ends_mul : Ends n y → Ends n z → Ends n (fun k => y k * z k) :=
  ends_map₂ (· * ·) fun a b ha hb => by simp [Complex.mul_im, ha, hb]

theorem ends_div : Ends n y → Ends n z → Ends n (fun k => y k / z k) :=
  ends_map₂ (· / ·) fun a b ha hb => by simp [Complex.div_im, ha, hb]

theorem ends_add : Ends n y → Ends n z → Ends n (fun k => y k + z k) :=
  ends_map₂ (· + ·) fun a b ha hb => by simp [ha, hb]

theorem ends_sub : Ends n y → Ends n z → Ends n (fun k => y k - z k) :=
  ends_map₂ (· - ·) fun a b ha hb => by simp [ha, hb]

theorem ends_inv : Ends n z → Ends n (fun k => (z k)⁻¹) :=
  ends_map (·⁻¹) fun a h => by simp [Complex.inv_im, h]

theorem ends_neg : Ends n z → Ends n (fun k => -z k) := ends_map (-·) fun a h => by simp [h]

theorem ends_conj : Ends n z → Ends n (fun k => starRingEnd ℂ (z k)) :=
  ends_map (starRingEnd ℂ) fun a h => by simp [h]
end

/-- Real combinations of rows, with other coefficients at every frequency. -/
theorem ends_mix {p : ℕ} (M : Fin (n / 2 + 1) → Fin m → Fin p → ℝ)
    (Z : Fin (n / 2 + 1) → Fin p → ℂ) (i : Fin m) (hz : ∀ j, Ends n (fun k => Z k j)) :
    Ends n (fun k => mulVec (fun i j => Complex.ofReal (M k i j)) (Z k) i) := by
  refine ⟨?_, fun h => ?_⟩ <;> simp only [mulVec, Complex.im_sum] <;>
    refine Finset.sum_eq_zero fun j _ => ?_
  · have e := (hz j).1; dsimp only at e; simp only [Complex.mul_im, Complex.ofReal_im, e]; ring
  · have e := (hz j).2 h; dsimp only at e
    simp only [Complex.mul_im, Complex.ofReal_im, e]; ring

theorem ends_rfft_column {p : ℕ} (X : Fin n → Fin p → ℂ) (j : Fin p)
    (hx : ∀ i, (X i j).im = 0) : Ends n (fun k => mul (rfft n) X k j) :=
  ends_rfft_of n (fun i => X i j) hx

/-- Columns of a filtered array after a transform back and forth. -/
theorem redo_columns {p : ℕ} (W : Fin (n / 2 + 1) → Fin p → ℂ) (hn : 0 < n)
    (h : ∀ j, Ends n (fun k => W k j)) (k : Fin (n / 2 + 1)) :
    mul (rfft n) (fun i j => Complex.ofReal (mul (irfft n) W i j).re) k = W k :=
  funext fun j => redo n (fun k => W k j) hn (h j) k

/-- Rows of a filtered array after a transform back and forth. -/
theorem redo_rows (n : ℕ) (Z : Fin m → Fin (n / 2 + 1) → ℂ) (hn : 0 < n) (h : ∀ i, Ends n (Z i))
    (i : Fin m) (l : Fin (n / 2 + 1)) :
    mul (fun i j => Complex.ofReal (mul Z (T (irfft n)) i j).re) (T (rfft n)) i l = Z i l := by
  rw [mul_T_rfft_apply]; simp only [mul_T_irfft_apply]; exact redo n (Z i) hn (h i) l

/-- A real array times an inverse transform: how filters move across sums. -/
theorem dot_undo (n : ℕ) (x : Fin n → ℝ) (z : Fin (n / 2 + 1) → ℂ) :
    ∑ i, x i * (mulVec (irfft n) z i).re =
      ∑ k : Fin (n / 2 + 1), (n : ℝ)⁻¹ * ((times n k : ℝ) *
        ((mulVec (rfft n) (fun i => (x i : ℂ)) k).re * (z k).re +
          (mulVec (rfft n) (fun i => (x i : ℂ)) k).im * (z k).im)) := by
  refine (dot_irfft n x z).trans (Finset.sum_congr rfl fun k _ => ?_)
  rw [AxiomFourier.re_conj_mul, div_eq_inv_mul, mul_assoc]; rfl

theorem undo_dot (n : ℕ) (x : Fin n → ℝ) (z : Fin (n / 2 + 1) → ℂ) :
    ∑ i, (mulVec (irfft n) z i).re * x i =
      ∑ k : Fin (n / 2 + 1), (n : ℝ)⁻¹ * ((times n k : ℝ) *
        ((mulVec (rfft n) (fun i => (x i : ℂ)) k).re * (z k).re +
          (mulVec (rfft n) (fun i => (x i : ℂ)) k).im * (z k).im)) := by
  rw [← dot_undo]; exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-- The same for each column of a matrix. -/
theorem dot_undo_columns (n : ℕ) (X : Fin n → Fin m → ℝ) (Z : Fin (n / 2 + 1) → Fin m → ℂ) :
    ∑ i, ∑ j, X i j * (mul (irfft n) Z i j).re =
      ∑ k : Fin (n / 2 + 1), ∑ j, (n : ℝ)⁻¹ * ((times n k : ℝ) *
        ((mul (rfft n) (fun i j => (X i j : ℂ)) k j).re * (Z k j).re +
          (mul (rfft n) (fun i j => (X i j : ℂ)) k j).im * (Z k j).im)) := by
  rw [Finset.sum_comm]
  exact (Finset.sum_congr rfl fun j _ =>
    dot_undo n (fun i => X i j) (fun k => Z k j)).trans Finset.sum_comm

theorem undo_dot_columns (n : ℕ) (X : Fin n → Fin m → ℝ) (Z : Fin (n / 2 + 1) → Fin m → ℂ) :
    ∑ i, ∑ j, (mul (irfft n) Z i j).re * X i j =
      ∑ k : Fin (n / 2 + 1), ∑ j, (n : ℝ)⁻¹ * ((times n k : ℝ) *
        ((mul (rfft n) (fun i j => (X i j : ℂ)) k j).re * (Z k j).re +
          (mul (rfft n) (fun i j => (X i j : ℂ)) k j).im * (Z k j).im)) := by
  rw [← dot_undo_columns]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-- Entry 0 of the transform is the sum of the entries. -/
theorem rfft_zero (n : ℕ) (hn : 0 < n / 2 + 1) (x : Fin n → ℂ) :
    mulVec (rfft n) x ⟨0, hn⟩ = ∑ i, x i := by
  simp [mulVec, rfft]

/-! Real data times an inverse transform, as one inner product per frequency: of columns,
then of rows. -/

theorem columns_dot (n : ℕ) (X : Fin n → Fin m → ℝ) (Z : Fin (n / 2 + 1) → Fin m → ℂ) :
    ∑ i, ∑ j, X i j * (mul (irfft n) Z i j).re =
      ∑ k : Fin (n / 2 + 1), (n : ℝ)⁻¹ * ((times n k : ℝ) * AxiomComplex.dot (mul (rfft n) (fun i j => (X i j : ℂ)) k) (Z k)) := by
  simp only [dot_undo_columns, AxiomComplex.dot, Finset.mul_sum]

theorem dot_columns (n : ℕ) (X : Fin n → Fin m → ℝ) (Z : Fin (n / 2 + 1) → Fin m → ℂ) :
    ∑ i, ∑ j, (mul (irfft n) Z i j).re * X i j =
      ∑ k : Fin (n / 2 + 1), (n : ℝ)⁻¹ * ((times n k : ℝ) * AxiomComplex.dot (Z k) (mul (rfft n) (fun i j => (X i j : ℂ)) k)) := by
  simp only [mul_comm (Complex.re _), columns_dot, AxiomComplex.dot_comm (Z _)]

theorem rows_dot (n : ℕ) (X : Fin m → Fin n → ℝ) (Z : Fin (n / 2 + 1) → Fin m → ℂ) :
    ∑ i, ∑ j, X i j * (mul (T Z) (T (irfft n)) i j).re =
      ∑ k : Fin (n / 2 + 1), (n : ℝ)⁻¹ * ((times n k : ℝ) * AxiomComplex.dot (mul (rfft n) (fun i j => Complex.ofReal (T X i j)) k) (Z k)) := by
  rw [← columns_dot, Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
  rw [mul_T_irfft_apply]; rfl

theorem dot_rows (n : ℕ) (X : Fin m → Fin n → ℝ) (Z : Fin (n / 2 + 1) → Fin m → ℂ) :
    ∑ i, ∑ j, (mul (T Z) (T (irfft n)) i j).re * X i j =
      ∑ k : Fin (n / 2 + 1), (n : ℝ)⁻¹ * ((times n k : ℝ) * AxiomComplex.dot (Z k) (mul (rfft n) (fun i j => Complex.ofReal (T X i j)) k)) := by
  simp only [mul_comm (Complex.re _), rows_dot, AxiomComplex.dot_comm (Z _)]

end AxiomRealFourier
