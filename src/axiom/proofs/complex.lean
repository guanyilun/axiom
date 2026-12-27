namespace AxiomComplex

/-! Conversions to complex numbers and conjugates of products of matrices are products of
converted and conjugate matrices. Real and imaginary parts of a product with a real matrix
are products of that matrix with the parts. -/

open AxiomMatrix (T mul mulVec)

variable {m n p : ℕ}

theorem T_ofReal (A : Fin m → Fin n → ℝ) :
    T (fun i j => Complex.ofReal (A i j)) = fun i j => Complex.ofReal (T A i j) := rfl

theorem T_conj (A : Fin m → Fin n → ℂ) :
    T (fun i j => starRingEnd ℂ (A i j)) = fun i j => starRingEnd ℂ (T A i j) := rfl

theorem T_re (A : Fin m → Fin n → ℂ) :
    T (fun i j => Complex.re (A i j)) = fun i j => Complex.re (T A i j) := rfl

theorem T_im (A : Fin m → Fin n → ℂ) :
    T (fun i j => Complex.im (A i j)) = fun i j => Complex.im (T A i j) := rfl

theorem ofReal_mulVec (A : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (i : Fin m) :
    Complex.ofReal (mulVec A x i) =
      mulVec (fun i j => Complex.ofReal (A i j)) (fun j => Complex.ofReal (x j)) i := by
  simp [mulVec]

theorem ofReal_mul (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℝ) (i : Fin m) (j : Fin p) :
    Complex.ofReal (mul A B i j) =
      mul (fun i j => Complex.ofReal (A i j)) (fun i j => Complex.ofReal (B i j)) i j := by
  simp [mul]

theorem conj_mulVec (A : Fin m → Fin n → ℂ) (x : Fin n → ℂ) (i : Fin m) :
    starRingEnd ℂ (mulVec A x i) =
      mulVec (fun i j => starRingEnd ℂ (A i j)) (fun j => starRingEnd ℂ (x j)) i := by
  simp [mulVec]

theorem conj_mul (A : Fin m → Fin n → ℂ) (B : Fin n → Fin p → ℂ) (i : Fin m) (j : Fin p) :
    starRingEnd ℂ (mul A B i j) =
      mul (fun i j => starRingEnd ℂ (A i j)) (fun i j => starRingEnd ℂ (B i j)) i j := by
  simp [mul]

theorem re_mulVec (A : Fin m → Fin n → ℝ) (x : Fin n → ℂ) (i : Fin m) :
    Complex.re (mulVec (fun i j => Complex.ofReal (A i j)) x i) =
      mulVec A (fun j => Complex.re (x j)) i := by
  simp [mulVec]

theorem im_mulVec (A : Fin m → Fin n → ℝ) (x : Fin n → ℂ) (i : Fin m) :
    Complex.im (mulVec (fun i j => Complex.ofReal (A i j)) x i) =
      mulVec A (fun j => Complex.im (x j)) i := by
  simp [mulVec]

theorem re_mul (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℂ) (i : Fin m) (j : Fin p) :
    Complex.re (mul (fun i j => Complex.ofReal (A i j)) B i j) =
      mul A (fun i j => Complex.re (B i j)) i j := by
  simp [mul]

theorem im_mul (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℂ) (i : Fin m) (j : Fin p) :
    Complex.im (mul (fun i j => Complex.ofReal (A i j)) B i j) =
      mul A (fun i j => Complex.im (B i j)) i j := by
  simp [mul]

/-! The real part of the inner product of two complex vectors. A matrix moves across it
as its conjugate transpose. -/

def dot (x y : Fin m → ℂ) : ℝ := ∑ i, ((x i).re * (y i).re + (x i).im * (y i).im)

theorem dot_eq (x y : Fin m → ℂ) : dot x y = (∑ i, starRingEnd ℂ (x i) * y i).re := by
  simp [dot, Complex.mul_re]

theorem dot_comm (x y : Fin m → ℂ) : dot x y = dot y x :=
  Finset.sum_congr rfl fun _ _ => by ring

theorem dot_mul (A : Fin m → Fin n → ℂ) (x : Fin m → ℂ) (y : Fin n → ℂ) :
    dot x (mulVec A y) = dot (mulVec (fun i j => starRingEnd ℂ (T A i j)) x) y := by
  rw [dot_eq, dot_eq, AxiomMatrix.dot_mulVec]
  congr 1; refine Finset.sum_congr rfl fun i _ => ?_
  rw [conj_mulVec]; simp only [Complex.conj_conj]

theorem dot_add (x y z : Fin m → ℂ) : dot x (fun i => y i + z i) = dot x y + dot x z := by
  simp only [dot, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by simp only [Complex.add_re, Complex.add_im]; ring

theorem add_dot (x y z : Fin m → ℂ) : dot (fun i => y i + z i) x = dot y x + dot z x := by
  simp only [dot_comm _ x, dot_add]

theorem dot_sub (x y z : Fin m → ℂ) : dot x (fun i => y i - z i) = dot x y - dot x z := by
  simp only [dot, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun _ _ => by simp only [Complex.sub_re, Complex.sub_im]; ring

theorem sub_dot (x y z : Fin m → ℂ) : dot (fun i => y i - z i) x = dot y x - dot z x := by
  simp only [dot_comm _ x, dot_sub]

theorem dot_weight (x : Fin m → ℂ) (w : Fin m → ℂ) (y : Fin m → ℂ) :
    dot x (fun i => w i * y i) = dot (fun i => starRingEnd ℂ (w i) * x i) y :=
  Finset.sum_congr rfl fun _ _ => by
    simp only [Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im]; ring

theorem dot_weight_right (x : Fin m → ℂ) (w : Fin m → ℂ) (y : Fin m → ℂ) :
    dot x (fun i => y i * w i) = dot (fun i => starRingEnd ℂ (w i) * x i) y := by
  simp only [mul_comm (y _), dot_weight]

theorem dot_nonneg (x : Fin m → ℂ) : 0 ≤ dot x x :=
  Finset.sum_nonneg fun _ _ => add_nonneg (mul_self_nonneg _) (mul_self_nonneg _)

theorem dot_weight_nonneg (w : Fin m → ℝ) (x : Fin m → ℂ) (hw : ∀ i, 0 ≤ w i) :
    0 ≤ dot (fun i => Complex.ofReal (w i) * x i) x :=
  Finset.sum_nonneg fun i _ => by
    simp only [Complex.re_ofReal_mul, Complex.im_ofReal_mul, mul_assoc, ← mul_add]
    exact mul_nonneg (hw i) (add_nonneg (mul_self_nonneg _) (mul_self_nonneg _))

end AxiomComplex
