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

end AxiomComplex
