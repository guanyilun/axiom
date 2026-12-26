namespace AxiomMatrix

variable {m n p q : ℕ}

def mul (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℝ) : Fin m → Fin p → ℝ :=
  fun i j => ∑ k : Fin n, A i k * B k j

def mulVec (A : Fin m → Fin n → ℝ) (x : Fin n → ℝ) : Fin m → ℝ :=
  fun i => ∑ k : Fin n, A i k * x k

/-- The transpose. -/
def T (A : Fin m → Fin n → ℝ) : Fin n → Fin m → ℝ := fun i j => A j i

theorem T_eq (A : Fin m → Fin n → ℝ) : T A = fun i j => A j i := rfl

theorem T_apply (A : Fin m → Fin n → ℝ) (i : Fin n) (j : Fin m) : T A i j = A j i := rfl

theorem T_T (A : Fin m → Fin n → ℝ) : T (T A) = A := rfl

theorem T_add (A B : Fin m → Fin n → ℝ) :
    T (fun i j => A i j + B i j) = fun i j => T A i j + T B i j := rfl

theorem T_sub (A B : Fin m → Fin n → ℝ) :
    T (fun i j => A i j - B i j) = fun i j => T A i j - T B i j := rfl

theorem T_neg (A : Fin m → Fin n → ℝ) : T (fun i j => -A i j) = fun i j => -T A i j := rfl

theorem T_smul (c : ℝ) (A : Fin m → Fin n → ℝ) :
    T (fun i j => c * A i j) = fun i j => c * T A i j := rfl

theorem T_smul_right (c : ℝ) (A : Fin m → Fin n → ℝ) :
    T (fun i j => A i j * c) = fun i j => T A i j * c := rfl

theorem T_mul (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℝ) :
    T (mul A B) = mul (T B) (T A) := by
  funext i j; simp only [T, mul]; exact Finset.sum_congr rfl fun k _ => mul_comm _ _

theorem mul_mul (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℝ) (C : Fin p → Fin q → ℝ) :
    mul (mul A B) C = mul A (mul B C) := by
  funext i j
  simp only [mul, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

theorem mul_mulVec (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℝ) (x : Fin p → ℝ) :
    mulVec (mul A B) x = mulVec A (mulVec B x) := by
  funext i
  simp only [mul, mulVec, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

theorem mul_add (A : Fin m → Fin n → ℝ) (B C : Fin n → Fin p → ℝ) :
    mul A (fun i j => B i j + C i j) = fun i j => mul A B i j + mul A C i j := by
  funext i j; simp only [mul, _root_.mul_add, Finset.sum_add_distrib]

theorem mul_sub (A : Fin m → Fin n → ℝ) (B C : Fin n → Fin p → ℝ) :
    mul A (fun i j => B i j - C i j) = fun i j => mul A B i j - mul A C i j := by
  funext i j; simp only [mul, _root_.mul_sub, Finset.sum_sub_distrib]

theorem add_mul (A B : Fin m → Fin n → ℝ) (C : Fin n → Fin p → ℝ) :
    mul (fun i j => A i j + B i j) C = fun i j => mul A C i j + mul B C i j := by
  funext i j; simp only [mul, _root_.add_mul, Finset.sum_add_distrib]

theorem sub_mul (A B : Fin m → Fin n → ℝ) (C : Fin n → Fin p → ℝ) :
    mul (fun i j => A i j - B i j) C = fun i j => mul A C i j - mul B C i j := by
  funext i j; simp only [mul, _root_.sub_mul, Finset.sum_sub_distrib]

theorem mul_neg (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℝ) :
    mul A (fun i j => -B i j) = fun i j => -mul A B i j := by
  funext i j; simp only [mul, _root_.mul_neg, Finset.sum_neg_distrib]

theorem neg_mul (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℝ) :
    mul (fun i j => -A i j) B = fun i j => -mul A B i j := by
  funext i j; simp only [mul, _root_.neg_mul, Finset.sum_neg_distrib]

theorem mul_smul (A : Fin m → Fin n → ℝ) (c : ℝ) (B : Fin n → Fin p → ℝ) :
    mul A (fun i j => c * B i j) = fun i j => c * mul A B i j := by
  funext i j; simp only [mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mul_smul_right (A : Fin m → Fin n → ℝ) (c : ℝ) (B : Fin n → Fin p → ℝ) :
    mul A (fun i j => B i j * c) = fun i j => c * mul A B i j := by
  funext i j; simp only [mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem smul_mul (c : ℝ) (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℝ) :
    mul (fun i j => c * A i j) B = fun i j => c * mul A B i j := by
  funext i j; simp only [mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem smul_mul_right (c : ℝ) (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℝ) :
    mul (fun i j => A i j * c) B = fun i j => c * mul A B i j := by
  funext i j; simp only [mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mulVec_zero (A : Fin m → Fin n → ℝ) :
    mulVec A (fun _ => 0) = fun _ => 0 := by
  funext i; simp only [mulVec, MulZeroClass.mul_zero, Finset.sum_const_zero]

theorem mulVec_add (A : Fin m → Fin n → ℝ) (x y : Fin n → ℝ) :
    mulVec A (fun i => x i + y i) = fun i => mulVec A x i + mulVec A y i := by
  funext i; simp only [mulVec, _root_.mul_add, Finset.sum_add_distrib]

theorem mulVec_sub (A : Fin m → Fin n → ℝ) (x y : Fin n → ℝ) :
    mulVec A (fun i => x i - y i) = fun i => mulVec A x i - mulVec A y i := by
  funext i; simp only [mulVec, _root_.mul_sub, Finset.sum_sub_distrib]

theorem add_mulVec (A B : Fin m → Fin n → ℝ) (x : Fin n → ℝ) :
    mulVec (fun i j => A i j + B i j) x = fun i => mulVec A x i + mulVec B x i := by
  funext i; simp only [mulVec, _root_.add_mul, Finset.sum_add_distrib]

theorem sub_mulVec (A B : Fin m → Fin n → ℝ) (x : Fin n → ℝ) :
    mulVec (fun i j => A i j - B i j) x = fun i => mulVec A x i - mulVec B x i := by
  funext i; simp only [mulVec, _root_.sub_mul, Finset.sum_sub_distrib]

theorem mulVec_neg (A : Fin m → Fin n → ℝ) (x : Fin n → ℝ) :
    mulVec A (fun i => -x i) = fun i => -mulVec A x i := by
  funext i; simp only [mulVec, _root_.mul_neg, Finset.sum_neg_distrib]

theorem neg_mulVec (A : Fin m → Fin n → ℝ) (x : Fin n → ℝ) :
    mulVec (fun i j => -A i j) x = fun i => -mulVec A x i := by
  funext i; simp only [mulVec, _root_.neg_mul, Finset.sum_neg_distrib]

theorem mulVec_smul (A : Fin m → Fin n → ℝ) (c : ℝ) (x : Fin n → ℝ) :
    mulVec A (fun i => c * x i) = fun i => c * mulVec A x i := by
  funext i; simp only [mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mulVec_smul_right (A : Fin m → Fin n → ℝ) (c : ℝ) (x : Fin n → ℝ) :
    mulVec A (fun i => x i * c) = fun i => c * mulVec A x i := by
  funext i; simp only [mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem smul_mulVec (c : ℝ) (A : Fin m → Fin n → ℝ) (x : Fin n → ℝ) :
    mulVec (fun i j => c * A i j) x = fun i => c * mulVec A x i := by
  funext i; simp only [mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem smul_mulVec_right (c : ℝ) (A : Fin m → Fin n → ℝ) (x : Fin n → ℝ) :
    mulVec (fun i j => A i j * c) x = fun i => c * mulVec A x i := by
  funext i; simp only [mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-! Products with an entrywise product, such as P.T @ (w * (P @ x)), are linear in
the other factor. -/

theorem mulVec_mul_zero (A : Fin m → Fin n → ℝ) (w : Fin n → ℝ) :
    mulVec A (fun i => w i * 0) = fun _ => 0 := by
  funext i; simp [mulVec]

theorem mulVec_zero_mul (A : Fin m → Fin n → ℝ) (w : Fin n → ℝ) :
    mulVec A (fun i => 0 * w i) = fun _ => 0 := by
  funext i; simp [mulVec]

theorem mulVec_mul_add (A : Fin m → Fin n → ℝ) (w x y : Fin n → ℝ) :
    mulVec A (fun i => w i * (x i + y i)) =
      fun i => mulVec A (fun i => w i * x i) i + mulVec A (fun i => w i * y i) i := by
  rw [← mulVec_add]; congr 1; funext i; ring

theorem mulVec_add_mul (A : Fin m → Fin n → ℝ) (w x y : Fin n → ℝ) :
    mulVec A (fun i => (x i + y i) * w i) =
      fun i => mulVec A (fun i => x i * w i) i + mulVec A (fun i => y i * w i) i := by
  rw [← mulVec_add]; congr 1; funext i; ring

theorem mulVec_mul_sub (A : Fin m → Fin n → ℝ) (w x y : Fin n → ℝ) :
    mulVec A (fun i => w i * (x i - y i)) =
      fun i => mulVec A (fun i => w i * x i) i - mulVec A (fun i => w i * y i) i := by
  rw [← mulVec_sub]; congr 1; funext i; ring

theorem mulVec_sub_mul (A : Fin m → Fin n → ℝ) (w x y : Fin n → ℝ) :
    mulVec A (fun i => (x i - y i) * w i) =
      fun i => mulVec A (fun i => x i * w i) i - mulVec A (fun i => y i * w i) i := by
  rw [← mulVec_sub]; congr 1; funext i; ring

theorem mulVec_mul_smul (c : ℝ) (A : Fin m → Fin n → ℝ) (w x : Fin n → ℝ) :
    mulVec A (fun i => w i * (c * x i)) = fun i => c * mulVec A (fun i => w i * x i) i := by
  rw [← mulVec_smul]; congr 1; funext i; ring

theorem mulVec_smul_mul (c : ℝ) (A : Fin m → Fin n → ℝ) (w x : Fin n → ℝ) :
    mulVec A (fun i => (c * x i) * w i) = fun i => c * mulVec A (fun i => x i * w i) i := by
  rw [← mulVec_smul]; congr 1; funext i; ring

/-- Move a matrix across a dot product. -/
theorem dot_mulVec (A : Fin m → Fin n → ℝ) (x : Fin m → ℝ) (y : Fin n → ℝ) :
    ∑ i : Fin m, x i * mulVec A y i = ∑ j : Fin n, mulVec (T A) x j * y j := by
  simp only [mulVec, T, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- Remove a transpose from a dot product. -/
theorem dot_T (A : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (y : Fin m → ℝ) :
    ∑ i : Fin n, x i * mulVec (T A) y i = ∑ j : Fin m, mulVec A x j * y j :=
  dot_mulVec (T A) x y

theorem T_dot (A : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (y : Fin m → ℝ) :
    ∑ i : Fin n, mulVec (T A) y i * x i = ∑ j : Fin m, mulVec A x j * y j := by
  rw [← dot_T]; exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

end AxiomMatrix
