namespace AxiomMatrix

variable {m n p q : ℕ} {R : Type*}

/-- The transpose. -/
def T (A : Fin m → Fin n → R) : Fin n → Fin m → R := fun i j => A j i

theorem T_eq (A : Fin m → Fin n → R) : T A = fun i j => A j i := rfl

theorem T_apply (A : Fin m → Fin n → R) (i : Fin n) (j : Fin m) : T A i j = A j i := rfl

theorem T_T (A : Fin m → Fin n → R) : T (T A) = A := rfl

variable [CommRing R]

theorem T_zero : T (fun (_ : Fin m) (_ : Fin n) => (0 : R)) = fun _ _ => 0 := rfl

def mul (A : Fin m → Fin n → R) (B : Fin n → Fin p → R) : Fin m → Fin p → R :=
  fun i j => ∑ k : Fin n, A i k * B k j

def mulVec (A : Fin m → Fin n → R) (x : Fin n → R) : Fin m → R :=
  fun i => ∑ k : Fin n, A i k * x k

theorem T_add (A B : Fin m → Fin n → R) :
    T (fun i j => A i j + B i j) = fun i j => T A i j + T B i j := rfl

theorem T_sub (A B : Fin m → Fin n → R) :
    T (fun i j => A i j - B i j) = fun i j => T A i j - T B i j := rfl

theorem T_neg (A : Fin m → Fin n → R) : T (fun i j => -A i j) = fun i j => -T A i j := rfl

theorem T_smul (c : R) (A : Fin m → Fin n → R) :
    T (fun i j => c * A i j) = fun i j => c * T A i j := rfl

theorem T_smul_right (c : R) (A : Fin m → Fin n → R) :
    T (fun i j => A i j * c) = fun i j => T A i j * c := rfl

theorem T_mul (A : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    T (mul A B) = mul (T B) (T A) := by
  funext i j; simp only [T, mul]; exact Finset.sum_congr rfl fun k _ => mul_comm _ _

theorem mul_mul (A : Fin m → Fin n → R) (B : Fin n → Fin p → R) (C : Fin p → Fin q → R) :
    mul (mul A B) C = mul A (mul B C) := by
  funext i j
  simp only [mul, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

theorem mul_mulVec (A : Fin m → Fin n → R) (B : Fin n → Fin p → R) (x : Fin p → R) :
    mulVec (mul A B) x = mulVec A (mulVec B x) := by
  funext i
  simp only [mul, mulVec, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

theorem mul_add (A : Fin m → Fin n → R) (B C : Fin n → Fin p → R) :
    mul A (fun i j => B i j + C i j) = fun i j => mul A B i j + mul A C i j := by
  funext i j; simp only [mul, _root_.mul_add, Finset.sum_add_distrib]

theorem mul_sub (A : Fin m → Fin n → R) (B C : Fin n → Fin p → R) :
    mul A (fun i j => B i j - C i j) = fun i j => mul A B i j - mul A C i j := by
  funext i j; simp only [mul, _root_.mul_sub, Finset.sum_sub_distrib]

theorem add_mul (A B : Fin m → Fin n → R) (C : Fin n → Fin p → R) :
    mul (fun i j => A i j + B i j) C = fun i j => mul A C i j + mul B C i j := by
  funext i j; simp only [mul, _root_.add_mul, Finset.sum_add_distrib]

theorem sub_mul (A B : Fin m → Fin n → R) (C : Fin n → Fin p → R) :
    mul (fun i j => A i j - B i j) C = fun i j => mul A C i j - mul B C i j := by
  funext i j; simp only [mul, _root_.sub_mul, Finset.sum_sub_distrib]

theorem mul_neg (A : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    mul A (fun i j => -B i j) = fun i j => -mul A B i j := by
  funext i j; simp only [mul, _root_.mul_neg, Finset.sum_neg_distrib]

theorem neg_mul (A : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    mul (fun i j => -A i j) B = fun i j => -mul A B i j := by
  funext i j; simp only [mul, _root_.neg_mul, Finset.sum_neg_distrib]

theorem mul_smul (A : Fin m → Fin n → R) (c : R) (B : Fin n → Fin p → R) :
    mul A (fun i j => c * B i j) = fun i j => c * mul A B i j := by
  funext i j; simp only [mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mul_smul_right (A : Fin m → Fin n → R) (c : R) (B : Fin n → Fin p → R) :
    mul A (fun i j => B i j * c) = fun i j => c * mul A B i j := by
  funext i j; simp only [mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem smul_mul (c : R) (A : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    mul (fun i j => c * A i j) B = fun i j => c * mul A B i j := by
  funext i j; simp only [mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem smul_mul_right (c : R) (A : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    mul (fun i j => A i j * c) B = fun i j => c * mul A B i j := by
  funext i j; simp only [mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mul_zero (A : Fin m → Fin n → R) :
    mul A (fun (_ : Fin n) (_ : Fin p) => 0) = fun _ _ => 0 := by
  funext i j; simp only [mul, MulZeroClass.mul_zero, Finset.sum_const_zero]

theorem zero_mul (B : Fin n → Fin p → R) :
    mul (fun (_ : Fin m) (_ : Fin n) => 0) B = fun _ _ => 0 := by
  funext i j; simp only [mul, MulZeroClass.zero_mul, Finset.sum_const_zero]

theorem mulVec_zero (A : Fin m → Fin n → R) :
    mulVec A (fun _ => 0) = fun _ => 0 := by
  funext i; simp only [mulVec, MulZeroClass.mul_zero, Finset.sum_const_zero]

theorem mulVec_add (A : Fin m → Fin n → R) (x y : Fin n → R) :
    mulVec A (fun i => x i + y i) = fun i => mulVec A x i + mulVec A y i := by
  funext i; simp only [mulVec, _root_.mul_add, Finset.sum_add_distrib]

theorem mulVec_sub (A : Fin m → Fin n → R) (x y : Fin n → R) :
    mulVec A (fun i => x i - y i) = fun i => mulVec A x i - mulVec A y i := by
  funext i; simp only [mulVec, _root_.mul_sub, Finset.sum_sub_distrib]

theorem add_mulVec (A B : Fin m → Fin n → R) (x : Fin n → R) :
    mulVec (fun i j => A i j + B i j) x = fun i => mulVec A x i + mulVec B x i := by
  funext i; simp only [mulVec, _root_.add_mul, Finset.sum_add_distrib]

theorem sub_mulVec (A B : Fin m → Fin n → R) (x : Fin n → R) :
    mulVec (fun i j => A i j - B i j) x = fun i => mulVec A x i - mulVec B x i := by
  funext i; simp only [mulVec, _root_.sub_mul, Finset.sum_sub_distrib]

theorem mulVec_neg (A : Fin m → Fin n → R) (x : Fin n → R) :
    mulVec A (fun i => -x i) = fun i => -mulVec A x i := by
  funext i; simp only [mulVec, _root_.mul_neg, Finset.sum_neg_distrib]

theorem neg_mulVec (A : Fin m → Fin n → R) (x : Fin n → R) :
    mulVec (fun i j => -A i j) x = fun i => -mulVec A x i := by
  funext i; simp only [mulVec, _root_.neg_mul, Finset.sum_neg_distrib]

theorem mulVec_smul (A : Fin m → Fin n → R) (c : R) (x : Fin n → R) :
    mulVec A (fun i => c * x i) = fun i => c * mulVec A x i := by
  funext i; simp only [mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mulVec_smul_right (A : Fin m → Fin n → R) (c : R) (x : Fin n → R) :
    mulVec A (fun i => x i * c) = fun i => c * mulVec A x i := by
  funext i; simp only [mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem smul_mulVec (c : R) (A : Fin m → Fin n → R) (x : Fin n → R) :
    mulVec (fun i j => c * A i j) x = fun i => c * mulVec A x i := by
  funext i; simp only [mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem smul_mulVec_right (c : R) (A : Fin m → Fin n → R) (x : Fin n → R) :
    mulVec (fun i j => A i j * c) x = fun i => c * mulVec A x i := by
  funext i; simp only [mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-! Products with an entrywise product, such as P.T @ (w * (P @ x)), are linear in
the other factor. -/

theorem mulVec_mul_add (A : Fin m → Fin n → R) (w x y : Fin n → R) :
    mulVec A (fun i => w i * (x i + y i)) =
      fun i => mulVec A (fun i => w i * x i) i + mulVec A (fun i => w i * y i) i := by
  rw [← mulVec_add]; congr 1; funext i; ring

theorem mulVec_add_mul (A : Fin m → Fin n → R) (w x y : Fin n → R) :
    mulVec A (fun i => (x i + y i) * w i) =
      fun i => mulVec A (fun i => x i * w i) i + mulVec A (fun i => y i * w i) i := by
  rw [← mulVec_add]; congr 1; funext i; ring

theorem mulVec_mul_sub (A : Fin m → Fin n → R) (w x y : Fin n → R) :
    mulVec A (fun i => w i * (x i - y i)) =
      fun i => mulVec A (fun i => w i * x i) i - mulVec A (fun i => w i * y i) i := by
  rw [← mulVec_sub]; congr 1; funext i; ring

theorem mulVec_sub_mul (A : Fin m → Fin n → R) (w x y : Fin n → R) :
    mulVec A (fun i => (x i - y i) * w i) =
      fun i => mulVec A (fun i => x i * w i) i - mulVec A (fun i => y i * w i) i := by
  rw [← mulVec_sub]; congr 1; funext i; ring

theorem mulVec_mul_smul (c : R) (A : Fin m → Fin n → R) (w x : Fin n → R) :
    mulVec A (fun i => w i * (c * x i)) = fun i => c * mulVec A (fun i => w i * x i) i := by
  rw [← mulVec_smul]; congr 1; funext i; ring

theorem mulVec_smul_mul (c : R) (A : Fin m → Fin n → R) (w x : Fin n → R) :
    mulVec A (fun i => (c * x i) * w i) = fun i => c * mulVec A (fun i => x i * w i) i := by
  rw [← mulVec_smul]; congr 1; funext i; ring

/-! The same for matrices, such as ((X @ F.T) * W) @ F, one row of weights in W
for each row of X. -/

theorem mul_weight_add (A : Fin m → Fin n → R) (W X Y : Fin n → Fin p → R) :
    mul A (fun i j => W i j * (X i j + Y i j)) =
      fun i j => mul A (fun i j => W i j * X i j) i j + mul A (fun i j => W i j * Y i j) i j := by
  rw [← mul_add]; congr 1; funext i j; ring

theorem mul_add_weight (A : Fin m → Fin n → R) (W X Y : Fin n → Fin p → R) :
    mul A (fun i j => (X i j + Y i j) * W i j) =
      fun i j => mul A (fun i j => X i j * W i j) i j + mul A (fun i j => Y i j * W i j) i j := by
  rw [← mul_add]; congr 1; funext i j; ring

theorem mul_weight_sub (A : Fin m → Fin n → R) (W X Y : Fin n → Fin p → R) :
    mul A (fun i j => W i j * (X i j - Y i j)) =
      fun i j => mul A (fun i j => W i j * X i j) i j - mul A (fun i j => W i j * Y i j) i j := by
  rw [← mul_sub]; congr 1; funext i j; ring

theorem mul_sub_weight (A : Fin m → Fin n → R) (W X Y : Fin n → Fin p → R) :
    mul A (fun i j => (X i j - Y i j) * W i j) =
      fun i j => mul A (fun i j => X i j * W i j) i j - mul A (fun i j => Y i j * W i j) i j := by
  rw [← mul_sub]; congr 1; funext i j; ring

theorem mul_weight_smul (c : R) (A : Fin m → Fin n → R) (W X : Fin n → Fin p → R) :
    mul A (fun i j => W i j * (c * X i j)) = fun i j => c * mul A (fun i j => W i j * X i j) i j := by
  rw [← mul_smul]; congr 1; funext i j; ring

theorem mul_smul_weight (c : R) (A : Fin m → Fin n → R) (W X : Fin n → Fin p → R) :
    mul A (fun i j => (c * X i j) * W i j) = fun i j => c * mul A (fun i j => X i j * W i j) i j := by
  rw [← mul_smul]; congr 1; funext i j; ring

theorem weight_add_mul (W X Y : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    mul (fun i j => W i j * (X i j + Y i j)) B =
      fun i j => mul (fun i j => W i j * X i j) B i j + mul (fun i j => W i j * Y i j) B i j := by
  rw [← add_mul]; congr 1; funext i j; ring

theorem add_weight_mul (W X Y : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    mul (fun i j => (X i j + Y i j) * W i j) B =
      fun i j => mul (fun i j => X i j * W i j) B i j + mul (fun i j => Y i j * W i j) B i j := by
  rw [← add_mul]; congr 1; funext i j; ring

theorem weight_sub_mul (W X Y : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    mul (fun i j => W i j * (X i j - Y i j)) B =
      fun i j => mul (fun i j => W i j * X i j) B i j - mul (fun i j => W i j * Y i j) B i j := by
  rw [← sub_mul]; congr 1; funext i j; ring

theorem sub_weight_mul (W X Y : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    mul (fun i j => (X i j - Y i j) * W i j) B =
      fun i j => mul (fun i j => X i j * W i j) B i j - mul (fun i j => Y i j * W i j) B i j := by
  rw [← sub_mul]; congr 1; funext i j; ring

theorem weight_smul_mul (c : R) (W X : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    mul (fun i j => W i j * (c * X i j)) B = fun i j => c * mul (fun i j => W i j * X i j) B i j := by
  rw [← smul_mul]; congr 1; funext i j; ring

theorem smul_weight_mul (c : R) (W X : Fin m → Fin n → R) (B : Fin n → Fin p → R) :
    mul (fun i j => (c * X i j) * W i j) B = fun i j => c * mul (fun i j => X i j * W i j) B i j := by
  rw [← smul_mul]; congr 1; funext i j; ring

/-- Move a matrix across a dot product. -/
theorem dot_mulVec (A : Fin m → Fin n → R) (x : Fin m → R) (y : Fin n → R) :
    ∑ i : Fin m, x i * mulVec A y i = ∑ j : Fin n, mulVec (T A) x j * y j := by
  simp only [mulVec, T, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- Remove a transpose from a dot product. -/
theorem dot_T (A : Fin m → Fin n → R) (x : Fin n → R) (y : Fin m → R) :
    ∑ i : Fin n, x i * mulVec (T A) y i = ∑ j : Fin m, mulVec A x j * y j :=
  dot_mulVec (T A) x y

theorem T_dot (A : Fin m → Fin n → R) (x : Fin n → R) (y : Fin m → R) :
    ∑ i : Fin n, mulVec (T A) y i * x i = ∑ j : Fin m, mulVec A x j * y j := by
  rw [← dot_T]; exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-! Move a matrix across the sum over all entries of X * Y, away from a product with
weights: both ∑ Y * (((X @ F.T) * W) @ F) and ∑ (((Y @ F.T) * W) @ F) * X become a
sum over the entries of Y @ F.T, W and X @ F.T. -/

theorem sum_mul_weight (X : Fin m → Fin p → R) (V W : Fin m → Fin n → R)
    (B : Fin n → Fin p → R) :
    ∑ i : Fin m, ∑ j : Fin p, X i j * mul (fun i k => V i k * W i k) B i j =
      ∑ i : Fin m, ∑ k : Fin n, mul X (T B) i k * (V i k * W i k) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [mul, T, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

theorem sum_mul_weight_left (X : Fin m → Fin p → R) (A : Fin m → Fin n → R)
    (V W : Fin n → Fin p → R) :
    ∑ i : Fin m, ∑ j : Fin p, X i j * mul A (fun k j => V k j * W k j) i j =
      ∑ k : Fin n, ∑ j : Fin p, mul (T A) X k j * (V k j * W k j) := by
  simp only [mul, T, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm, Finset.sum_comm (s := (Finset.univ : Finset (Fin n)))]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

theorem sum_weight_mul (X : Fin m → Fin p → R) (V W : Fin m → Fin n → R)
    (B : Fin n → Fin p → R) :
    ∑ i : Fin m, ∑ j : Fin p, mul (fun i k => V i k * W i k) B i j * X i j =
      ∑ i : Fin m, ∑ k : Fin n, mul X (T B) i k * (V i k * W i k) := by
  rw [← sum_mul_weight]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_comm _ _

theorem sum_weight_mul_left (X : Fin m → Fin p → R) (A : Fin m → Fin n → R)
    (V W : Fin n → Fin p → R) :
    ∑ i : Fin m, ∑ j : Fin p, mul A (fun k j => V k j * W k j) i j * X i j =
      ∑ k : Fin n, ∑ j : Fin p, mul (T A) X k j * (V k j * W k j) := by
  rw [← sum_mul_weight_left]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-! The same for arrays divided by weights. -/

section
variable {K : Type*} [Field K]

theorem mulVec_add_div (A : Fin m → Fin n → K) (x y : Fin n → K) (w : Fin n → K) :
    mulVec A (fun k => (x k + y k) / w k) =
      fun i => mulVec A (fun k => x k / w k) i + mulVec A (fun k => y k / w k) i := by
  funext i
  simp only [mulVec, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mul_add_div (A : Fin m → Fin n → K) (X Y : Fin n → Fin p → K) (W : Fin n → Fin p → K) :
    mul A (fun k l => (X k l + Y k l) / W k l) =
      fun i j => mul A (fun k l => X k l / W k l) i j +
        mul A (fun k l => Y k l / W k l) i j := by
  funext i j
  simp only [mul, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem add_div_mul (B : Fin n → Fin p → K) (X Y : Fin m → Fin n → K) (W : Fin m → Fin n → K) :
    mul (fun k l => (X k l + Y k l) / W k l) B =
      fun i j => mul (fun k l => X k l / W k l) B i j +
        mul (fun k l => Y k l / W k l) B i j := by
  funext i j
  simp only [mul, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mulVec_sub_div (A : Fin m → Fin n → K) (x y : Fin n → K) (w : Fin n → K) :
    mulVec A (fun k => (x k - y k) / w k) =
      fun i => mulVec A (fun k => x k / w k) i - mulVec A (fun k => y k / w k) i := by
  funext i
  simp only [mulVec, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mul_sub_div (A : Fin m → Fin n → K) (X Y : Fin n → Fin p → K) (W : Fin n → Fin p → K) :
    mul A (fun k l => (X k l - Y k l) / W k l) =
      fun i j => mul A (fun k l => X k l / W k l) i j -
        mul A (fun k l => Y k l / W k l) i j := by
  funext i j
  simp only [mul, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem sub_div_mul (B : Fin n → Fin p → K) (X Y : Fin m → Fin n → K) (W : Fin m → Fin n → K) :
    mul (fun k l => (X k l - Y k l) / W k l) B =
      fun i j => mul (fun k l => X k l / W k l) B i j -
        mul (fun k l => Y k l / W k l) B i j := by
  funext i j
  simp only [mul, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mulVec_smul_div (A : Fin m → Fin n → K) (c : K) (x : Fin n → K) (w : Fin n → K) :
    mulVec A (fun k => (c * x k) / w k) =
      fun i => c * mulVec A (fun k => x k / w k) i := by
  funext i
  simp only [mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem mul_smul_div (A : Fin m → Fin n → K) (c : K) (X : Fin n → Fin p → K) (W : Fin n → Fin p → K) :
    mul A (fun k l => (c * X k l) / W k l) =
      fun i j => c * mul A (fun k l => X k l / W k l) i j := by
  funext i j
  simp only [mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem smul_div_mul (B : Fin n → Fin p → K) (c : K) (X : Fin m → Fin n → K) (W : Fin m → Fin n → K) :
    mul (fun k l => (c * X k l) / W k l) B =
      fun i j => c * mul (fun k l => X k l / W k l) B i j := by
  funext i j
  simp only [mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

end

/-! One inner product per row of a sum over the entries of two matrices. A matrix moves
from one of its factors to the other, so a filter with a matrix per row is symmetric or
positive if each of its matrices is. -/

def dot (x y : Fin m → R) : R := ∑ i, x i * y i

theorem dot_mul (A : Fin m → Fin n → R) (x : Fin m → R) (y : Fin n → R) :
    dot x (mulVec A y) = dot (mulVec (T A) x) y := dot_mulVec A x y

theorem dot_add (x y z : Fin m → R) : dot x (fun i => y i + z i) = dot x y + dot x z := by
  simp only [dot, _root_.mul_add, Finset.sum_add_distrib]

theorem add_dot (x y z : Fin m → R) : dot (fun i => y i + z i) x = dot y x + dot z x := by
  simp only [dot, _root_.add_mul, Finset.sum_add_distrib]

theorem dot_sub (x y z : Fin m → R) : dot x (fun i => y i - z i) = dot x y - dot x z := by
  simp only [dot, _root_.mul_sub, Finset.sum_sub_distrib]

theorem sub_dot (x y z : Fin m → R) : dot (fun i => y i - z i) x = dot y x - dot z x := by
  simp only [dot, _root_.sub_mul, Finset.sum_sub_distrib]

theorem dot_weight (x w y : Fin m → R) :
    dot x (fun i => w i * y i) = dot (fun i => w i * x i) y :=
  Finset.sum_congr rfl fun _ _ => by ring

theorem dot_weight_right (x w y : Fin m → R) :
    dot x (fun i => y i * w i) = dot (fun i => w i * x i) y :=
  Finset.sum_congr rfl fun _ _ => by ring

theorem dot_nonneg (x : Fin m → ℝ) : 0 ≤ dot x x :=
  Finset.sum_nonneg fun _ _ => mul_self_nonneg _

theorem dot_weight_nonneg (w x : Fin m → ℝ) (hw : ∀ i, 0 ≤ w i) :
    0 ≤ dot (fun i => w i * x i) x :=
  Finset.sum_nonneg fun i _ => by
    rw [mul_assoc]; exact mul_nonneg (hw i) (mul_self_nonneg _)

theorem sum_smul (c : R) (X Z : Fin m → Fin n → R) :
    ∑ i, ∑ j, X i j * (c * Z i j) = c * ∑ i, ∑ j, X i j * Z i j := by
  simp only [Finset.mul_sum, mul_left_comm]

theorem smul_sum (c : R) (X Z : Fin m → Fin n → R) :
    ∑ i, ∑ j, c * Z i j * X i j = c * ∑ i, ∑ j, Z i j * X i j := by
  simp only [Finset.mul_sum, mul_assoc]

theorem rows_dot (X Z : Fin m → Fin n → R) :
    ∑ i, ∑ j, X i j * Z i j = ∑ i, dot (X i) (Z i) := rfl

theorem rows_dot_T (X : Fin m → Fin n → R) (Z : Fin n → Fin m → R) :
    ∑ i, ∑ j, X i j * T Z i j = ∑ k, dot (T X k) (Z k) := Finset.sum_comm

theorem T_rows_dot (X : Fin m → Fin n → R) (Z : Fin n → Fin m → R) :
    ∑ i, ∑ j, T Z i j * X i j = ∑ k, dot (Z k) (T X k) := Finset.sum_comm

theorem rows_dot_mul (X : Fin m → Fin p → R) (A : Fin m → Fin n → R) (Z : Fin n → Fin p → R) :
    ∑ i, ∑ j, X i j * mul A Z i j = ∑ k, dot (mul (T A) X k) (Z k) := by
  have h := sum_mul_weight_left X A Z (fun _ _ => 1)
  simpa only [mul_one, dot] using h

theorem mul_rows_dot (X : Fin m → Fin p → R) (A : Fin m → Fin n → R) (Z : Fin n → Fin p → R) :
    ∑ i, ∑ j, mul A Z i j * X i j = ∑ k, dot (Z k) (mul (T A) X k) := by
  simp only [mul_comm (mul A Z _ _), rows_dot_mul, dot, mul_comm (Z _ _)]

theorem rows_dot_T_mul (X : Fin m → Fin p → R) (Z : Fin n → Fin m → R) (B : Fin n → Fin p → R) :
    ∑ i, ∑ j, X i j * mul (T Z) B i j = ∑ k, dot (mul B (T X) k) (Z k) := by
  have h := rows_dot_mul (T X) (T B) Z
  rw [T_T] at h; rw [← h, Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
  simp only [T, mul, mul_comm (Z _ _)]

theorem T_mul_rows_dot (X : Fin m → Fin p → R) (Z : Fin n → Fin m → R) (B : Fin n → Fin p → R) :
    ∑ i, ∑ j, mul (T Z) B i j * X i j = ∑ k, dot (Z k) (mul B (T X) k) := by
  simp only [mul_comm (mul (T Z) B _ _), rows_dot_T_mul, dot, mul_comm (Z _ _)]

/-! The identity matrix. -/

def eye : Fin n → Fin n → R := fun i j => if i = j then 1 else 0

theorem T_eye : T (eye : Fin n → Fin n → R) = eye := by
  funext i j; simp only [T, eye, eq_comm]

theorem eye_mulVec (x : Fin n → R) : mulVec eye x = x := by
  funext i; simp [mulVec, eye]

theorem eye_mul (A : Fin n → Fin p → R) : mul eye A = A := by
  funext i j; simp [mul, eye]

theorem mul_eye (A : Fin m → Fin n → R) : mul A eye = A := by
  funext i j; simp [mul, eye]

/-! An assumption about every entry of matrices as equations to rewrite with. Products are
written as `A @ (B @ x)`, so an equation of a product also says what that is. -/

theorem all_eq (A B : Fin m → Fin n → R) : (∀ i j, A i j = B i j) ↔ A = B :=
  ⟨fun h => funext fun i => funext (h i), fun h _ _ => by rw [h]⟩

theorem all_eye (A : Fin n → Fin n → R) : (∀ i j, eye i j = A i j) ↔ ∀ i j, A i j = eye i j :=
  ⟨fun h i j => (h i j).symm, fun h i j => (h i j).symm⟩

theorem all_symmetric (A : Fin n → Fin n → R) : (∀ i j, A i j = T A i j) ↔ T A = A := by
  rw [all_eq, eq_comm]

theorem all_mul (A : Fin m → Fin n → R) (B : Fin n → Fin p → R) (C : Fin m → Fin p → R) :
    (∀ i j, mul A B i j = C i j) ↔ mul A B = C ∧
      (∀ x, mulVec A (mulVec B x) = mulVec C x) ∧
      ∀ (q : ℕ) (X : Fin p → Fin q → R), mul A (mul B X) = mul C X := by
  rw [all_eq]
  exact ⟨fun h => ⟨h, fun x => by rw [← mul_mulVec, h], fun q X => by rw [← mul_mul, h]⟩,
    fun h => h.1⟩

end AxiomMatrix
