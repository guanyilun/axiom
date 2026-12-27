namespace AxiomMatrix

variable {m n p q : ℕ} {R : Type*}

/-- The transpose. -/
def T (A : Fin m → Fin n → R) : Fin n → Fin m → R := fun i j => A j i

theorem T_eq (A : Fin m → Fin n → R) : T A = fun i j => A j i := rfl

theorem T_apply (A : Fin m → Fin n → R) (i : Fin n) (j : Fin m) : T A i j = A j i := rfl

theorem T_T (A : Fin m → Fin n → R) : T (T A) = A := rfl

variable [CommRing R]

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

end AxiomMatrix
