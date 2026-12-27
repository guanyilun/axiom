
namespace AxiomInverse

/-! Assumptions that a product of matrices is the identity, as equations to rewrite with.
Products are written as `A @ (B @ x)`, so the equations say what that is. They also hold
for the transposes, and for the conjugate transposes `fun i j => c (T A i j)`. -/

open AxiomMatrix (T mul mulVec eye)

variable {m n : ℕ} {R : Type*} [CommRing R]

/-- For square matrices, a left inverse is a right inverse. -/
theorem comm {A B : Fin n → Fin n → R} (h : mul A B = eye) : mul B A = eye := by
  have product : ∀ X Y : Fin n → Fin n → R,
      Matrix.of (mul X Y) = Matrix.of X * Matrix.of Y := fun X Y => by
    ext i j; simp [mul, Matrix.mul_apply]
  have one : Matrix.of (eye : Fin n → Fin n → R) = 1 := by
    ext i j; simp [eye, Matrix.one_apply]
  have back : Matrix.of A * Matrix.of B = 1 := by rw [← product, h, one]
  exact Matrix.of.injective (by rw [product, one, mul_eq_one_comm.mp back])

/-- That A undoes B, in the forms in which the two occur. -/
def Undoes (A : Fin m → Fin n → R) (B : Fin n → Fin m → R) : Prop :=
  mul A B = eye ∧ (∀ x, mulVec A (mulVec B x) = x) ∧
    ∀ (q : ℕ) (X : Fin m → Fin q → R), mul A (mul B X) = X

theorem undoes {A : Fin m → Fin n → R} {B : Fin n → Fin m → R} (h : mul A B = eye) :
    Undoes A B :=
  ⟨h, fun x => by rw [← AxiomMatrix.mul_mulVec, h, AxiomMatrix.eye_mulVec],
    fun q X => by rw [← AxiomMatrix.mul_mul, h, AxiomMatrix.eye_mul]⟩

theorem transposed {A : Fin m → Fin n → R} {B : Fin n → Fin m → R} (h : mul A B = eye) :
    mul (T B) (T A) = eye := by rw [← AxiomMatrix.T_mul, h, AxiomMatrix.T_eye]

theorem mapped (c : R →+* R) {A : Fin m → Fin n → R} {B : Fin n → Fin m → R}
    (h : mul A B = eye) : mul (fun i j => c (A i j)) (fun i j => c (B i j)) = eye := by
  funext i j
  have e := congrArg c (congrFun (congrFun h i) j)
  simp only [mul, map_sum, map_mul] at e ⊢
  rw [e]; simp only [eye]; split_ifs <;> simp

/-- The equations that follow from A @ B == eye for matrices of any shape. -/
def Left (A : Fin m → Fin n → R) (B : Fin n → Fin m → R) : Prop :=
  Undoes A B ∧ Undoes (T B) (T A) ∧ ∀ c : R →+* R,
    Undoes (fun i j => c (T B i j)) (fun i j => c (T A i j))

theorem left {A : Fin m → Fin n → R} {B : Fin n → Fin m → R} (h : mul A B = eye) : Left A B :=
  ⟨undoes h, undoes (transposed h), fun c => undoes (mapped c (transposed h))⟩

theorem all_left (A : Fin m → Fin n → R) (B : Fin n → Fin m → R) :
    (∀ i j, mul A B i j = eye i j) ↔ Left A B := by
  rw [AxiomMatrix.all_eq]; exact ⟨left, fun h => h.1.1⟩

/-- The inverse of a symmetric matrix is symmetric, and that of a Hermitian one is
Hermitian: c is then the conjugate, and otherwise the identity. -/
theorem symmetric (c : R →+* R) {A B : Fin n → Fin n → R} (h : mul A B = eye)
    (hA : T A = fun i j => c (A i j)) : T B = fun i j => c (B i j) := by
  have e : mul (T B) (fun i j => c (A i j)) = eye := by rw [← hA]; exact transposed h
  rw [← AxiomMatrix.mul_eye (T B), ← mapped c h, ← AxiomMatrix.mul_mul, e,
    AxiomMatrix.eye_mul]

theorem all_square (c : R →+* R) (A B : Fin n → Fin n → R) :
    (∀ i j, mul A B i j = eye i j) ↔ (Left A B ∧ Left B A) ∧
      ((T A = A → T B = B) ∧ (T B = B → T A = A)) ∧
      ((T A = fun i j => c (A i j)) → T B = fun i j => c (B i j)) ∧
      ((T B = fun i j => c (B i j)) → T A = fun i j => c (A i j)) := by
  rw [AxiomMatrix.all_eq]
  exact ⟨fun h => ⟨⟨left h, left (comm h)⟩,
    ⟨symmetric (RingHom.id R) h, symmetric (RingHom.id R) (comm h)⟩,
    symmetric c h, symmetric c (comm h)⟩, fun h => h.1.1.1.1⟩

end AxiomInverse
