import Mathlib.LinearAlgebra.Matrix.PosDef

open Matrix

namespace AxiomProof
variable {A B G : Matrix (Fin 1) (Fin 1) ℝ}

theorem of_entry (h : A 0 0 = B 0 0) : A = B := by
  ext i j
  rw [Subsingleton.elim i 0, Subsingleton.elim j 0, h]

theorem le_of_gap (h : B = A + G) (hg : 0 ≤ G 0 0) : A 0 0 ≤ B 0 0 := by
  rw [h, Matrix.add_apply]
  exact le_add_of_nonneg_right hg

theorem gap_nonneg (h : A 0 0 ≤ B 0 0) : 0 ≤ (B - A) 0 0 :=
  sub_nonneg.mpr h

theorem gap_pos_nonneg (h : A 0 0 < B 0 0) : 0 ≤ (B - A) 0 0 :=
  gap_nonneg h.le

end AxiomProof

namespace AxiomProof
theorem diagonal_pos {D : Type} [Fintype D] [DecidableEq D] {w : D → ℝ}
    (hw : ∀ i, 0 < w i) : (Matrix.diagonal w).PosDef := by
  apply Matrix.PosDef.of_dotProduct_mulVec_pos
  · exact Matrix.isHermitian_diagonal_iff.mpr (fun i => star_trivial _)
  intro x hx
  obtain ⟨i, hi⟩ := Function.ne_iff.mp hx
  change x i ≠ 0 at hi
  simp only [dotProduct, Pi.star_apply, star_trivial, Matrix.mulVec_diagonal]
  apply Finset.sum_pos'
  · intro j _
    rw [mul_left_comm]
    exact mul_nonneg (hw j).le (mul_self_nonneg _)
  · refine ⟨i, Finset.mem_univ _, ?_⟩
    rw [mul_left_comm]
    exact mul_pos (hw i) (mul_self_pos.mpr hi)

variable {D M : Type}

def scaleRows (w : Matrix D (Fin 1) ℝ) (A : Matrix D M ℝ) : Matrix D M ℝ :=
  Matrix.of fun i j => w i 0 * A i j

def scaleCols (A : Matrix M D ℝ) (w : Matrix D (Fin 1) ℝ) : Matrix M D ℝ :=
  Matrix.of fun i j => A i j * w j 0

theorem scaleRows_eq [Fintype D] [DecidableEq D] (w : Matrix D (Fin 1) ℝ) (A : Matrix D M ℝ) :
    scaleRows w A = Matrix.diagonal (fun i => w i 0) * A := by
  ext i j
  exact (Matrix.diagonal_mul (fun i => w i 0) A i j).symm

theorem scaleCols_eq [Fintype D] [DecidableEq D] (A : Matrix M D ℝ) (w : Matrix D (Fin 1) ℝ) :
    scaleCols A w = A * Matrix.diagonal (fun i => w i 0) := by
  ext i j
  exact (Matrix.mul_diagonal (fun i => w i 0) A i j).symm

end AxiomProof

namespace AxiomProof
variable {M K : Type} [Fintype M] [Fintype K]

theorem congruence {A : Matrix M M ℝ} (h : A.PosSemidef) (P : Matrix M K ℝ) :
    (Pᴴ * A * P).PosSemidef := h.conjTranspose_mul_mul_same P

theorem injective_of_left_inverse [DecidableEq K] {G : Matrix K M ℝ} {P : Matrix M K ℝ}
    (h : G * P = 1) : Function.Injective P.mulVec := fun x y hxy => by
  simpa only [Matrix.mulVec_mulVec, h, Matrix.one_mulVec] using congrArg G.mulVec hxy

end AxiomProof
