import Mathlib.LinearAlgebra.Matrix.PosDef

open Matrix

namespace AxiomProof
variable {D M K : Type} [Fintype D] [Fintype M]
  {W : Matrix D D ℝ} {P : Matrix D M ℝ} {d : Matrix D K ℝ}

theorem solve_eq [DecidableEq M] {A : Matrix M M ℝ} {b : Matrix M K ℝ} (h : IsUnit A) :
    A * (A⁻¹ * b) = b :=
  Matrix.mul_nonsing_inv_cancel_left A b ((Matrix.isUnit_iff_isUnit_det _).mp h)

theorem orthogonal {x : Matrix M K ℝ} (h : (Pᴴ * W * P) * x = Pᴴ * W * d) :
    Pᴴ * W * (d - P * x) = 0 := by
  rw [Matrix.mul_sub, ← Matrix.mul_assoc, h, sub_self]

theorem pythagoras {r v : Matrix D K ℝ} (hw : W.IsHermitian) (hv : vᴴ * W * r = 0) :
    (r + v)ᴴ * W * (r + v) = rᴴ * W * r + vᴴ * W * v := by
  have hr : rᴴ * W * v = 0 := by
    simpa only [conjTranspose_mul, conjTranspose_conjTranspose, hw.eq,
      conjTranspose_zero, Matrix.mul_assoc] using congrArg Matrix.conjTranspose hv
  rw [conjTranspose_add, Matrix.add_mul, Matrix.add_mul,
      Matrix.mul_add, Matrix.mul_add, hr, hv, add_zero, zero_add]

theorem residual_identity {x y : Matrix M K ℝ} (hw : W.IsHermitian)
    (h : Pᴴ * W * (d - P * x) = 0) :
    (d - P * y)ᴴ * W * (d - P * y) =
      (d - P * x)ᴴ * W * (d - P * x) + (P * (x - y))ᴴ * W * (P * (x - y)) := by
  let r := d - P * x
  let v := P * (x - y)
  have hv : vᴴ * W * r = 0 := by
    unfold v r
    rw [conjTranspose_mul, Matrix.mul_assoc _ Pᴴ W, Matrix.mul_assoc, h, Matrix.mul_zero]
  have split : d - P * y = r + v := by
    unfold r v
    rw [Matrix.mul_sub, ← add_sub_assoc, sub_add_cancel]
  rw [split, pythagoras hw hv]

theorem minimum [Fintype K] {x y : Matrix M K ℝ} {i : K} (hw : W.PosDef)
    (h : Pᴴ * W * (d - P * x) = 0) :
    ((d - P * x)ᴴ * W * (d - P * x)) i i ≤
    ((d - P * y)ᴴ * W * (d - P * y)) i i := by
  rw [residual_identity (y := y) hw.isHermitian h, Matrix.add_apply]
  exact le_add_of_nonneg_right (hw.posSemidef.conjTranspose_mul_mul_same (P * (x - y))).diag_nonneg

end AxiomProof
