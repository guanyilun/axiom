import Mathlib.LinearAlgebra.Matrix.PosDef

namespace TransformLaws
open Matrix

/-- A synthesis operator with orthonormal columns recovers every coefficient. -/
theorem recover {m n : ℕ} (S : Matrix (Fin m) (Fin n) ℝ)
    (c : Matrix (Fin n) (Fin 1) ℝ) (h : Sᴴ * S = 1) :
    Sᴴ * (S * c) = c := by
  rw [← Matrix.mul_assoc, h, Matrix.one_mul]

/-- Removing the components along orthonormal rows leaves no residual component. -/
theorem project_out {m n : ℕ} (d : Matrix (Fin n) (Fin 1) ℝ)
    (V : Matrix (Fin m) (Fin n) ℝ) (h : V * Vᴴ = 1) :
    V * (d - Vᴴ * (V * d)) = 0 := by
  rw [Matrix.mul_sub, ← Matrix.mul_assoc V Vᴴ, h, Matrix.one_mul, sub_self]

end TransformLaws
