namespace AxiomFn

/-- Degrees to radians. -/
noncomputable def deg2rad (x : ℝ) : ℝ :=
  x * Real.pi / 180

theorem deg2rad_add (x y : ℝ) : deg2rad (x + y) = deg2rad x + deg2rad y := by
  unfold deg2rad; ring

theorem deg2rad_mul (x y : ℝ) : deg2rad (x * y) = deg2rad x * y := by
  unfold deg2rad; ring

theorem deg2rad_zero : deg2rad 0 = 0 := by
  unfold deg2rad; ring

theorem sin_deg2rad_add_360 (x : ℝ) : Real.sin (deg2rad (x + 360)) = Real.sin (deg2rad x) := by
  unfold deg2rad
  rw [show (x + 360) * Real.pi / 180 = x * Real.pi / 180 + 2 * Real.pi by ring]
  exact Real.sin_add_two_pi _

theorem cos_deg2rad_add_360 (x : ℝ) : Real.cos (deg2rad (x + 360)) = Real.cos (deg2rad x) := by
  unfold deg2rad
  rw [show (x + 360) * Real.pi / 180 = x * Real.pi / 180 + 2 * Real.pi by ring]
  exact Real.cos_add_two_pi _

end AxiomFn
