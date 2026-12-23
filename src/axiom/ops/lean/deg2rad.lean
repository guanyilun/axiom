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

/-- Radians to degrees. -/
noncomputable def rad2deg (x : ℝ) : ℝ :=
  x * 180 / Real.pi

theorem rad2deg_mul (x y : ℝ) : rad2deg (x * y) = rad2deg x * y := by
  unfold rad2deg; ring

theorem rad2deg_deg2rad (x : ℝ) : rad2deg (deg2rad x) = x := by
  unfold rad2deg deg2rad
  field_simp [Real.pi_ne_zero]

theorem deg2rad_rad2deg (x : ℝ) : deg2rad (rad2deg x) = x := by
  unfold rad2deg deg2rad
  field_simp [Real.pi_ne_zero]

end AxiomFn
