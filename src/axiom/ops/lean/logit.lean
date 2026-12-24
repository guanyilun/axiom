namespace AxiomFn

noncomputable def logit (x : ℝ) : ℝ := Real.log (x / (1 - x))

theorem logit_eq (x : ℝ) (h0 : 0 < x) (h1 : x < 1) :
    logit x = Real.log x - Real.log (1 - x) := by
  unfold logit
  rw [Real.log_div (ne_of_gt h0)] <;> linarith

/-- The logistic function stays below one, so logit is defined on it; also
stated after `Real.exp_neg`, which the facts of exp apply first. -/
theorem sigmoid_lt_one (x : ℝ) : 1 / (1 + Real.exp (-x)) < 1 := by
  rw [div_lt_one (by positivity)]
  linarith [Real.exp_pos (-x)]

theorem sigmoid_lt_one' (x : ℝ) : 1 / (1 + (Real.exp x)⁻¹) < 1 := by
  rw [← Real.exp_neg]
  exact sigmoid_lt_one x

theorem logit_sigmoid (x : ℝ) :
    logit (1 / (1 + Real.exp (0 - x))) = x := by
  unfold logit
  simp only [zero_sub]
  have hden : 0 < 1 + Real.exp x := by positivity
  have hform : (1 / (1 + Real.exp (-x))) /
      (1 - 1 / (1 + Real.exp (-x))) = Real.exp x := by
    field_simp
    rw [Real.exp_neg]
    field_simp
    <;> ring
  rw [hform, Real.log_exp]

end AxiomFn
