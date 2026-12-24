namespace AxiomIndex

open AxiomLoop (get)

variable {n : ℕ}

/-- The array with entry or row p replaced. Nothing changes if p is out of range. -/
def put {α : Type} (x : Fin n → α) (p : ℕ) (v : α) : Fin n → α :=
  fun i => if (i : ℕ) = p then v else x i

theorem get_put {α : Type} [Zero α] (x : Fin n → α) (p : ℕ) (v : α) (h : p < n) :
    get (put x p v) p = v := by simp [AxiomLoop.get, put, h]

theorem put_eq {α : Type} [Zero α] (x : Fin n → α) (p : ℕ) (v : α) (h : p < n) :
    put x p v = Function.update x ⟨p, h⟩ v := by
  funext i
  by_cases hi : i = ⟨p, h⟩
  · subst hi; simp [put]
  · have : (i : ℕ) ≠ p := fun e => hi (Fin.ext e)
    simp [put, hi, this]

theorem sum_apply (f : Fin n → ℝ → ℝ) (x : Fin n → ℝ) (p : ℕ) (v : ℝ) (h : p < n) :
    ∑ i, f i (put x p v i) = (∑ i, f i (x i)) - f ⟨p, h⟩ (x ⟨p, h⟩) + f ⟨p, h⟩ v := by
  have a := Finset.add_sum_erase Finset.univ (fun i => f i (put x p v i))
    (Finset.mem_univ ⟨p, h⟩)
  have b := Finset.add_sum_erase Finset.univ (fun i => f i (x i)) (Finset.mem_univ ⟨p, h⟩)
  have c : ∑ i ∈ Finset.univ.erase (⟨p, h⟩ : Fin n), f i (put x p v i)
      = ∑ i ∈ Finset.univ.erase (⟨p, h⟩ : Fin n), f i (x i) := by
    refine Finset.sum_congr rfl fun i hi => ?_
    have : (i : ℕ) ≠ p := fun e => Finset.ne_of_mem_erase hi (Fin.ext e)
    simp [put, this]
  have d : put x p v ⟨p, h⟩ = v := by simp [put]
  simp only [d] at a
  linarith

theorem sum_put (x : Fin n → ℝ) (p : ℕ) (v : ℝ) (h : p < n) :
    ∑ i, put x p v i = (∑ i, x i) - get x p + v := by
  simpa [AxiomLoop.get, h] using sum_apply (fun _ t => t) x p v h

theorem sum_put_mul (x y : Fin n → ℝ) (p : ℕ) (v : ℝ) (h : p < n) :
    ∑ i, put x p v i * y i = (∑ i, x i * y i) - get x p * get y p + v * get y p := by
  simpa [AxiomLoop.get, h] using sum_apply (fun i t => t * y i) x p v h

theorem sum_mul_put (x y : Fin n → ℝ) (p : ℕ) (v : ℝ) (h : p < n) :
    ∑ i, y i * put x p v i = (∑ i, y i * x i) - get y p * get x p + get y p * v := by
  simpa [AxiomLoop.get, h] using sum_apply (fun i t => y i * t) x p v h

end AxiomIndex
