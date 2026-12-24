/- Rules for computing with arrays of up to three entries, for test_random_programs.py. -/
namespace AxiomEval
theorem max_one (x : Fin 1 → ℝ) : AxiomReduce.max x = x 0 := by simp [AxiomReduce.max]
theorem min_one (x : Fin 1 → ℝ) : AxiomReduce.min x = x 0 := by simp [AxiomReduce.min]
theorem max_succ {n : ℕ} (x : Fin (n + 2) → ℝ) :
    AxiomReduce.max x = Max.max (x 0) (AxiomReduce.max fun i : Fin (n + 1) => x i.succ) := by
  apply le_antisymm
  · refine ciSup_le fun i => ?_
    refine Fin.cases (le_max_left _ _) (fun j => ?_) i
    exact le_max_of_le_right (AxiomReduce.le_max (fun i : Fin (n + 1) => x i.succ) j)
  · exact max_le (AxiomReduce.le_max x 0) (ciSup_le fun j => AxiomReduce.le_max x j.succ)
theorem min_succ {n : ℕ} (x : Fin (n + 2) → ℝ) :
    AxiomReduce.min x = Min.min (x 0) (AxiomReduce.min fun i : Fin (n + 1) => x i.succ) := by
  apply le_antisymm
  · exact le_min (AxiomReduce.min_le x 0) (le_ciInf fun j => AxiomReduce.min_le x j.succ)
  · refine le_ciInf fun i => ?_
    refine Fin.cases (min_le_left _ _) (fun j => ?_) i
    exact min_le_of_right_le (AxiomReduce.min_le (fun i : Fin (n + 1) => x i.succ) j)
theorem max_two (x : Fin 2 → ℝ) : AxiomReduce.max x = Max.max (x 0) (x 1) := by
  rw [max_succ, max_one]; rfl
theorem min_two (x : Fin 2 → ℝ) : AxiomReduce.min x = Min.min (x 0) (x 1) := by
  rw [min_succ, min_one]; rfl
theorem max_three (x : Fin 3 → ℝ) : AxiomReduce.max x = Max.max (x 0) (Max.max (x 1) (x 2)) := by
  rw [max_succ, max_two]; rfl
theorem min_three (x : Fin 3 → ℝ) : AxiomReduce.min x = Min.min (x 0) (Min.min (x 1) (x 2)) := by
  rw [min_succ, min_two]; rfl
theorem sum_upto_one (i : Fin 1) (f : Fin 1 → ℝ) : ∑ k ∈ Finset.Iic i, f k = f 0 := by
  rw [Subsingleton.elim i 0]; simp [show Finset.Iic (0 : Fin 1) = {0} from rfl]
theorem sum_upto_two (i : Fin 2) (f : Fin 2 → ℝ) :
    ∑ k ∈ Finset.Iic i, f k = f 0 + (if (i : ℕ) = 0 then 0 else f 1) := by
  have h : i = 0 ∨ i = 1 := by omega
  rcases h with rfl | rfl <;> simp [show Finset.Iic (0 : Fin 2) = {0} from rfl,
    show Finset.Iic (1 : Fin 2) = {0, 1} from rfl]
theorem sum_upto_three (i : Fin 3) (f : Fin 3 → ℝ) :
    ∑ k ∈ Finset.Iic i, f k =
      f 0 + (if (i : ℕ) = 0 then 0 else f 1) + (if (i : ℕ) = 2 then f 2 else 0) := by
  have h : i = 0 ∨ i = 1 ∨ i = 2 := by omega
  rcases h with rfl | rfl | rfl <;> simp [show Finset.Iic (0 : Fin 3) = {0} from rfl,
    show Finset.Iic (1 : Fin 3) = {0, 1} from rfl,
    show Finset.Iic (2 : Fin 3) = {0, 1, 2} from rfl, add_assoc]
theorem prod_upto_one (i : Fin 1) (f : Fin 1 → ℝ) : ∏ k ∈ Finset.Iic i, f k = f 0 := by
  rw [Subsingleton.elim i 0]; simp [show Finset.Iic (0 : Fin 1) = {0} from rfl]
theorem prod_upto_two (i : Fin 2) (f : Fin 2 → ℝ) :
    ∏ k ∈ Finset.Iic i, f k = f 0 * (if (i : ℕ) = 0 then 1 else f 1) := by
  have h : i = 0 ∨ i = 1 := by omega
  rcases h with rfl | rfl <;> simp [show Finset.Iic (0 : Fin 2) = {0} from rfl,
    show Finset.Iic (1 : Fin 2) = {0, 1} from rfl]
theorem prod_upto_three (i : Fin 3) (f : Fin 3 → ℝ) :
    ∏ k ∈ Finset.Iic i, f k =
      f 0 * (if (i : ℕ) = 0 then 1 else f 1) * (if (i : ℕ) = 2 then f 2 else 1) := by
  have h : i = 0 ∨ i = 1 ∨ i = 2 := by omega
  rcases h with rfl | rfl | rfl <;> simp [show Finset.Iic (0 : Fin 3) = {0} from rfl,
    show Finset.Iic (1 : Fin 3) = {0, 1} from rfl,
    show Finset.Iic (2 : Fin 3) = {0, 1, 2} from rfl, mul_assoc]
theorem run_one {α : Type} (a : α) (f : ℕ → α → α) : AxiomLoop.run 1 a f = f 0 a := rfl
theorem run_two {α : Type} (a : α) (f : ℕ → α → α) : AxiomLoop.run 2 a f = f 1 (f 0 a) := rfl
theorem run_three {α : Type} (a : α) (f : ℕ → α → α) :
    AxiomLoop.run 3 a f = f 2 (f 1 (f 0 a)) := rfl
end AxiomEval
