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

theorem sum_apply {R : Type} [CommRing R] (f : Fin n → R → R) (x : Fin n → R) (p : ℕ) (v : R) (h : p < n) :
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
  rw [← a, ← b, c]
  ring

theorem sum_put {R : Type} [CommRing R] (x : Fin n → R) (p : ℕ) (v : R) (h : p < n) :
    ∑ i, put x p v i = (∑ i, x i) - get x p + v := by
  simpa [AxiomLoop.get, h] using sum_apply (fun _ t => t) x p v h

theorem sum_put_mul {R : Type} [CommRing R] (x y : Fin n → R) (p : ℕ) (v : R) (h : p < n) :
    ∑ i, put x p v i * y i = (∑ i, x i * y i) - get x p * get y p + v * get y p := by
  simpa [AxiomLoop.get, h] using sum_apply (fun i t => t * y i) x p v h

theorem sum_mul_put {R : Type} [CommRing R] (x y : Fin n → R) (p : ℕ) (v : R) (h : p < n) :
    ∑ i, y i * put x p v i = (∑ i, y i * x i) - get y p * get x p + get y p * v := by
  simpa [AxiomLoop.get, h] using sum_apply (fun i t => y i * t) x p v h

theorem put_self {α : Type} (x : Fin n → α) (i : Fin n) (v : α) : put x i v i = v := by
  simp [put]

theorem get_put_eq {α : Type} [Zero α] (x : Fin n → α) (p j : ℕ) (v : α) :
    get (put x p v) j = if j = p ∧ j < n then v else get x j := by
  by_cases h : j < n
  · by_cases e : j = p
    · subst e; simp [AxiomLoop.get, put, h]
    · simp [AxiomLoop.get, put, h, e]
  · simp [AxiomLoop.get, h]

/-- A loop that replaces entry j in step j, from what that entry was before. After
k steps the first k entries are replaced and the others are as at the start. -/
theorem run_fill_to {α : Type} [Zero α] (k : ℕ) (init : Fin n → α)
    (f : ℕ → (Fin n → α) → Fin n → α) (hk : k ≤ n)
    (h : ∀ j s, j < n → get s j = get init j → f j s = put s j (get (f j init) j)) :
    AxiomLoop.run k init f =
      fun i : Fin n => if (i : ℕ) < k then get (f i init) i else init i := by
  induction k with
  | zero => simp [AxiomLoop.run_zero]
  | succ k ih =>
    have hn : k < n := by omega
    rw [AxiomLoop.run_succ, ih (by omega), h k _ hn (by simp [AxiomLoop.get, hn])]
    funext i
    rcases Nat.lt_trichotomy (i : ℕ) k with c | c | c
    · have a : (i : ℕ) ≠ k := by omega
      have b : (i : ℕ) < k + 1 := by omega
      simp [put, a, b, c]
    · simp [put, c]
    · have a : (i : ℕ) ≠ k := by omega
      have b : ¬ (i : ℕ) < k + 1 := by omega
      have d : ¬ (i : ℕ) < k := by omega
      simp [put, a, b, d]

theorem run_fill {α : Type} [Zero α] (init : Fin n → α) (f : ℕ → (Fin n → α) → Fin n → α)
    (h : ∀ j s, j < n → get s j = get init j → f j s = put s j (get (f j init) j)) :
    AxiomLoop.run n init f = fun i : Fin n => get (f i init) i := by
  rw [run_fill_to n init f le_rfl h]
  funext i; simp

/-- The same for the columns of a matrix. -/
theorem run_fill_columns {R : Type} [Zero R] {m : ℕ} (init : Fin m → Fin n → R)
    (f : ℕ → (Fin m → Fin n → R) → Fin m → Fin n → R)
    (h : ∀ j s, j < n → get (fun a b => s b a) j = get (fun a b => init b a) j →
      f j s = fun a b => put (fun a b => s b a) j (get (fun a b => f j init b a) j) b a) :
    AxiomLoop.run n init f = fun a (b : Fin n) => get (fun c d => f b init d c) b a := by
  have key : ∀ k, (fun a b => AxiomLoop.run k init f b a) =
      AxiomLoop.run k (fun a b => init b a) (fun j s a b => f j (fun c d => s d c) b a) := by
    intro k
    induction k with
    | zero => rfl
    | succ k ih => rw [AxiomLoop.run_succ, AxiomLoop.run_succ, ← ih]
  have e := key n
  rw [run_fill (fun a b => init b a) (fun j s a b => f j (fun c d => s d c) b a) (by
    intro j s hj hs
    have := h j (fun c d => s d c) hj hs
    rw [this])] at e
  funext a b
  exact congrFun (congrFun e b) a

theorem sum_upto {R : Type} [CommRing R] (f : Fin n → R) (i : Fin n) :
    ∑ k ∈ Finset.Iic i, f k = ∑ k ∈ Finset.range (i + 1), get f k := by
  symm
  refine Finset.sum_bij' (fun k hk => (⟨k, by have := Finset.mem_range.mp hk; omega⟩ : Fin n))
    (fun k _ => (k : ℕ)) ?_ ?_ ?_ ?_ ?_
  · intro k hk
    exact Finset.mem_Iic.mpr (Fin.mk_le_of_le_val (by have := Finset.mem_range.mp hk; omega))
  · intro k hk
    have : k ≤ i := Finset.mem_Iic.mp hk
    have : (k : ℕ) ≤ i := this
    exact Finset.mem_range.mpr (by omega)
  · intro k _; rfl
  · intro k _; rfl
  · intro k hk
    have : k < n := by have := Finset.mem_range.mp hk; omega
    simp [AxiomLoop.get, this]

theorem prod_upto {R : Type} [CommRing R] (f : Fin n → R) (i : Fin n) :
    ∏ k ∈ Finset.Iic i, f k = ∏ k ∈ Finset.range (i + 1), get f k := by
  symm
  refine Finset.prod_bij' (fun k hk => (⟨k, by have := Finset.mem_range.mp hk; omega⟩ : Fin n))
    (fun k _ => (k : ℕ)) ?_ ?_ ?_ ?_ ?_
  · intro k hk
    exact Finset.mem_Iic.mpr (Fin.mk_le_of_le_val (by have := Finset.mem_range.mp hk; omega))
  · intro k hk
    have : k ≤ i := Finset.mem_Iic.mp hk
    have : (k : ℕ) ≤ i := this
    exact Finset.mem_range.mpr (by omega)
  · intro k _; rfl
  · intro k _; rfl
  · intro k hk
    have : k < n := by have := Finset.mem_range.mp hk; omega
    simp [AxiomLoop.get, this]

end AxiomIndex
