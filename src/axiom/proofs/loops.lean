namespace AxiomLoop

/-- The state after k steps. -/
def run {α : Type} (k : ℕ) (init : α) (f : ℕ → α → α) : α :=
  Nat.rec init (fun j s => f j s) k

/-- Entry k of a vector or row k of a matrix, for k below its length. -/
def get {α : Type} [Zero α] {n : ℕ} (x : Fin n → α) (k : ℕ) : α :=
  if h : k < n then x ⟨k, h⟩ else 0

theorem run_zero {α : Type} (init : α) (f : ℕ → α → α) : run 0 init f = init := rfl

theorem run_succ {α : Type} (k : ℕ) (init : α) (f : ℕ → α → α) :
    run (k + 1) init f = f k (run k init f) := rfl

theorem get_fin {α : Type} [Zero α] {n : ℕ} (x : Fin n → α) (i : Fin n) : get x i = x i := by simp [get]

theorem get_lt {α : Type} [Zero α] {n : ℕ} (x : Fin n → α) (k : ℕ) (h : k < n) :
    get x k = x ⟨k, h⟩ := by
  simp [get, h]

/-- A loop that adds a term per step is a sum. -/
theorem run_add (k : ℕ) (init : ℝ) (f : ℕ → ℝ → ℝ) (h : ∀ j s, f j s = s + f j 0) :
    run k init f = init + ∑ j ∈ Finset.range k, f j 0 := by
  induction k with
  | zero => simp [run_zero]
  | succ k ih => rw [run_succ, h, ih, Finset.sum_range_succ]; ring

/-- A loop that multiplies by a factor per step is a product. -/
theorem run_mul (k : ℕ) (init : ℝ) (f : ℕ → ℝ → ℝ) (h : ∀ j s, f j s = s * f j 1) :
    run k init f = init * ∏ j ∈ Finset.range k, f j 1 := by
  induction k with
  | zero => simp [run_zero]
  | succ k ih => rw [run_succ, h, ih, Finset.prod_range_succ]; ring

theorem run_congr {α : Type} (k : ℕ) (a b : α) (f g : ℕ → α → α) (hab : a = b)
    (h : ∀ j < k, ∀ s, f j s = g j s) : run k a f = run k b g := by
  subst hab
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [run_succ, run_succ, ih (fun j hj => h j (by omega)), h k (by omega)]

/-- An invariant that holds first and survives every step always holds. -/
theorem run_induct {α : Type} (P : ℕ → α → Prop) (m : ℕ) (init : α) (f : ℕ → α → α)
    (h0 : P 0 init) (hs : ∀ k, k < m → ∀ s, P k s → P (k + 1) (f k s)) :
    ∀ k, k ≤ m → P k (run k init f) := by
  intro k
  induction k with
  | zero => intro _; exact h0
  | succ k ih => intro hk; exact hs k hk _ (ih (by omega))

theorem forall_lt {n : ℕ} (p : ℕ → Prop) : (∀ k, k < n → p k) ↔ ∀ i : Fin n, p i :=
  ⟨fun h i => h i i.isLt, fun h k hk => h ⟨k, hk⟩⟩

end AxiomLoop
