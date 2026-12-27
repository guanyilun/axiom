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
theorem run_add {R : Type} [CommRing R] (k : ℕ) (init : R) (f : ℕ → R → R) (h : ∀ j s, f j s = s + f j 0) :
    run k init f = init + ∑ j ∈ Finset.range k, f j 0 := by
  induction k with
  | zero => simp [run_zero]
  | succ k ih => rw [run_succ, h, ih, Finset.sum_range_succ]; ring

/-- A loop that multiplies by a factor per step is a product. -/
theorem run_mul {R : Type} [CommRing R] (k : ℕ) (init : R) (f : ℕ → R → R) (h : ∀ j s, f j s = s * f j 1) :
    run k init f = init * ∏ j ∈ Finset.range k, f j 1 := by
  induction k with
  | zero => simp [run_zero]
  | succ k ih => rw [run_succ, h, ih, Finset.prod_range_succ]; ring

/-- A loop that adds a vector per step is a sum at every entry. -/
theorem run_add_vector {R : Type} [CommRing R] {n : ℕ} (k : ℕ) (init : Fin n → R) (f : ℕ → (Fin n → R) → Fin n → R)
    (h : ∀ j s i, f j s i = s i + f j (fun _ => 0) i) :
    run k init f = fun i => init i + ∑ j ∈ Finset.range k, f j (fun _ => 0) i := by
  induction k with
  | zero => simp [run_zero]
  | succ k ih => funext i; rw [run_succ, h, ih, Finset.sum_range_succ]; ring

theorem run_add_matrix {R : Type} [CommRing R] {n m : ℕ} (k : ℕ) (init : Fin n → Fin m → R)
    (f : ℕ → (Fin n → Fin m → R) → Fin n → Fin m → R)
    (h : ∀ j s i l, f j s i l = s i l + f j (fun _ _ => 0) i l) :
    run k init f = fun i l => init i l + ∑ j ∈ Finset.range k, f j (fun _ _ => 0) i l := by
  induction k with
  | zero => simp [run_zero]
  | succ k ih => funext i l; rw [run_succ, h, ih, Finset.sum_range_succ]; ring

theorem run_congr {α : Type} (k : ℕ) (a b : α) (f g : ℕ → α → α) (hab : a = b)
    (h : ∀ j < k, ∀ s, f j s = g j s) : run k a f = run k b g := by
  subst hab
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [run_succ, run_succ, ih (fun j hj => h j (by omega)), h k (by omega)]

/-- A loop that changes nothing. -/
theorem run_same {α : Type} (k : ℕ) (init : α) : run k init (fun _ s => s) = init := by
  induction k with
  | zero => rfl
  | succ k ih => rw [run_succ, ih]

/-- A loop over an array whose entries do not depend on each other. -/
theorem run_apply {ι α : Type} (k : ℕ) (init : ι → α) (f : ℕ → (ι → α) → ι → α) (i : ι)
    (a : α) (g : ℕ → α → α) (h0 : a = init i) (h : ∀ j s, g j (s i) = f j s i) :
    run k a g = run k init f i := by
  induction k with
  | zero => exact h0
  | succ k ih => rw [run_succ, run_succ, ih, h]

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

/-- The state after k steps of a loop with a condition, were it to continue. -/
def iter {α : Type} (init : α) (f : α → α) (k : ℕ) : α := run k init (fun _ s => f s)

/-- The condition fails after some number of steps. -/
def Stops {α : Type} (c : α → Prop) (init : α) (f : α → α) : Prop :=
  ∃ k, ¬ c (iter init f k)

/-- A property of every state whose condition the loop evaluates. -/
def Always {α : Type} (c : α → Prop) (init : α) (f : α → α) (p : α → Prop) : Prop :=
  ∀ k, (∀ j, j < k → c (iter init f j)) → p (iter init f k)

open Classical in
/-- The first state where the condition fails. Meaningful only if the loop stops. -/
noncomputable def final {α : Type} (c : α → Prop) (init : α) (f : α → α) : α :=
  if h : ∃ k, ¬ c (iter init f k) then iter init f (Nat.find h) else init

theorem always_induct {α : Type} (P c : α → Prop) (init : α) (f : α → α)
    (h0 : P init) (hs : ∀ s, P s → c s → P (f s)) : Always c init f P := by
  intro k
  induction k with
  | zero => intro _; exact h0
  | succ k ih =>
    intro h
    exact hs _ (ih fun j hj => h j (by omega)) (h k (by omega))

theorem always_mono {α : Type} {P c : α → Prop} {init : α} {f : α → α} {Q : α → Prop}
    (h : Always c init f P) (hq : ∀ s, P s → Q s) : Always c init f Q :=
  fun k hk => hq _ (h k hk)

theorem final_spec {α : Type} {P c : α → Prop} {init : α} {f : α → α}
    (hs : Stops c init f) (h : Always c init f P) :
    P (final c init f) ∧ ¬ c (final c init f) := by
  classical
  have hs' : ∃ k, ¬ c (iter init f k) := hs
  have e : final c init f = iter init f (Nat.find hs') := by
    simp only [final, hs', dite_true]
  rw [e]
  exact ⟨h _ fun j hj => not_not.mp (Nat.find_min hs' hj), Nat.find_spec hs'⟩

theorem final_init {α : Type} {c : α → Prop} {init : α} {f : α → α} (h : ¬ c init) :
    final c init f = init := by
  classical
  have hs' : ∃ k, ¬ c (iter init f k) := ⟨0, h⟩
  have e : Nat.find hs' = 0 := (Nat.find_eq_zero hs').mpr h
  simp only [final, hs', dite_true]
  rw [e]; rfl

/-- A quantity that is positive while the loop runs and drops by 1 or more in
every step cannot drop forever. -/
theorem stops_measure {α : Type} {P c : α → Prop} {init : α} {f : α → α} (v : α → ℝ)
    (h : Always c init f P) (hv : ∀ s, P s → c s → 0 < v s ∧ v (f s) ≤ v s - 1) :
    Stops c init f := by
  by_contra hn
  have hc : ∀ k, c (iter init f k) := fun k => not_not.mp fun hk => hn ⟨k, hk⟩
  have hp : ∀ k, P (iter init f k) := fun k => h k fun j _ => hc j
  have bound : ∀ k : ℕ, v (iter init f k) ≤ v init - k := by
    intro k
    induction k with
    | zero => simp [iter, run_zero]
    | succ k ih =>
      have := (hv _ (hp k) (hc k)).2
      have e : iter init f (k + 1) = f (iter init f k) := rfl
      rw [e]; push_cast; linarith
  obtain ⟨k, hk⟩ := exists_nat_gt (v init)
  have := (hv _ (hp k) (hc k)).1
  have := bound k
  linarith

/-- A real number that is an integer. -/
def IsInt (a : ℝ) : Prop := ∃ m : ℤ, a = m

namespace IsInt

theorem const {a : ℝ} (m : ℤ) (h : a = m) : IsInt a := ⟨m, h⟩

theorem natCast (n : ℕ) : IsInt (n : ℝ) := ⟨n, by push_cast; rfl⟩

theorem add {a b : ℝ} : IsInt a → IsInt b → IsInt (a + b) := by
  rintro ⟨m, rfl⟩ ⟨k, rfl⟩; exact ⟨m + k, by push_cast; rfl⟩

theorem sub {a b : ℝ} : IsInt a → IsInt b → IsInt (a - b) := by
  rintro ⟨m, rfl⟩ ⟨k, rfl⟩; exact ⟨m - k, by push_cast; rfl⟩

theorem mul {a b : ℝ} : IsInt a → IsInt b → IsInt (a * b) := by
  rintro ⟨m, rfl⟩ ⟨k, rfl⟩; exact ⟨m * k, by push_cast; rfl⟩

theorem neg {a : ℝ} : IsInt a → IsInt (-a) := by
  rintro ⟨m, rfl⟩; exact ⟨-m, by push_cast; rfl⟩

theorem pow {a : ℝ} {k : ℕ} : IsInt a → IsInt (a ^ k) := by
  rintro ⟨m, rfl⟩; exact ⟨m ^ k, by push_cast; rfl⟩

theorem ite {p : Prop} {_ : Decidable p} {a b : ℝ} (ha : IsInt a) (hb : IsInt b) :
    IsInt (if p then a else b) := by
  split <;> assumption

/-- Integers a < b differ by 1 or more. -/
theorem lt {a b : ℝ} : IsInt a → IsInt b → a < b → a + 1 ≤ b := by
  rintro ⟨m, rfl⟩ ⟨k, rfl⟩ h
  have : m < k := by exact_mod_cast h
  exact_mod_cast this

/-- An integer that is not at most b is b + 1 or more. -/
theorem past {a b : ℝ} (ha : IsInt a) (hb : IsInt b) (h : ¬ a ≤ b) : b + 1 ≤ a :=
  lt hb ha (not_le.mp h)

end IsInt

end AxiomLoop
