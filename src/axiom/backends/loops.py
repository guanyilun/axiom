"""Prove programs with loops by induction over their steps.

A loop that adds a term or multiplies by a factor per step becomes a sum or a
product. Other loops need an invariant: a condition on the index and the
states that holds before every step. One candidate comes from the reference,
with its sums and lengths cut to the entries read so far. The caller can state
others. Lean proves every invariant, so a wrong one only fails the proof.
Loops with a condition must also stop; see ``while_loops``.
"""

from .. import ops
from ..core import (
    REAL,
    At,
    Binary,
    Constant,
    Expr,
    Length,
    Let,
    Loop,
    Matrix,
    Pointwise,
    Power,
    Unary,
    Var,
    Vector,
    While,
    named,
    rebuild,
    shape_of,
    size_names,
    walk,
)
from ..hints import NO_HINTS
from . import while_loops
from .lean import (
    SUM_ALGEBRA,
    _grind,
    _term,
    binders,
    branch_proofs,
    definitions,
    domain_tactic,
    entrywise_proofs,
    function_proofs,
    imports_for,
    index_proofs,
    loop_terms,
    matrix_proofs,
    reduction_proofs,
    state_terms,
    with_function_imports,
)

# Sums and products for loops, then sums over the entries of a vector.
_CLOSE = "simp (disch := (intros; ring1)) only [AxiomLoop.run_add, AxiomLoop.run_mul{}]"
_FORMS = _CLOSE.format(
    ", AxiomLoop.forall_lt, Finset.sum_range, Finset.prod_range, AxiomLoop.get_fin,"
    " zero_add, one_mul"
)
# One more step of a sum over the entries before k.
_STEP = _CLOSE.format(
    ", Finset.sum_range_succ, Finset.prod_range_succ, Nat.cast_add, Nat.cast_one"
)


def found(expr: Expr) -> bool:
    return any(isinstance(node, Loop | While) for node in walk(expr))


def outermost(expr: Expr, env: dict[Var, str]):
    """Loops outside other loops in evaluation order, each with the Lean terms
    of the variables in its scope. Loops that share steps occur once."""
    seen = set()

    def visit(node, env):
        if isinstance(node, Let):
            yield from visit(node.value, env)
            value = _term(node.value, env)
            yield from visit(node.body, {**env, node.var: value})
        elif isinstance(node, Loop | While):
            stop = (node.stop,) if isinstance(node, Loop) else ()
            for child in (*stop, *node.init):
                yield from visit(child, env)
            if node.states not in seen:
                seen.add(node.states)
                yield node, env
        else:
            for child in node.children:
                yield from visit(child, env)

    yield from visit(expr, env)


class _NoPrefix(Exception):
    """The expression has no version for the first entries of its vectors."""


def _entry(expr: Expr, index: Var, stop: Var) -> Expr:
    """The entry of an elementwise expression at an index."""
    if expr.sort is REAL:
        return _cut(expr, stop) if _reads(expr, stop) else expr
    if isinstance(expr, Var):
        return At(expr, index)
    product = isinstance(expr, Binary) and expr.op == "matmul"
    if product and isinstance(expr.left.sort, Matrix):
        # Row i of a product is row i of its first factor times the second.
        return Binary("matmul", _entry(expr.left, index, stop), expr.right)
    elementwise = isinstance(expr, Binary | Unary | Power | Pointwise)
    if elementwise and named(expr.sort) and not product:
        return rebuild(expr, tuple(_entry(c, index, stop) for c in expr.children))
    raise _NoPrefix


def _reads(expr: Expr, stop: Var) -> bool:
    """Whether the loop's axis occurs in the expression."""
    return stop.sort.size in size_names(node.sort for node in walk(expr))


def _cut(expr: Expr, stop: Var) -> Expr:
    """A scalar expression of the entries below stop in place of all of them."""
    size = stop.sort.size
    if not _reads(expr, stop):
        return expr
    match expr:
        case Unary(op="sum") | Binary(op="matmul"):
            j, total = Var("j", stop.sort), Var("total", REAL)
            if isinstance(expr, Unary):
                if shape_of(expr.arg.sort)[0] != size:
                    raise _NoPrefix
                entry = _entry(expr.arg, j, stop)
                entry = entry if entry.sort is REAL else Unary("sum", entry)
            else:
                if expr.left.sort != Vector(size):
                    raise _NoPrefix
                entry = Binary(
                    "mul", _entry(expr.left, j, stop), _entry(expr.right, j, stop)
                )
            step = Binary("add", total, entry)
            return Loop(j, (total,), stop, (Constant(0),), step, total)
        case Length() if expr.size == size:
            return Unary("real", stop)
        case Var() | Constant() if expr.sort is REAL:
            return expr
        case Binary() | Unary(op="neg") | Power() | Pointwise():
            if any(c.sort is not REAL for c in expr.children):
                raise _NoPrefix
            return rebuild(expr, tuple(_cut(c, stop) for c in expr.children))
    raise _NoPrefix


def _claimed(loop: Loop | While, reference: Expr):
    """The invariant that the state is the reference on the entries so far."""
    if isinstance(loop, While) or len(loop.states) != 1 or reference.sort is not REAL:
        return None
    index, state = Var("k", loop.index.sort), Var("s", REAL)
    try:
        value = _cut(while_loops.inline(reference), index)
    except _NoPrefix:
        return None
    return index, (state,), Binary("eq", state, value)


def _statement(name, loop, env, invariant, text) -> str:
    """One invariant of one loop, proved by induction."""
    index, states, condition = invariant
    stop, init, step, kind = loop_terms(loop, env)
    claim = _term(condition, {**env, index: "k", **state_terms(states, "s")}, 1)
    grind = f"(first | {_grind(ops.lemmas_for(text))})"
    return f"""have {name} := AxiomLoop.run_induct (fun (k : ℕ) (s : {kind}) => {claim})
  {stop} {init} {step}
  (by
    try dsimp only at *
    first
    | (simp [AxiomLoop.run_zero] <;> done)
    | (simp only [AxiomLoop.run_zero, Nat.cast_zero] <;> first | positivity | {grind})
    | (simp_all [AxiomLoop.run_zero] <;> done))
  (by
    intro k hk s h
    try dsimp only at *
    try {_STEP} at h ⊢
    try simp only [AxiomLoop.get_lt _ k hk] at h ⊢
    have hkn : ((k : ℝ) + 1) ≤ (({stop} : ℕ) : ℝ) := by exact_mod_cast hk
    rcases Nat.eq_zero_or_pos k with hk0 | hk0
    · subst hk0
      first
      | (simp_all <;> done)
      | (simp only [Finset.sum_range_zero, Finset.prod_range_zero, Nat.cast_zero] at * <;>
          {grind})
      | {grind}
    · have hkr : (0 : ℝ) < (k : ℝ) := by exact_mod_cast hk0
      first
      | ((try rw [h]) <;> ring1)
      | {grind}
      | ((try rw [h]) <;> field_simp <;> ring1)
      | (field_simp at h ⊢ <;> first | linarith | nlinarith | grind)
      | positivity
      | nlinarith
      | (simp_all <;> done))"""


def _indent(text, spaces):
    return "\n".join(" " * spaces + line if line else line for line in text.split("\n"))


def certificate(step, hints=NO_HINTS) -> str:
    """Total correctness of one program with loops, as in ``programs``."""
    inputs = step.source.inputs
    params, args = binders(inputs)
    env = {v: f"x{i}" for i, v in enumerate(inputs)}
    parts = [imports_for(inputs), "import Mathlib.Tactic.Ring\n"]
    for name, body in (
        ("P0", step.source.body),
        ("P1", step.target.body),
        ("G0", step.guard),
    ):
        parts.append(f"namespace {name}\n{definitions(body, inputs)}end {name}\n")
    text = "".join(parts)
    body = step.source.body
    if any(isinstance(node, While) for node in walk(body)):
        # The start of a loop can be a name for the end of an earlier one.
        body = while_loops.inline(body)
    loops = list(outermost(body, env))
    measures = _measures(loops, hints.decreases, inputs)
    if hints.invariants:
        from ..frontends.loops import invariant as state

        if len(hints.invariants) != len(loops):
            raise ValueError(
                f"the implementation has {len(loops)} loops outside other loops,"
                f" not {len(hints.invariants)}"
            )
        candidates = [
            [
                (loop, scope, state(fn, loop, inputs))
                for (loop, scope), fn in zip(loops, hints.invariants, strict=True)
                if fn is not None
            ]
        ]
    else:
        claimed = [
            (loop, scope, _claimed(loop, step.target.body)) for loop, scope in loops
        ]
        candidates = [[]]
        if len(claimed) == 1 and claimed[0][2] is not None:
            candidates.append(claimed)
    running = [(loop, scope) for loop, scope in loops if isinstance(loop, While)]
    earlier, counts = {}, {}
    # Proofs about earlier loops, which the start of a loop can use.
    before = []
    for k, (loop, _) in enumerate(running):
        before.append(earlier)
        counts[loop.states] = while_loops.bounds(loop, earlier)
        earlier = while_loops.ended(f"loop{k}", loop, earlier)
    # First with the bounds of counts, which are wrong for a start past the end.
    tries = [True, False] if any(b is not None for b in counts.values()) else [False]
    attempts = ""
    for chosen in candidates:
        stated = {loop.states: claim[1:] for loop, _, claim in chosen}
        over = [c for c in chosen if isinstance(c[0], Loop)]
        for bounded in tries:
            conditional = []
            for (loop, scope), known in zip(running, before, strict=True):
                claims = [stated[loop.states]] if loop.states in stated else []
                if bounded and counts[loop.states] is not None:
                    claims.append((loop.states, counts[loop.states]))
                conditional.append(
                    (loop, scope, claims, measures.get(loop.states), known)
                )
            attempt = _attempt(over, text, conditional)
            attempts += f"\n  | {_indent(attempt, 4).lstrip()}"
    parts.append(f"""
theorem programCorrect {params} (hg : G0.result{args}) :
    P0.defined{args} ∧ P1.defined{args} ∧ P0.result{args} = P1.result{args} := by
  unfold G0.result at hg
  unfold P0.defined P1.defined P0.result P1.result
  first{attempts}
#print axioms programCorrect
""")
    return with_function_imports("".join(parts))


def _measures(loops, decreases, inputs) -> dict:
    """The quantities the caller states, by the states of their loops."""
    from ..frontends.loops import measure

    if not decreases:
        return {}
    running = [loop for loop, _ in loops if isinstance(loop, While)]
    if len(decreases) != len(running):
        raise ValueError(
            f"the implementation has {len(running)} loops with a condition outside"
            f" other loops, not {len(decreases)}"
        )
    return {
        loop.states: measure(fn, loop, inputs)
        for loop, fn in zip(running, decreases, strict=True)
        if fn is not None
    }


def _attempt(chosen, text, conditional=()) -> str:
    """A proof that uses these invariants and these loops with a condition."""
    grind = f"(first | {_grind(ops.lemmas_for(text))})"
    names = [f"inv{i}" for i in range(len(chosen))]
    stops = [loop_terms(loop, env)[0] for loop, env, _ in chosen]
    stated = [
        _statement(name, loop, env, invariant, text)
        for name, (loop, env, invariant) in zip(names, chosen, strict=True)
    ]

    ends = [f"loop{i}" for i in range(len(conditional))]
    stated += [
        while_loops.statement(name, *parts, text)
        for name, parts in zip(ends, conditional, strict=True)
    ]

    def at(count, bound):
        """The invariants after this many steps."""
        return "".join(
            f"have e_{m} := {m} {count or stop} {bound}; "
            for m, stop in zip(names, stops, strict=True)
        )

    entries = f"(try {_FORMS} at *) <;> (try dsimp only at *)"
    closers = (
        "rfl | assumption | ring1 | (funext i; ring1)"
        " | (apply Finset.sum_congr rfl; intro i _; ring1)"
        f" | {SUM_ALGEBRA}"
        f" | ((try simp only [Pi.pow_apply] at *) <;> congr 1 <;> {SUM_ALGEBRA})"
        f" | (funext i; {SUM_ALGEBRA})"
        f" | (apply Finset.sum_congr rfl; intro i _; {SUM_ALGEBRA})"
        f"{function_proofs(text)}{branch_proofs(text)}{entrywise_proofs(text)}"
        f"{matrix_proofs(text)}{reduction_proofs(text)}{index_proofs(text)}"
        " | (apply AxiomLoop.run_congr <;> intros <;> ring1)"
        " | (funext i; apply AxiomLoop.run_congr <;> intros <;> ring1)"
        f" | (funext i; {grind}) | (simp_all <;> grind) | {grind}"
    )
    last, each = "", ""
    if names:
        final = at(None, "le_rfl")
        rewrite = ", ".join(f"e_{m}" for m in names)
        last = (
            f" | ({final}{entries} <;> first | assumption | linarith | {grind}"
            f" | (rw [{rewrite}] <;> first | rfl | ring1 | (field_simp <;> ring1)"
            f" | {SUM_ALGEBRA}) | (field_simp at * <;> linarith))"
            f" | (funext i; {at('i', 'i.isLt.le')}{entries} <;> first | assumption"
            f" | linarith | {grind})"
        )
        each = (
            f" | (intro i; {at('i', 'i.isLt.le')}{entries} <;>"
            f" first | positivity | linarith | {grind} | nlinarith)"
            f" | ({final}{entries} <;> first | positivity | linarith | {grind})"
        )
    for name in ends:
        each += (
            f" | (refine AxiomLoop.always_mono {name} (fun s h => ?_);"
            " (try dsimp only at *); first | trivial"
            f" | (intros; first | positivity | {grind} | nlinarith"
            " | (apply ne_of_gt; first | positivity | linarith | nlinarith)))"
        )
    if ends:
        # The states at the end are unknowns with the invariant and exit condition.
        last += (
            f" | linarith | {grind}"
            " | (split_ifs <;> first | linarith | grind | nlinarith)"
            f" | (field_simp <;> first | ring1 | linarith | {grind})"
            " | (field_simp at * <;> first | linarith | grind) | nlinarith"
        )
    domain = domain_tactic(ops.lemmas_for(text), text)
    defined = (
        f"((try dsimp only at *) <;> (try {_FORMS} at *) <;>"
        " (repeat' apply And.intro) <;> first | trivial | assumption"
        f"{each} | (intros; first | positivity | {grind}) | {domain})"
    )
    value = f"(first{last} | ({entries} <;> first | {closers}))"
    lines = ["try dsimp only at *", *stated]
    lines += ["try dsimp only at *"] if ends else []
    lines.append("refine ⟨?_, ?_, ?_⟩")
    lines += [f"· {defined}", f"· {defined}", f"· {value}"]
    return "\n".join(lines)
