"""Prove that a loop with a condition stops, and what holds when it does.

A loop stops if some quantity is positive while the condition holds and drops
by 1 or more in every step. For a condition a < b the first candidate is b - a.
The caller can state another. States that count in whole steps are recognized,
since a count i < b that ends at i = b does so only for whole numbers. Lean
proves all of this, so a wrong hint only fails the proof.
"""

from fractions import Fraction

from .. import ops
from ..core import (
    REAL,
    Binary,
    Cond,
    Constant,
    Expr,
    Length,
    Let,
    Power,
    Tuple,
    Unary,
    Var,
    While,
    rebuild,
    substitute,
)
from .lean import _grind, _term, linear_steps, state_terms, while_terms

_INTEGER = "AxiomLoop.IsInt"


def inline(expr: Expr) -> Expr:
    if isinstance(expr, Let):
        return inline(substitute(expr.body, {expr.var: inline(expr.value)}))
    return rebuild(expr, tuple(map(inline, expr.children)))


def _integer(expr: Expr, known: dict) -> str | None:
    """A Lean proof that the value is an integer, given proofs for variables and
    for the states at the end of loops."""
    match expr:
        case Var():
            return known.get(expr)
        case While(kind="value", output=Var()):
            return known.get((expr.states, expr.output))
        case Constant() if Fraction(expr.value).denominator == 1:
            value = Fraction(expr.value).numerator
            return f"({_INTEGER}.const ({value}) (by norm_num))"
        case Length():
            return f"({_INTEGER}.natCast _)"
        case Unary(op="real"):
            return f"({_INTEGER}.natCast _)"
        case Unary(op="neg"):
            name, parts = "neg", (expr.arg,)
        case Binary(op="add" | "sub" | "mul"):
            name, parts = expr.op, (expr.left, expr.right)
        case Power(exponent=int(k)) if k >= 0:
            name, parts = "pow", (expr.base,)
        case Cond():
            name, parts = "ite", expr.children[1:]
        case _:
            return None
    proofs = [_integer(p, known) for p in parts]
    return None if None in proofs else f"({_INTEGER}.{name} {' '.join(proofs)})"


def _parts(expr: Expr, count: int) -> tuple[Expr, ...]:
    return expr.items if count > 1 and isinstance(expr, Tuple) else (expr,)


def _counts(loop: While, ended: dict) -> tuple[int, ...]:
    """Positions of the states that are integers before every step."""
    init = [inline(e) for e in loop.init]
    step = _parts(inline(loop.step), len(loop.states))
    if len(step) != len(loop.states):
        return ()
    found = {k for k, e in enumerate(init) if _integer(e, ended)}
    while True:
        known = {**ended, **{loop.states[k]: "_" for k in found}}
        kept = {k for k in found if _integer(step[k], known)}
        if kept == found:
            return tuple(sorted(found))
        found = kept


def _conjuncts(condition: Expr, proof: str):
    """The comparisons a condition implies, each with its Lean proof."""
    if isinstance(condition, Binary) and condition.op == "and":
        yield from _conjuncts(condition.left, f"{proof}.1")
        yield from _conjuncts(condition.right, f"{proof}.2")
    elif isinstance(condition, Binary) and condition.op in ("lt", "le"):
        yield condition, proof


def _whole(loop: While, known):
    """Comparisons of integers, each with the proofs that they are."""
    for part, proof in _conjuncts(inline(loop.condition), "hc"):
        sides = _integer(part.left, known), _integer(part.right, known)
        if None not in sides:
            yield part, sides, proof


def _measures(loop: While) -> list[Expr]:
    """Quantities that may bound the remaining steps, from the condition."""
    found = []
    for part, _ in _conjuncts(inline(loop.condition), ""):
        gap = Binary("sub", part.right, part.left)
        found.append(gap if part.op == "lt" else Binary("add", gap, Constant(1)))
    return found


def ended(name: str, loop: While, earlier: dict) -> dict:
    """Proofs that the counts of this loop, called name, end at integers."""
    counts = _counts(loop, earlier)
    held = _proofs(loop, counts, f"{name}_end.1")
    return {**earlier, **{(loop.states, s): proof for s, proof in held.items()}}


def _proofs(loop: While, counts, held: str) -> dict[Var, str]:
    """That the counts are integers, from a proof of the claim."""
    last = len(counts) - 1
    return {
        loop.states[k]: f"{held}.2" + ".2" * i + (".1" if i < last else "")
        for i, k in enumerate(counts)
    }


def bounds(loop: While, earlier: dict) -> Expr | None:
    """A count i < b that starts at b or below never passes b, and a count
    i <= b never passes b + 1."""
    known = {**earlier, **_proofs(loop, _counts(loop, earlier), "_")}
    result = None
    for part, _, _ in _whole(loop, known):
        last = part.right
        if part.op == "le":
            last = Binary("add", last, Constant(1))
        claim = Binary("le", part.left, last)
        result = claim if result is None else Binary("and", result, claim)
    return result


def statement(name, loop: While, env, claims, measure, earlier, text) -> str:
    """The invariant of one loop, that it stops, and what holds at its end.

    Claims are conditions on the states, each a pair of variables and condition.
    """
    condition, init, step, kind = while_terms(loop, env)
    counts = _counts(loop, earlier)

    def on_states(states, expr):
        return _term(expr, {**env, **state_terms(states, "s")}, 1)

    def at_end(expr):
        states = f"(AxiomLoop.final {condition} {init} {step})"
        return _term(expr, {**env, **state_terms(loop.states, states)}, 1)

    held = state_terms(loop.states, "s")
    stated = [on_states(states, claim) for states, claim in claims] or ["True"]
    whole = [f"{_INTEGER} {held[loop.states[k]]}" for k in counts] or ["True"]
    claim = f"({' ∧ '.join(stated)}) ∧ ({' ∧ '.join(whole)})"

    known = {**earlier, **_proofs(loop, counts, "h")}
    final = {**earlier, **_proofs(loop, counts, f"{name}_end.1")}
    parts = _parts(inline(loop.step), len(loop.states))
    start = [_integer(inline(loop.init[k]), earlier) for k in counts] or ["trivial"]
    after = [_integer(parts[k], known) for k in counts] or ["trivial"]
    gains = "".join(
        f"    have hw{k} := {_INTEGER}.lt {' '.join(sides)} {proof}\n"
        for k, (part, sides, proof) in enumerate(_whole(loop, known))
        if part.op == "lt"
    )
    ends = "".join(
        f"\nhave {name}_past{k} : ¬ {at_end(part)}"
        f" → {at_end(Binary('add', part.right, Constant(1)))} ≤ {at_end(part.left)}"
        f" := {_INTEGER}.past {' '.join(sides)}"
        for k, (part, sides, _) in enumerate(_whole(loop, final))
        if part.op == "le"
    )
    if measure is None:
        measures = [(loop.states, m) for m in _measures(loop)]
        if not measures:
            raise ValueError(
                "cannot tell from its condition that the loop stops; state a"
                " quantity that is positive while it runs and drops by 1 or more"
                " in every step, as decreases="
            )
    else:
        measures = [measure]
    grind = f"(first | {_grind(ops.lemmas_for(text))})"
    linear, products = "", ""
    if any(map(is_array, loop.states)):
        # Norms of a scaled array, then products with the next array.
        linear = """
      | ((try ring_nf at *) <;>
          (try simp only [← Finset.sum_mul, ← Finset.mul_sum] at *) <;>
          first | linarith | (field_simp <;> linarith))"""
        if steps := linear_steps(text, grind, "*"):
            products = f"\n      | {steps}"
    close = f"""first
      | trivial
      | assumption{products}
      | linarith
      | positivity
      | {grind}
      | (field_simp <;> first | ring1 | linarith | nlinarith)
      | (field_simp at * <;> first | linarith | nlinarith)
      | nlinarith
      | (split_ifs at * <;> first | linarith | nlinarith)
      | (simp_all <;> done){linear}"""
    stops = "".join(
        f"""
  | refine AxiomLoop.stops_measure (fun (s : {kind}) => {on_states(*m)}) {name} ?_
    intro s h hc
{gains}    replace h := h.1
    (try dsimp only at *) <;> (try casesm* _ ∧ _) <;>
      (repeat' apply And.intro) <;> {close}"""
        for m in measures
    )
    return f"""have {name} : AxiomLoop.Always {condition} {init} {step}
    (fun (s : {kind}) => {claim}) := by
  apply AxiomLoop.always_induct
  · show (fun (s : {kind}) => {claim}) {init}
    refine ⟨?_, {_tuple(start)}⟩
    (try dsimp only at *) <;> (try casesm* _ ∧ _) <;>
      (repeat' apply And.intro) <;> {close}
  · intro s h hc
    refine ⟨?_, {_tuple(after)}⟩
{gains}    replace h := h.1
    (try dsimp only at *) <;> (try casesm* _ ∧ _) <;>
      (repeat' apply And.intro) <;> {close}
have {name}_stops : AxiomLoop.Stops {condition} {init} {step} := by
  first{stops}
have {name}_end := AxiomLoop.final_spec {name}_stops {name}{ends}
have {name}_skip := AxiomLoop.final_init (c := {condition}) (init := {init}) (f := {step})"""


def is_array(state: Var) -> bool:
    return state.sort is not REAL


def _tuple(proofs) -> str:
    return proofs[0] if len(proofs) == 1 else f"⟨{', '.join(proofs)}⟩"
