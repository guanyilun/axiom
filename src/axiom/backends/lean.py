"""Render scalar and vector terms and their exact domains without assuming any proof goals."""

import re
from fractions import Fraction
from importlib.resources import files

from .. import ops
from ..core import (
    BOOL,
    INT,
    REAL,
    At,
    Binary,
    Cond,
    Constant,
    Entrywise,
    Expr,
    Length,
    Let,
    Loop,
    Mask,
    Pointwise,
    Power,
    Product,
    Require,
    Tuple,
    Unary,
    Var,
    Vector,
    obligations,
)

IMPORTS = "import Mathlib.Basic.Real.Basic\n"
_SYMBOLS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "eq": "=",
    "ne": "≠",
    "lt": "<",
    "le": "≤",
    "and": "∧",
    "or": "∨",
    "implies": "→",
}


_VECTOR = Vector("n")
_MASK = Mask("n")


def _sort(sort):
    if sort is REAL:
        return "ℝ"
    if sort is BOOL:
        return "Prop"
    if sort == _VECTOR:
        return "Fin n → ℝ"
    if sort == _MASK:
        return "Fin n → Prop"
    if sort is INT:
        return "ℕ"
    if isinstance(sort, Product) and all(s is REAL for s in sort.items):
        return " × ".join("ℝ" for _ in sort.items)
    raise TypeError("unsupported Lean sort")


def state_terms(states: tuple[Var, ...], name: str) -> dict[Var, str]:
    """Each state of a loop as a component of the nested pairs called name."""
    last = len(states) - 1
    return {
        s: name + ".2" * k + (".1" if k < last else "") if last else name
        for k, s in enumerate(states)
    }


def loop_terms(node: Loop, env: dict[Var, str], depth: int = 0) -> tuple[str, ...]:
    """A loop's bound, initial state, step function and state type."""
    k, s = f"k{depth}", f"s{depth}"
    inner = {**env, node.index: k, **state_terms(node.states, s)}
    stop = env[node.stop] if node.stop.sort is INT else "n"
    init = ", ".join(_term(e, env, depth) for e in node.init)
    kind = " × ".join("ℝ" for _ in node.states)
    step = _term(node.step, inner, depth + 1)
    return (
        stop,
        f"(({init}) : {kind})",
        f"(fun ({k} : ℕ) ({s} : {kind}) => {step})",
        kind,
    )


def _loop(node: Loop, env, depth) -> str:
    stop, init, step, kind = loop_terms(node, env, depth)
    k, s = f"k{depth}", f"s{depth}"
    inner = {**env, node.index: k, **state_terms(node.states, s)}
    output = _term(node.output, inner, depth + 1)

    def after(count):
        """The output of the states after this many steps."""
        return (
            f"((fun ({s} : {kind}) => {output}) (AxiomLoop.run {count} {init} {step}))"
        )

    if not node.each:
        return after(stop)
    if node.sort is BOOL:
        return f"(∀ {k} : ℕ, {k} < {stop} → {after(k)})"
    return f"(fun i : Fin n => (fun ({k} : ℕ) => {after(k)}) (i : ℕ))"


def _term(node: Expr, env: dict[Var, str], depth: int = 0) -> str:
    _sort(node.sort)

    def child(arg):
        return _term(arg, env, depth)

    def entry(arg):
        """The operand at index i; a scalar is the same at every entry."""
        term = child(arg)
        return f"(({term}) i)" if arg.sort in (_VECTOR, _MASK) else term

    match node:
        case Var():
            if node not in env:
                raise ValueError("unbound Lean variable")
            return env[node]
        case Constant():
            if node.sort is BOOL:
                return "True" if node.value else "False"
            q = Fraction(node.value)
            literal = f"({q.numerator} : ℝ)"
            return literal if q.denominator == 1 else f"({literal} / {q.denominator})"
        case Let():
            name = f"v{depth}"
            value = child(node.value)
            body = _term(node.body, {**env, node.var: name}, depth + 1)
            return f"(let {name} := {value}; {body})"
        case Require():
            # The condition belongs to the independently emitted domain.
            return child(node.value)
        case Cond():
            condition, then, orelse = map(child, node.children)
            return f"(if {condition} then {then} else {orelse})"
        case Loop():
            return _loop(node, env, depth)
        case At():
            return f"(AxiomLoop.get {child(node.arg)} {child(node.index)})"
        case Tuple():
            return f"({', '.join(map(child, node.items))})"
        case Unary(op="real"):
            return f"({child(node.arg)} : ℝ)"
        case Power():
            return f"({child(node.base)} ^ {node.exponent})"
        case Length() if node.arg.sort == _VECTOR:
            return "(n : ℝ)"
        case Length():
            return f"({node.arg.sort.length} : ℝ)"
        case Unary(op="sum"):
            return f"(∑ i : Fin n, ({child(node.arg)}) i)"
        case Unary(op="neg") if node.sort == _VECTOR:
            return f"(fun i : Fin n => -(({child(node.arg)}) i))"
        case Unary(op="neg"):
            return f"(-{child(node.arg)})"
        case Unary(op="all"):
            return f"(∀ i : Fin n, {entry(node.arg)})"
        case Unary(op="any"):
            return f"(∃ i : Fin n, {entry(node.arg)})"
        case Unary(op="not") if node.sort == _MASK:
            return f"(fun i : Fin n => ¬ {entry(node.arg)})"
        case Unary(op="not"):
            return f"(¬ {child(node.arg)})"
        case Pointwise() if node.sort is REAL:
            return ops.get(node.name).lean_text(*map(child, node.args))
        case Pointwise() if node.sort == _VECTOR:
            text = ops.get(node.name).lean_text(*map(entry, node.args))
            return f"(fun i : Fin n => {text})"
        case Entrywise():
            return f"(fun i : Fin n => {entry(node.left)} {_SYMBOLS[node.op]} {entry(node.right)})"
        case Binary() if node.sort == _VECTOR:
            return f"(fun i : Fin n => {entry(node.left)} {_SYMBOLS[node.op]} {entry(node.right)})"
        case Binary():
            return f"({child(node.left)} {_SYMBOLS[node.op]} {child(node.right)})"
        case _:
            raise TypeError(f"unsupported Lean expression: {type(node).__name__}")


def binders(parameters):
    """Use the same length and argument order in definitions and theorems."""
    symbolic = any(p.sort == _VECTOR for p in parameters)
    params = "(n : ℕ)" if symbolic else ""
    args = " n" if symbolic else ""
    for i, var in enumerate(parameters):
        params += f" (x{i} : {_sort(var.sort)})"
        args += f" x{i}"
    return params.strip(), args


def definitions(expr: Expr, parameters: tuple[Var, ...]) -> str:
    """Generate a pair of definitions for use inside a caller-owned Lean namespace."""
    if any(not isinstance(p, Var) or p.sort not in (REAL, _VECTOR) for p in parameters):
        raise TypeError("expected real scalar or vector parameters")
    env = {p: f"x{i}" for i, p in enumerate(parameters)}
    if len(env) != len(parameters):
        raise ValueError("parameters must have distinct identities")
    params, _ = binders(parameters)
    args = f" {params}" if params else ""
    domain = " ∧ ".join(_term(g, env) for g in obligations(expr)) or "True"
    value = _term(expr, env)
    sort = _sort(expr.sort)
    return (
        f"def defined{args} : Prop := {domain}\n"
        f"noncomputable def result{args} : {sort} := {value}\n"
    )


# Expand each summand into monomials, split the sums, pull constant factors
# out and count constant terms. What remains is polynomial in a few sums and
# n, so field_simp can clear denominators such as a mean's length n.
_SUM_FACTS = (
    "Finset.sum_add_distrib, Finset.sum_sub_distrib,"
    " Finset.sum_neg_distrib, ← Finset.mul_sum, ← Finset.sum_mul, Finset.sum_const,"
    " Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, smul_eq_mul"
)
SUM_ALGEBRA = (
    "(first"
    # Split the sums before normalizing: ring_nf under a sum's binder may order
    # a product inside exp differently from the same product outside a sum
    # (sum ((x - d) / e - exp ((x - d) / e)) against its split form).
    f" | ((try simp only [Pi.pow_apply] at *) <;> simp only [{_SUM_FACTS}, ← Finset.sum_div] at *"
    " <;> ring1)"
    " | ((try simp only [Pi.pow_apply] at *) <;> (try ring_nf at *)"
    f" <;> (try simp only [{_SUM_FACTS}] at *)"
    # A second normalization brings terms inside |..| and other functions to
    # the same form on both sides.
    " <;> (try field_simp) <;> (try ring_nf) <;> ring1))"
)


def _grind(lemmas) -> str:
    # A fact grind cannot index fails the whole call, so also try without them.
    return f"grind [{', '.join(lemmas)}] | grind" if lemmas else "grind"


def branch_proofs(text: str) -> str:
    """Equality alternatives that compare the branches of if separately, using
    the condition that selects each one."""
    if "if " not in text:
        return ""
    lemmas = ops.lemmas_for(text)
    return (
        " | ((try dsimp only at *); split_ifs <;> first | rfl | ring1 | linarith"
        f" | (simp_all [{', '.join(lemmas)}] <;> done) | {_grind(lemmas)})"
    )


def entrywise_proofs(text: str) -> str:
    """Equality alternatives that use conditions per entry, such as
    ∀ i, 0 < x i: compare vectors at entry i, and sums term by term."""
    if "Fin n" not in text:
        return ""
    lemmas = ops.lemmas_for(text)
    grind = _grind(lemmas)
    entry = (
        f"(first | {grind} | (simp_all [{', '.join(lemmas)}] <;> done)"
        f" | (split_ifs <;> first | rfl | ring1 | linarith | {grind}))"
    )
    return (
        " | ((try dsimp only at *); first"
        f" | (funext i; {entry})"
        " | ((try simp only [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]);"
        f" apply Finset.sum_congr rfl; intro i _; {entry})"
        # all and any as conditions of where.
        " | (split_ifs <;> first | rfl | (simp_all <;> done) | grind))"
    )


def domain_tactic(lemmas=()) -> str:
    """Definedness: unfold lets, write a * a as a square and use the facts of the
    functions involved, split conjunctions, then positivity (sums of squares,
    lengths, exp) or the guard (n ≠ 0 from 0 < n, cos x ≠ 0 from cos (-x) ≠ 0).
    A condition on every entry is checked at an arbitrary entry i."""
    facts = ", ".join(("Pi.pow_apply", "← sq", "zero_sub", *lemmas))
    return (
        f"((try simp (config := {{ zeta := true }}) only [{facts}] at *)"
        " <;> (repeat' apply And.intro)"
        " <;> first | assumption | positivity | (intro hz; linarith)"
        " | (apply div_pos <;> linarith) | (apply mul_pos <;> linarith)"
        # A sum of positive terms over Fin n is positive when 0 < n holds.
        " | (apply Finset.sum_pos (fun i _ => by positivity);"
        " exact Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp"
        " (by exact_mod_cast (by assumption : (0 : ℝ) < (n : ℝ)))))"
        " | (simp_all <;> grind) | grind"
        " | ((try dsimp only at *); intro i;"
        f" first | positivity | {_grind(lemmas)} | nlinarith))"
    )


DOMAIN = domain_tactic()


def function_proofs(text: str) -> str:
    """Equality alternatives from the facts of the registered functions in text."""
    found = ops.lemmas_for(text)
    expansions = ops.expansions_for(text)
    proofs = ""
    # The functions' identities first, then with their definitional expansions.
    stages = [found] + ([(*found, *expansions)] if expansions else [])
    for stage in stages if found or expansions else ():
        lemmas = ", ".join(("zero_sub", "neg_neg", *stage))
        for simp in (f"simp only [{lemmas}]", f"simp [{lemmas}]"):
            proofs += (
                f" | ((try simp only [Pi.pow_apply] at *) <;> {simp} at *"
                " <;> (try field_simp) <;> ring1)"
            )
        if "∑" in text:
            # Function facts first (exp (a + b) = exp a * exp b), then the sum
            # algebra pulls the constant factors out of the sums.
            proofs += (
                f" | ((try simp only [Pi.pow_apply] at *) <;> (try simp only [{lemmas}] at *)"
                f" <;> {SUM_ALGEBRA})"
            )
    # A function's own tactic must close the goal to count, so the later
    # alternatives are still tried when it only makes progress.
    return proofs + "".join(f" | (({t}) <;> done)" for t in ops.tactics_for(text))


# Modules of the tactics a generated proof calls.
TACTIC_IMPORTS = {
    "linarith": "Mathlib.Tactic.Linarith",
    "positivity": "Mathlib.Tactic.Positivity",
    "field_simp": "Mathlib.Tactic.FieldSimp",
    "ring": "Mathlib.Tactic.Ring",
}


# Modules of proofs/loops.lean.
LOOP_IMPORTS = (
    "Mathlib.Algebra.BigOperators.Fin",
    "Mathlib.Tactic.Ring",
)


def imports_for(parameters):
    imports = IMPORTS
    if any(isinstance(p, Var) and p.sort == _VECTOR for p in parameters):
        imports += "import Mathlib.Data.Fintype.Basic\n"
        imports += "import Mathlib.Data.Fintype.Card\n"
        imports += "import Mathlib.Algebra.BigOperators.Group.Finset.Basic\n"
        imports += "import Mathlib.Algebra.BigOperators.Ring.Finset\n"
        imports += "import Mathlib.Algebra.BigOperators.Field\n"
        imports += "import Mathlib.Tactic.FieldSimp\n"
        imports += "import Mathlib.Tactic.Positivity.Finset\n"
        imports += "import Mathlib.Algebra.Order.BigOperators.Group.Finset\n"
        imports += "import Mathlib.Tactic.Linarith\n"
    return imports


def with_function_imports(source: str) -> str:
    """Add the modules of the registered functions and of the tactics the source
    uses after its imports, each once, then Axiom's own definitions of the
    functions Mathlib lacks."""
    wanted = [*ops.imports_for(source)]
    wanted += [m for t, m in TACTIC_IMPORTS.items() if re.search(rf"\b{t}", source)]
    extra = "".join(
        f"import {m}\n" for m in dict.fromkeys(wanted) if f"import {m}\n" not in source
    )
    library = ops.libraries_for(source) if "namespace AxiomFn" not in source else ""
    if "AxiomLoop." in source and "namespace AxiomLoop" not in source:
        library += files("axiom").joinpath("proofs/loops.lean").read_text("utf-8")
        for module in LOOP_IMPORTS:
            if f"import {module}\n" not in source + extra:
                extra += f"import {module}\n"
    if not extra and not library:
        return source
    lines = source.splitlines(keepends=True)
    last = max(i for i, line in enumerate(lines) if line.startswith("import "))
    head, rest = "".join(lines[: last + 1]) + extra, "".join(lines[last + 1 :])
    return head + ("\n" + library if library else "") + rest


def render(expr: Expr, parameters: tuple[Var, ...]) -> str:
    """Standalone Lean source. Only use result at inputs satisfying defined."""
    body = definitions(expr, parameters)
    return with_function_imports(imports_for(parameters) + body)
