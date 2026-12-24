"""Render scalar and vector terms and their exact domains without assuming any proof goals."""

import re
from fractions import Fraction
from importlib.resources import files

from .. import ops
from ..core import (
    BOOL,
    REAL,
    At,
    Below,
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
    Transpose,
    Tuple,
    Unary,
    Var,
    Vector,
    While,
    named,
    obligations,
    shape_of,
    size_names,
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


def size_text(size: int | str) -> str:
    """A size as Lean text. Other names than n cannot clash with n_..."""
    return size if size == "n" else f"n_{size}" if isinstance(size, str) else str(size)


def _is_array(sort) -> bool:
    return named(sort) or (
        isinstance(sort, Mask) and all(isinstance(d, str) for d in shape_of(sort))
    )


def _sort(sort):
    if sort is REAL:
        return "ℝ"
    if sort is BOOL:
        return "Prop"
    if _is_array(sort):
        axes = " → ".join(f"Fin {size_text(d)}" for d in shape_of(sort))
        return f"{axes} → {'Prop' if isinstance(sort, Mask) else 'ℝ'}"
    if isinstance(sort, Below):
        return "ℕ"
    if isinstance(sort, Product) and all(s is REAL for s in sort.items):
        return " × ".join("ℝ" for _ in sort.items)
    raise TypeError("unsupported Lean sort")


def _bound(sort) -> list[str]:
    """A variable per axis of an array, with its range."""
    axes = zip("ij", shape_of(sort), strict=False)
    return [f"{i} : Fin {size_text(d)}" for i, d in axes]


def _entries(sort, body: str) -> str:
    """The array whose entry at i, or at i and j, is body."""
    bound = _bound(sort)
    if len(bound) == 1:
        return f"(fun {bound[0]} => {body})"
    return f"(fun {' '.join(f'({b})' for b in bound)} => {body})"


def _over(symbol: str, sort, body: str) -> str:
    """A sum or quantifier over every entry."""
    return f"({' '.join(f'{symbol} {b},' for b in _bound(sort))} {body})"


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
    stop = env[node.stop] if isinstance(node.stop, Var) else size_text(node.stop.size)
    init = ", ".join(_term(e, env, depth) for e in node.init)
    kind = " × ".join("ℝ" for _ in node.states)
    step = _term(node.step, inner, depth + 1)
    return (
        stop,
        f"(({init}) : {kind})",
        f"(fun ({k} : ℕ) ({s} : {kind}) => {step})",
        kind,
    )


def while_terms(node: While, env, depth: int = 0) -> tuple[str, ...]:
    """A loop's condition, initial state, step function and state type."""
    s = f"s{depth}"
    inner = {**env, **state_terms(node.states, s)}
    kind = " × ".join("ℝ" for _ in node.states)
    init = ", ".join(_term(e, env, depth) for e in node.init)
    condition, step = (
        f"(fun ({s} : {kind}) => {_term(e, inner, depth + 1)})"
        for e in (node.condition, node.step)
    )
    return condition, f"(({init}) : {kind})", step, kind


def _while(node: While, env, depth) -> str:
    *terms, kind = while_terms(node, env, depth)
    terms = " ".join(terms)
    if node.kind == "stops":
        return f"(AxiomLoop.Stops {terms})"
    s = f"s{depth}"
    inner = {**env, **state_terms(node.states, s)}
    output = f"(fun ({s} : {kind}) => {_term(node.output, inner, depth + 1)})"
    if node.kind == "always":
        return f"(AxiomLoop.Always {terms} {output})"
    return f"({output} (AxiomLoop.final {terms}))"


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
    return _entries(node.sort, f"(fun ({k} : ℕ) => {after(k)}) (i : ℕ)")


def _term(node: Expr, env: dict[Var, str], depth: int = 0) -> str:
    _sort(node.sort)

    def child(arg):
        return _term(arg, env, depth)

    def entry(arg):
        """The operand at the bound indices; a scalar is the same at every entry."""
        if not _is_array(arg.sort):
            return child(arg)
        return f"(({child(arg)}) {'i j'[: 2 * len(shape_of(arg.sort)) - 1]})"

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
        case While():
            return _while(node, env, depth)
        case At():
            return f"(AxiomLoop.get {child(node.arg)} {child(node.index)})"
        case Tuple():
            return f"({', '.join(map(child, node.items))})"
        case Unary(op="real"):
            return f"({child(node.arg)} : ℝ)"
        case Power():
            return f"({child(node.base)} ^ {node.exponent})"
        case Length():
            return f"({size_text(node.size)} : ℝ)"
        case Transpose():
            return (
                child(node.arg)
                if isinstance(node.arg.sort, Vector)
                else f"(AxiomMatrix.T {child(node.arg)})"
            )
        case Binary(op="matmul"):
            return _product(node, child, entry)
        case Unary(op="sum"):
            return _over("∑", node.arg.sort, entry(node.arg))
        case Unary(op="neg") if named(node.sort):
            return _entries(node.sort, f"-{entry(node.arg)}")
        case Unary(op="neg"):
            return f"(-{child(node.arg)})"
        case Unary(op="all"):
            return _over("∀", node.arg.sort, entry(node.arg))
        case Unary(op="any"):
            return _over("∃", node.arg.sort, entry(node.arg))
        case Unary(op="not") if _is_array(node.sort):
            return _entries(node.sort, f"¬ {entry(node.arg)}")
        case Unary(op="not"):
            return f"(¬ {child(node.arg)})"
        case Pointwise() if node.sort is REAL:
            return ops.get(node.name).lean_text(*map(child, node.args))
        case Pointwise() if named(node.sort):
            text = ops.get(node.name).lean_text(*map(entry, node.args))
            return _entries(node.sort, text)
        case Entrywise() | Binary() if _is_array(node.sort):
            body = f"{entry(node.left)} {_SYMBOLS[node.op]} {entry(node.right)}"
            return _entries(node.sort, body)
        case Binary():
            return f"({child(node.left)} {_SYMBOLS[node.op]} {child(node.right)})"
        case _:
            raise TypeError(f"unsupported Lean expression: {type(node).__name__}")


def _product(node, child, entry) -> str:
    """A matrix product, or the sum that is a dot product."""
    a, b = node.left, node.right
    if isinstance(a.sort, Vector) and isinstance(b.sort, Vector):
        return _over("∑", a.sort, f"({entry(a)} * {entry(b)})")
    if isinstance(a.sort, Vector):
        return f"(AxiomMatrix.mulVec (AxiomMatrix.T {child(b)}) {child(a)})"
    name = "mulVec" if isinstance(b.sort, Vector) else "mul"
    return f"(AxiomMatrix.{name} {child(a)} {child(b)})"


def size_arguments(parameters) -> str:
    """The sizes a definition over these parameters takes before them."""
    names = size_names(p.sort for p in parameters)
    return "".join(f" {size_text(d)}" for d in names)


def binders(parameters):
    """Use the same length and argument order in definitions and theorems."""
    args = size_arguments(parameters)
    params = " ".join(f"({d} : ℕ)" for d in args.split())
    for i, var in enumerate(parameters):
        params += f" (x{i} : {_sort(var.sort)})"
        args += f" x{i}"
    return params.strip(), args


def definitions(expr: Expr, parameters: tuple[Var, ...]) -> str:
    """Generate a pair of definitions for use inside a caller-owned Lean namespace."""
    if any(
        not isinstance(p, Var) or (p.sort is not REAL and not named(p.sort))
        for p in parameters
    ):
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
    if "Fin " not in text:
        return ""
    lemmas = ops.lemmas_for(text)
    grind = _grind(lemmas)
    entry = (
        f"(first | {grind} | (simp_all [{', '.join(lemmas)}] <;> done)"
        f" | (split_ifs <;> first | rfl | ring1 | linarith | {grind}))"
    )
    return (
        " | ((try dsimp only at *); first"
        f" | (funext i; {entry}) | (funext i j; {entry})"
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
        " ((Nat.cast_pos (α := ℝ)).mp (by assumption))))"
        " | (simp_all <;> grind) | grind"
        " | ((try dsimp only at *); intros;"
        f" first | positivity | {_grind(lemmas)} | nlinarith))"
    )


DOMAIN = domain_tactic()

# Products distribute over sums, scalars move out, and factors associate to the
# right, so equal matrix polynomials get equal terms.
_MATRIX_FORMS = ", ".join(
    f"AxiomMatrix.{name}"
    for name in [
        "T_T",
        "T_add",
        "T_sub",
        "T_neg",
        "T_smul",
        "T_smul_right",
        "T_mul",
        "mul_mul",
        "mul_mulVec",
        "mul_add",
        "mul_sub",
        "add_mul",
        "sub_mul",
        "mul_neg",
        "neg_mul",
        "mul_smul",
        "mul_smul_right",
        "smul_mul",
        "smul_mul_right",
        "mulVec_add",
        "mulVec_sub",
        "add_mulVec",
        "sub_mulVec",
        "mulVec_neg",
        "neg_mulVec",
        "mulVec_smul",
        "mulVec_smul_right",
        "smul_mulVec",
        "smul_mulVec_right",
    ]
)
_MATRIX_SUMS = (
    "AxiomMatrix.mul, AxiomMatrix.mulVec, AxiomMatrix.T, Finset.sum_mul,"
    " Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_sub_distrib,"
    " Finset.sum_neg_distrib"
)


def matrix_proofs(text: str) -> str:
    """Equality alternatives for matrices of any size: normal forms of products,
    then the sums they stand for, exchanging the order of summation."""
    if "AxiomMatrix." not in text and " j" not in text:
        return ""
    entries = "first | (funext i j) | (funext i) | skip"
    match = (
        "first | rfl | ring1 | exact Finset.sum_comm"
        " | (apply Finset.sum_congr rfl; intro _ _; ring1)"
        " | (refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => ?_;"
        " ring1)"
        " | (rw [Finset.sum_comm];"
        " refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => ?_;"
        " ring1)"
    )
    # ring_nf may order the factors of equal summands differently in two sums.
    ordered = (
        f"((try ring_nf) <;> (try simp only [{_SUM_FACTS}]) <;>"
        " (try simp only [mul_comm, mul_left_comm, mul_assoc]) <;> ring1)"
    )
    proofs = ""
    if "AxiomMatrix." in text:
        across = (
            "AxiomMatrix.dot_mulVec, _root_.mul_add, _root_.mul_sub, _root_.add_mul,"
            " _root_.sub_mul, Finset.sum_add_distrib, Finset.sum_sub_distrib"
        )
        without = "AxiomMatrix.dot_T, AxiomMatrix.T_dot"
        for forms in (
            _MATRIX_FORMS,
            f"{_MATRIX_FORMS}, {without}",
            f"{_MATRIX_FORMS}, {across}",
        ):
            proofs += (
                f" | ((try dsimp only at *); (simp only [{forms}]) <;> ({entries}) <;>"
                f" (try simp only [AxiomMatrix.T_apply]) <;> ({match} | {SUM_ALGEBRA}"
                f" | {ordered}))"
            )
    proofs += (
        f" | ((try dsimp only at *); ({entries});"
        f" (try simp only [{_MATRIX_SUMS}]) <;> ({match}))"
    )
    return proofs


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
    "casesm": "Mathlib.Tactic.CasesM",
    "linarith": "Mathlib.Tactic.Linarith",
    "positivity": "Mathlib.Tactic.Positivity",
    "field_simp": "Mathlib.Tactic.FieldSimp",
    "ring": "Mathlib.Tactic.Ring",
}


# Modules of proofs/loops.lean and proofs/matrices.lean.
LIBRARY_IMPORTS = (
    "Mathlib.Algebra.BigOperators.Fin",
    "Mathlib.Algebra.Order.Archimedean.Real.Basic",
    "Mathlib.Tactic.Linarith",
    "Mathlib.Tactic.Ring",
)


def imports_for(parameters):
    imports = IMPORTS
    if any(isinstance(p, Var) and named(p.sort) for p in parameters):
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
    wanted = []
    if "AxiomLoop." in source and "namespace AxiomLoop" not in source:
        wanted.append("loops")
    if "AxiomMatrix." in source and "namespace AxiomMatrix" not in source:
        wanted.append("matrices")
    for name in wanted:
        library += files("axiom").joinpath(f"proofs/{name}.lean").read_text("utf-8")
        for module in LIBRARY_IMPORTS:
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
