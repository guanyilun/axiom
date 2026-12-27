"""Render scalar and vector terms and their exact domains without assuming any proof goals."""

import re
from importlib.resources import files

from .. import ops
from ..core import (
    BOOL,
    COMPLEX,
    NUMBERS,
    REAL,
    At,
    Below,
    Binary,
    Cond,
    Constant,
    Entrywise,
    Expr,
    Eye,
    Fourier,
    Full,
    Get,
    Length,
    Let,
    Loop,
    Mask,
    Matrix,
    Pointwise,
    Power,
    Product,
    Put,
    PutAt,
    Reduce,
    Require,
    Stack,
    Transpose,
    Tuple,
    Unary,
    Var,
    Vector,
    While,
    complex_of,
    mappable,
    named,
    obligations,
    shape_of,
    size_names,
    size_parts,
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


def lean_size(size: int | str) -> str:
    """A size as Lean text. Other names than n cannot clash with n_..."""
    if not isinstance(size, str):
        return str(size)
    name, divisor, addend = size_parts(size)
    name = name if name == "n" else f"n_{name}"
    if (divisor, addend) == (1, 0):
        return name
    # The type keeps this a division of natural numbers, which rounds down.
    text = name if divisor == 1 else f"{name} / {divisor}"
    return f"({text} + {addend} : ℕ)" if addend else f"({text} : ℕ)"


_NUMBER = {REAL: "ℝ", COMPLEX: "ℂ"}
# One complex number, or each entry of an array of them.
_PARTS = {
    "complex": "(Complex.ofReal {})",
    "conj": "(starRingEnd ℂ {})",
    "real_part": "(Complex.re {})",
    "imag_part": "(Complex.im {})",
}


def _literal(value, number: str) -> str:
    text = f"({value.numerator} : {number})"
    return text if value.denominator == 1 else f"({text} / {value.denominator})"


def _is_array(sort) -> bool:
    return named(sort) or (
        isinstance(sort, Mask) and all(isinstance(d, str) for d in shape_of(sort))
    )


def _sort(sort):
    if sort in NUMBERS:
        return _NUMBER[sort]
    if sort is BOOL:
        return "Prop"
    if _is_array(sort) or isinstance(sort, Stack):
        axes = " → ".join(f"Fin {lean_size(d)}" for d in shape_of(sort))
        return f"{axes} → {'Prop' if isinstance(sort, Mask) else _NUMBER[sort.entry]}"
    if isinstance(sort, Below):
        return "ℕ"
    if isinstance(sort, Product):
        return _states_sort(sort.items)
    raise TypeError("unsupported Lean sort")


def _states_sort(sorts) -> str:
    """The nested pairs of a loop's states."""
    parts = [_sort(s) for s in sorts]
    return (
        parts[0]
        if len(parts) == 1
        else " × ".join(f"({p})" if "→" in p else p for p in parts)
    )


def _bound(sort) -> list[str]:
    """A variable per axis of an array, with its range."""
    axes = zip("ij", shape_of(sort), strict=False)
    return [f"{i} : Fin {lean_size(d)}" for i, d in axes]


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


class _Row(str):
    """The index of a loop without states: it has type Fin, not ℕ."""

    __slots__ = ()


def loop_terms(node: Loop, env: dict[Var, str], depth: int = 0) -> tuple[str, ...]:
    """A loop's bound, initial state, step function and state type."""
    k, s = f"k{depth}", f"s{depth}"
    inner = {**env, node.index: k, **state_terms(node.states, s)}
    stop = (
        _term(node.stop, env)
        if isinstance(node.stop, Var)
        else lean_size(node.stop.size)
    )
    init = ", ".join(_term(e, env, depth) for e in node.init)
    kind = _states_sort(s.sort for s in node.states)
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
    kind = _states_sort(s.sort for s in node.states)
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


def _rows(node: Loop, env, depth) -> str:
    """Independent steps: a function of the index."""
    m = _Row(f"m{depth}")
    output = _term(node.output, {**env, node.index: m}, depth + 1)
    return f"(fun {m} : Fin {lean_size(node.stop.size)} => {output})"


def _loop(node: Loop, env, depth) -> str:
    if not node.states:
        return _rows(node, env, depth)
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

    def new_row(node):
        """What an update stores: a number stored in a row is each of its entries."""
        new = child(node.value)
        row = isinstance(node.arg.sort, Matrix) and node.value.sort in NUMBERS
        return f"(fun _ => {new})" if row else new

    match node:
        case Var():
            if node not in env:
                raise ValueError("unbound Lean variable")
            term = env[node]
            return f"({term} : ℕ)" if isinstance(term, _Row) else term
        case Constant():
            if node.sort is BOOL:
                return "True" if node.value else "False"
            if node.sort is REAL:
                return _literal(node.value, "ℝ")
            real, imaginary = (_literal(part, "ℂ") for part in node.value)
            if not node.value[1]:
                return real
            unit = f"({imaginary} * Complex.I)"
            return f"({real} + {unit})" if node.value[0] else unit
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
        case At() if isinstance(env.get(node.index), _Row):
            return f"({child(node.arg)} {env[node.index]})"
        case At():
            return f"(AxiomLoop.get {child(node.arg)} {child(node.index)})"
        case Tuple():
            return f"({', '.join(map(child, node.items))})"
        case Unary(op="real"):
            return f"({child(node.arg)} : ℝ)"
        case Unary(op=op) if op in _PARTS:
            part = _PARTS[op].format(entry(node.arg))
            return _entries(node.sort, part) if named(node.sort) else part
        case Power():
            return f"({child(node.base)} ^ {node.exponent})"
        case Length():
            return f"({lean_size(node.size)} : ℝ)"
        case Fourier():
            real = node.kind in ("rfft", "irfft")
            library = "AxiomRealFourier" if real else "AxiomFourier"
            matrix = f"({library}.{node.kind} {lean_size(node.size)})"
            arg = child(complex_of(node.arg))
            if isinstance(node.sort, Vector):
                product = f"(AxiomMatrix.mulVec {matrix} {arg})"
            else:
                # The other transforms are symmetric matrices.
                matrix = f"(AxiomMatrix.T {matrix})" if real else matrix
                product = f"(AxiomMatrix.mul {arg} {matrix})"
            if node.kind != "irfft":
                return product
            entry = f"({product} {'i j'[: 2 * len(shape_of(node.sort)) - 1]})"
            return _entries(node.sort, _PARTS["real_part"].format(entry))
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
        case Get():
            return f"(AxiomLoop.get {child(node.arg)} {_position(node)})"
        case Put():
            return (
                f"(AxiomIndex.put {child(node.arg)} {_position(node)} {new_row(node)})"
            )
        case PutAt():
            array, index = child(node.arg), child(node.index)
            return f"(AxiomIndex.put {array} {index} {new_row(node)})"
        case Eye():
            size = lean_size(node.length.size)
            return f"(AxiomMatrix.eye : Fin {size} → Fin {size} → ℝ)"
        case Full():
            return _entries(node.sort, child(node.value))
        case Reduce():
            return _reduce(node, child(node.arg))
        case Unary(op="neg") if named(node.sort):
            return _entries(node.sort, f"-{entry(node.arg)}")
        case Unary(op="neg"):
            return f"(-{child(node.arg)})"
        case Unary(op="all", arg=Loop(output=output) as rows) if output.sort is BOOL:
            return "(∀ " + _rows(rows, env, depth).removeprefix("(fun ").replace(
                " => ", ", ", 1
            )
        case Unary(op="all"):
            return _over("∀", node.arg.sort, entry(node.arg))
        case Unary(op="any"):
            return _over("∃", node.arg.sort, entry(node.arg))
        case Unary(op="not") if _is_array(node.sort):
            return _entries(node.sort, f"¬ {entry(node.arg)}")
        case Unary(op="not"):
            return f"(¬ {child(node.arg)})"
        case Pointwise() if node.sort in NUMBERS:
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


def _position(node: Get | Put) -> str:
    """A literal index as a natural number, counted from the start."""
    if node.index >= 0:
        return str(node.index)
    return f"({lean_size(shape_of(node.arg.sort)[0])} - {-node.index})"


def _reduce(node: Reduce, array: str) -> str:
    """Entries combined along an axis, for each entry of the other axis."""
    shape = shape_of(node.arg.sort)

    def combined(bound: str, size, body: str) -> str:
        if node.op in ("max", "min"):
            return f"(AxiomReduce.{node.op} (fun {bound} : Fin {lean_size(size)} => {body}))"
        symbol = {"sum": "∑", "prod": "∏"}[node.op]
        if node.running:
            last = "i" if len(shape) == 1 or node.axis == 0 else "j"
            return f"({symbol} {bound} ∈ Finset.Iic {last}, {body})"
        return f"({symbol} {bound} : Fin {lean_size(size)}, {body})"

    if len(shape) == 1:
        text = combined("k", shape[0], f"({array} k)")
        return _entries(node.sort, text) if node.running else text
    if node.axis is None:
        return combined("i", shape[0], combined("j", shape[1], f"({array} i j)"))
    if node.running:
        at = "k j" if node.axis == 0 else "i k"
    else:
        at = "k i" if node.axis == 0 else "i k"
    return _entries(node.sort, combined("k", shape[node.axis], f"({array} {at})"))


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
    return "".join(f" {lean_size(d)}" for d in names)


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
        not isinstance(p, Var) or (p.sort not in NUMBERS and not mappable(p.sort))
        for p in parameters
    ):
        raise TypeError("expected numbers or arrays as parameters")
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


def _entries_of(text: str) -> str:
    """Definitions to unfold so that every entry is one of an input."""
    transposed = ", AxiomMatrix.T" if "AxiomMatrix." in text else ""
    return f"AxiomLoop.get, AxiomIndex.put, dite_apply, ite_apply{transposed}"


def shared(name: str, proofs: str) -> tuple[str, str]:
    """These alternatives as one tactic, and its definition. Lean takes long to read
    them, so a proof that tries them in several places names them."""
    if not proofs:
        return "", ""
    # Hypotheses keep the names they have where the tactic is used.
    steps = " ".join(proofs.split())
    return f" | {name}", (
        f'set_option hygiene false in\nlocal macro "{name}" : tactic =>'
        f" `(tactic| (first {steps}))\n"
    )


def row_proofs(text: str, proofs: str) -> str:
    """Equality alternatives for results of vmap: compare one row at a time."""
    if "(fun m" not in text:
        return ""
    # On one line, since Lean reads the alternatives by their indentation.
    return (
        f" | (funext i; (try dsimp only at *); first | rfl{' '.join(proofs.split())})"
    )


def index_domain(text: str) -> str:
    """Definedness of terms at literal indices, such as 0 < x[0] from 0 < x i for
    every i, for each position in range."""
    if "AxiomIndex." not in text and "AxiomLoop.get" not in text:
        return ""
    return (
        " | ((try dsimp only at *) <;> intros"
        f" <;> (try simp only [{_entries_of(text)}] at *) <;> (try norm_cast at *)"
        " <;> (split_ifs at * <;>"
        " first | (simp_all <;> done) | (exfalso; omega) | positivity | grind))"
    )


def has_complex(text: str) -> bool:
    """Whether a program uses complex numbers, perhaps only between real ones."""
    return "ℂ" in text or "Complex." in text


def domain_tactic(lemmas=(), text="") -> str:
    """Definedness: unfold lets, write a * a as a square and use the facts of the
    functions involved, split conjunctions, then positivity (sums of squares,
    lengths, exp) or the guard (n ≠ 0 from 0 < n, cos x ≠ 0 from cos (-x) ≠ 0).
    A condition on every entry is checked at an arbitrary entry i. The text is
    that of the programs, for terms that need rules of their own."""
    facts = ", ".join(("Pi.pow_apply", "← sq", "zero_sub", *lemmas))
    positive = (
        "(try apply ne_of_gt);"
        " apply Finset.sum_pos (fun i _ => by positivity);"
        " exact Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp"
        " ((Nat.cast_pos (α := ℝ)).mp (by assumption)))"
    )
    nonzero = f" | {complex_nonzero()}" if has_complex(text) else ""
    # The same for each row of vmap.
    rows = f" | (intro _; {positive})" if "(∀ m" in text else ""
    return (
        f"((try simp (config := {{ zeta := true }}) only [{facts}] at *)"
        " <;> (repeat' apply And.intro)"
        " <;> first | assumption | positivity | (intro hz; linarith)"
        " | (apply div_pos <;> linarith) | (apply mul_pos <;> linarith)"
        # A sum of positive terms over Fin n is positive when 0 < n holds.
        f" | ({positive}){rows}"
        " | (simp_all <;> grind) | grind"
        f"{nonzero}"
        " | ((try dsimp only at *); intros;"
        f" first | positivity | {_grind(lemmas)} | nlinarith){index_domain(text)})"
    )


DOMAIN = domain_tactic()

# Products distribute over sums, scalars move out, and factors associate to the
# right, so equal matrix polynomials get equal terms.
_MATRIX_FORMS = ", ".join(
    f"AxiomMatrix.{name}"
    for name in [
        "T_T",
        "T_zero",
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
        "mulVec_zero",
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
        "mulVec_mul_add",
        "mulVec_add_mul",
        "mulVec_mul_sub",
        "mulVec_sub_mul",
        "mulVec_mul_smul",
        "mulVec_smul_mul",
        "mul_zero",
        "zero_mul",
        "mul_weight_add",
        "mul_add_weight",
        "mul_weight_sub",
        "mul_sub_weight",
        "mul_weight_smul",
        "mul_smul_weight",
        "weight_add_mul",
        "add_weight_mul",
        "weight_sub_mul",
        "sub_weight_mul",
        "weight_smul_mul",
        "smul_weight_mul",
        "mulVec_add_div",
        "mul_add_div",
        "add_div_mul",
        "mulVec_sub_div",
        "mul_sub_div",
        "sub_div_mul",
        "mulVec_smul_div",
        "mul_smul_div",
        "smul_div_mul",
    ]
)
# Entries that are zero, such as those of W * 0.
_MATRIX_FORMS += ", MulZeroClass.mul_zero, MulZeroClass.zero_mul, zero_div"
_MATRIX_SUMS = (
    "AxiomMatrix.mul, AxiomMatrix.mulVec, AxiomMatrix.T, Finset.sum_mul,"
    " Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_sub_distrib,"
    " Finset.sum_neg_distrib"
)


# A term such as a * (a * w i j), from conditions on every entry of w.
_NONNEGATIVE = (
    "(try ring_nf); first | positivity | grind"
    " | (apply mul_nonneg <;> first | positivity | grind)"
)


# Conversions to complex numbers and conjugates move to the entries of the inputs,
# and real and imaginary parts become real expressions of the parts.
_COMPLEX_FORMS = ", ".join(
    [
        *(
            f"Complex.{name}"
            for name in [
                "ofReal_zero",
                "ofReal_one",
                "ofReal_ofNat",
                "ofReal_natCast",
                "ofReal_add",
                "ofReal_sub",
                "ofReal_neg",
                "ofReal_mul",
                "ofReal_div",
                "ofReal_pow",
                "ofReal_sum",
                "conj_ofReal",
                "conj_I",
                "conj_natCast",
                "conj_ofNat",
                *(
                    f"{name}_{part}"
                    for part in ("re", "im")
                    for name in [
                        "zero",
                        "one",
                        "natCast",
                        "add",
                        "sub",
                        "neg",
                        "conj",
                        "ofReal",
                        "I",
                    ]
                ),
                "re_ofNat",
                "im_ofNat",
                "re_sum",
                "im_sum",
                "re_ofReal_mul",
                "im_ofReal_mul",
                "mul_re",
                "mul_im",
                "div_ofReal_re",
                "div_ofReal_im",
            ]
        ),
        *(
            f"AxiomComplex.{name}"
            for name in [
                *(f"T_{f}" for f in ("ofReal", "conj", "re", "im")),
                *(
                    f"{f}_{product}"
                    for f in ("ofReal", "conj", "re", "im")
                    for product in ("mulVec", "mul")
                ),
            ]
        ),
        *(
            f"map_{name}"
            for name in [
                "zero",
                "one",
                "add",
                "sub",
                "neg",
                "mul",
                "div₀",
                "pow",
                "sum",
            ]
        ),
        "RingHomCompTriple.comp_apply",
        "RingHom.id_apply",
        "MulZeroClass.mul_zero",
        "MulZeroClass.zero_mul",
        "add_zero",
        "zero_add",
        "sub_zero",
        "zero_sub",
    ]
)


# The transforms are symmetric matrices, inverse to each other.
_FOURIER_FORMS = ", ".join(
    f"AxiomFourier.{name}"
    for name in [
        "T_fft",
        "T_ifft",
        "conj_fft",
        "conj_ifft",
        "ifft_fft_mulVec",
        "fft_ifft_mulVec",
        "ifft_fft_mul",
        "fft_ifft_mul",
        "mul_ifft_fft",
        "mul_fft_ifft",
    ]
)


# irfft undoes rfft for all real data.
_REAL_FOURIER_FORMS = ", ".join(
    f"AxiomRealFourier.{name}"
    for name in [
        "undo",
        "undo_mulVec",
        "undo_row",
        "undo_rows",
        "undo_columns",
        "undo_matrix",
        "undo_matrix_rows",
    ]
)


def fourier_forms(text: str) -> str:
    """The rules for the transforms in a program."""
    return ", ".join(
        [_FOURIER_FORMS] * ("AxiomFourier." in text)
        + [_REAL_FOURIER_FORMS] * ("AxiomRealFourier." in text)
    )


def given_equations(guard: str, text: str) -> str:
    """Tactics after an assumption hg about every entry of matrices, such as
    A.T == A, that add it as equations to rewrite with, named given. The rules of
    ``matrix_forms`` include them where the text, that of the programs, has these
    tactics."""
    if "AxiomMatrix." not in guard or not re.search(r"∀ i : [^,]*, ∀ j : ", guard):
        return ""
    products = "AxiomMatrix.mul_mul, AxiomMatrix.mul_mulVec"
    steps = [f"{products}, AxiomMatrix.all_eye"]
    if has_complex(text):
        steps += [
            "AxiomComplex.all_both",
            "AxiomComplex.Both, AxiomComplex.ofReal_mul, AxiomComplex.ofReal_eye",
            "AxiomComplex.all_hermitian, AxiomComplex.all_hermitian_left",
        ]
    if "AxiomMatrix.eye" in guard:
        steps += [
            "AxiomInverse.all_square (RingHom.id ℝ)",
            *["AxiomInverse.all_square (starRingEnd ℂ)"] * has_complex(text),
            "AxiomInverse.all_left",
            f"AxiomInverse.Left, AxiomInverse.Undoes, AxiomMatrix.T_mul, {products}",
        ]
    steps += [
        "AxiomMatrix.all_symmetric",
        "AxiomMatrix.all_mul",
        f"AxiomMatrix.all_eq, {products}",
    ]
    return "  have given := hg\n  try dsimp only at given\n" + "".join(
        f"  try simp only [{rules}] at given\n" for rules in steps
    )


def matrix_forms(text: str) -> str:
    """The rules for products of the arrays in a program."""
    forms = _MATRIX_FORMS + (f", {_COMPLEX_FORMS}" if has_complex(text) else "")
    transforms = fourier_forms(text)
    if transforms:
        forms += f", {transforms}"
    if "AxiomMatrix.eye" in text:
        forms += ", " + ", ".join(
            f"AxiomMatrix.{name}"
            for name in ("T_eye", "eye_mulVec", "eye_mul", "mul_eye")
        )
        forms += ", AxiomComplex.ofReal_eye" * has_complex(text)
    return forms + ", given" * ("have given :=" in text)


# The same for sums of such terms.
_SIGNS = (
    "(try ring_nf);"
    " (repeat' first | positivity | apply add_nonneg | apply mul_nonneg) <;> grind"
)


def complex_nonzero() -> str:
    """A complex number is not zero if one of its parts is not. A product or a
    quotient is not zero if its factors are not."""
    parts = (
        "(intro hz; have hre := congrArg Complex.re hz;"
        f" have him := congrArg Complex.im hz; simp only [{_COMPLEX_FORMS}] at hre him;"
        " first | linarith | nlinarith | grind)"
    )
    factors = "exact one_ne_zero | apply div_ne_zero | apply mul_ne_zero"
    return (
        f"(intros; first | {parts} | ((try dsimp only);"
        f" (repeat' first | {factors} | apply inv_ne_zero) <;> {parts}))"
    )


def complex_entries(text: str) -> str:
    """Moves conversions and conjugates to the entries of arrays."""
    if not has_complex(text):
        return "skip"
    return f"((try simp only [{_COMPLEX_FORMS}] at *); (try eta_reduce at *))"


def complex_proofs(text: str, proofs: str) -> str:
    """Equality alternatives for complex numbers: these proofs after moving
    conversions and conjugates to the entries, and equal parts."""
    if not has_complex(text):
        return ""
    entries = "first | (funext i j) | (intro i j) | (funext i) | (intro i) | skip"
    ready = "(try dsimp only at *); (try refine if_pos ?_)"
    push = complex_entries(text)
    rest = " ".join(proofs.split())
    return (
        f" | ({ready}; ({entries}); {push}; first | done | rfl | ring1 | assumption"
        f" | (field_simp <;> ring1) | positivity | {SUM_ALGEBRA}"
        " | (refine Finset.sum_eq_zero fun i _ => ?_; ring1)"
        " | (refine Finset.sum_nonneg fun i _ => ?_; (try ring_nf);"
        f" (repeat' apply add_nonneg) <;> ({_NONNEGATIVE})))"
        f" | ({ready}; ({entries}); split_ifs <;> {push} <;> first | done | ring1)"
        f" | ({ready}; ({entries}); refine Complex.ext ?_ ?_ <;>"
        f" (simp only [{_COMPLEX_FORMS}] <;> first | done | ring1 | linarith))"
        f" | ({push}; first | done | rfl{rest})"
    )


def _real_ends() -> str:
    """rfft undoes irfft if the first entry and, for an even length, the last are
    real. This proves it from the parts of an expression, and that the length is
    not zero from an entry or an assumption."""
    kept = " | ".join(
        f"apply AxiomRealFourier.ends_{name}"
        for name in ("mul", "div", "add", "sub", "neg", "inv", "conj")
    )
    zero = "first | assumption | (simp <;> done) | (simp_all <;> done) | grind"
    # From what the program assumes about w[0] and w[-1].
    given = "Nat.add_sub_cancel, AxiomRealFourier.get_first, AxiomRealFourier.get_last"
    ends = (
        "exact AxiomRealFourier.ends_real _ _ | exact AxiomRealFourier.ends_rfft _ _"
        # Before simp_all, which takes long on a product with a transform.
        " | refine AxiomRealFourier.ends_mix _ _ _ (fun j => ?_)"
        " | exact AxiomRealFourier.ends_rfft_column _ _ (fun _ => Complex.ofReal_im _)"
        " | refine AxiomRealFourier.ends_mul ?_ (AxiomRealFourier.ends_rfft _ _)"
        " | refine AxiomRealFourier.ends_mul (AxiomRealFourier.ends_rfft _ _) ?_"
        f" | assumption | (refine AxiomRealFourier.ends_of _ _ ?_ ?_ <;> simp_all [{given}] <;> done)"
        f" | (refine AxiomRealFourier.ends_get _ _ ?_ ?_ <;> {zero})"
        f" | {kept}"
        f" | (refine AxiomRealFourier.ends_rfft_of _ _ (fun j => ?_); {zero})"
        f" | (refine AxiomRealFourier.ends_rfft_row _ _ _ (fun j => ?_); {zero})"
        f" | (refine AxiomRealFourier.ends_const _ _ ?_; {zero})"
    )
    return (
        "(show (0 : ℕ) < _; first | exact Fin.pos (by assumption)"
        " | exact Nat.cast_pos.mp (by assumption)"
        " | exact (Nat.cast_pos (α := ℝ)).mp (by grind))"
        " | ((try intro _); show AxiomRealFourier.Ends _ _;"
        f" (repeat' first | {ends}); done)"
    )


def fourier_proofs(text: str, only_undone: bool = False) -> str:
    """Equality alternatives for transforms: weights divided out between a transform
    and its inverse, and, unless only these are wanted, transforms moved across sums
    over all entries."""
    forms = fourier_forms(text)
    if not forms:
        return ""
    real = "AxiomRealFourier." in text
    start = "(try dsimp only at *); (try refine if_pos ?_)"
    entries = "first | (funext i j) | (intro i j) | (funext i) | (intro i) | skip"
    rules = matrix_forms(text)
    divide = "mul_div_cancel_left₀, mul_div_cancel_right₀, div_mul_cancel₀"
    # An array cancels only in the form f, not fun i => f i.
    rows = "AxiomFourier.mul_fft_apply, AxiomFourier.mul_ifft_apply"
    nonzero = f"first | grind | {complex_nonzero()}"
    if real:
        rows += (
            ", AxiomRealFourier.mul_T_rfft_apply, AxiomRealFourier.mul_T_irfft_apply"
        )
        # Lean reports an error in the last alternative even if the proof goes on.
        nonzero = (
            f"first | {_real_ends()}"
            " | (show _ ≠ _; first | assumption"
            " | (simp only [ne_eq, Complex.ofReal_eq_zero]; grind)"
            f" | grind | {complex_nonzero()}) | fail"
        )
        divide += ", AxiomRealFourier.redo, AxiomRealFourier.redo_rows"
        divide += ", AxiomRealFourier.redo_columns"

    def undone(forms):
        undo = (
            f"(try simp (disch := ({nonzero})) only [{forms}, {divide}]);"
            " (try eta_reduce)"
        )
        return (
            f" | ({start}; ({entries}); {undo}; {undo}; {undo};"
            f" (try simp only [{rows}]);"
            " first | done | rfl | trivial | ring1 | (simp <;> done)"
            " | (simp only [mul_comm, mul_left_comm, mul_assoc] <;> done)"
            f" | (field_simp (disch := ({nonzero})); (try eta_reduce); {undo};"
            " first | done | rfl | ring1))"
        )

    # Without moving conjugates, which these rules look for.
    cancel = ", ".join(f for f in forms.split(", ") if ".conj_" not in f)
    squares = "pow_two" + ", AxiomFn.hypot_mul_self" * ("AxiomFn.hypot" in text)
    across = ", ".join(
        f"AxiomFourier.{name}"
        for name in [
            "sum_squares",
            "dot_re_ifft",
            "re_ifft_dot",
            "dot_ifft",
            "dot_fft",
            "ifft_dot",
            "fft_dot",
        ]
    )
    if real:
        across += "".join(
            f", AxiomRealFourier.{name}"
            for name in [
                "dot_undo",
                "undo_dot",
            ]
        )
    moved = "AxiomMatrix.dot_T, AxiomMatrix.T_dot"
    parts = (
        "Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im,"
        " Complex.ofReal_re, Complex.ofReal_im, Complex.re_sum, Complex.im_sum,"
        " Complex.natCast_re, Complex.natCast_im, AxiomFourier.inv_re,"
        " AxiomFourier.inv_im, MulZeroClass.zero_mul, MulZeroClass.mul_zero, sub_zero,"
        " add_zero, zero_add, neg_mul, mul_neg, sub_neg_eq_add"
    )
    converted = (
        "Complex.ofReal_sum, Complex.ofReal_mul, Complex.ofReal_natCast,"
        " Complex.conj_ofReal, map_mul, Complex.conj_conj, Finset.mul_sum"
    )
    signs = " | ".join(
        "(refine Finset.sum_nonneg fun i _ => "
        + "Finset.sum_nonneg fun j _ => " * (axes - 1)
        + f"?_; {_SIGNS})"
        for axes in (2, 1)
    )
    each = " | ".join(
        "(refine Finset.sum_congr rfl fun i _ => "
        + "Finset.sum_congr rfl fun j _ => " * (axes - 1)
        + "?_; first | ring1 | (field_simp <;> done) | (field_simp <;> ring1))"
        for axes in (1, 2)
    )
    first_entry = (
        "(unfold AxiomLoop.get; split_ifs with h0 <;> first"
        " | exact AxiomFourier.fft_zero _ h0 _"
        " | (simp only [AxiomFourier.fft_zero]; ring1)"
        " | exact AxiomRealFourier.rfft_zero _ h0 _"
        " | (simp only [AxiomRealFourier.rfft_zero, Complex.ofReal_sum]; done)"
        " | exact absurd (Nat.succ_pos _) h0"
        " | exact absurd ((Nat.cast_pos (α := ℝ)).mp (by assumption)) h0)"
    )
    if only_undone:
        return undone(rules)
    zero = f" | ({start}; {first_entry})" if "AxiomLoop.get" in text else ""
    parted = f"(try simp only [{parts}]); first | done | {each} | {signs}"
    columns = (
        f" | ({start}; (simp only [{rules}]);"
        " (simp only [AxiomRealFourier.dot_undo_columns,"
        f" AxiomRealFourier.undo_dot_columns]); {parted})"
    )
    return (
        # First with the weights as they are, then with sums taken apart.
        f"{zero}{undone(f'{_COMPLEX_FORMS}, {forms}')}{undone(rules)}"
        f" | ({start}; (try simp only [{rows}, {cancel}, {moved}]);"
        f" (try simp only [{squares}]);"
        f" (simp only [{across}, {cancel}, {moved}]);"
        f" (try simp only [{across}, {cancel}, {converted}]); (try eta_reduce);"
        f" (try simp only [{cancel}]);"
        f" first | done | rfl | ring1 | {each} | ((try simp only [{parts}]);"
        f" first | done | {each} | {signs} | (simp only [← Finset.mul_sum];"
        " first | ring1 | (field_simp <;> done) | (field_simp <;> ring1))))"
        f"{columns * real}"
    )


def linear_steps(text: str, grind: str, where: str = "h ⊢") -> str:
    """Alternatives for a step that changes arrays inside products: the product
    with the new array in terms of the products that what holds before it, h, is
    about. A start at zero makes them zero."""
    if "AxiomMatrix." not in text:
        return ""
    entries = "first | (intro i j) | (intro i) | skip"
    # A conversion inside a product leaves fun i => f i in place of f.
    reduced = "(try eta_reduce at *) <;> " if has_complex(text) else ""
    return (
        f"(simp only [{matrix_forms(text)}] at {where} <;> {reduced}({entries}) <;>"
        f" first | (simp <;> done) | linarith | {grind})"
    )


def row_sum_proofs(text: str) -> str:
    """Equality alternatives for sums over the entries of an array with the results
    of vmap: one inner product per row, across which each step's matrices move."""
    # Early, since with given equations the other alternatives take long to fail.
    undone = fourier_proofs(text, only_undone=True) if "have given :=" in text else ""
    if "(fun m" not in text or "AxiomMatrix." not in text or "∑" not in text:
        return undone

    def names(library, *found):
        return ", ".join(f"{library}.{name}" for name in found)

    libraries = ["AxiomMatrix"] + ["AxiomComplex"] * has_complex(text)
    transforms = [x for x in ("AxiomFourier", "AxiomRealFourier") if f"{x}." in text]
    sums = ", ".join(
        [
            names(x, "columns_dot", "dot_columns", "rows_dot", "dot_rows")
            for x in transforms
        ]
        + [
            names(
                "AxiomMatrix",
                *("rows_dot_T_mul", "T_mul_rows_dot", "rows_dot_mul", "mul_rows_dot"),
                *("rows_dot_T", "T_rows_dot"),
            )
        ]
    )
    split = ", ".join(names(x, "dot_add", "dot_sub") for x in libraries)
    weights = ", ".join(names(x, "dot_weight", "dot_weight_right") for x in libraries)
    moved = ", ".join(names(x, "dot_mul", "add_dot", "sub_dot") for x in libraries)
    rules = matrix_forms(text)
    parts = (
        "_root_.mul_add, _root_.add_mul, _root_.mul_sub, _root_.sub_mul,"
        " Finset.sum_add_distrib, Finset.sum_sub_distrib, AxiomMatrix.sum_smul,"
        " AxiomMatrix.smul_sum"
    )
    start = (
        f"(try dsimp only at *); (try refine if_pos ?_); (try simp only [{rules}]);"
        f" (try simp only [{parts}]);"
        f" (first | simp only [{sums}] | simp only [AxiomMatrix.rows_dot])"
    )
    signs = " | ".join(
        f"exact {x}.dot_nonneg _ | (refine {x}.dot_weight_nonneg _ _ (fun i => ?_);"
        " first | assumption | positivity | grind)"
        for x in libraries
    )
    across = " | ".join(f"rw [{x}.dot_mul]" for x in libraries)
    # A product A @ (A.T @ x) becomes a square when its first factor moves.
    return (
        f"{undone} | ({start}; (repeat' first | {signs} | simp only [{split}]"
        " | apply add_nonneg | refine mul_nonneg (by positivity) ?_"
        f" | simp only [{weights}, {rules}]"
        f" | ((first | {across}); (try simp only [{rules}]))"
        " | refine Finset.sum_nonneg fun k _ => ?_); done)"
        f" | ({start}; (try simp only [{split}, {weights}, {moved}, {rules}]);"
        " first | done | rfl | ring1"
        " | (refine Finset.sum_congr rfl fun k _ => ?_; ring1))"
    )


def matrix_proofs(text: str) -> str:
    """Equality alternatives for matrices of any size: normal forms of products,
    then the sums they stand for, exchanging the order of summation."""
    if "AxiomMatrix." not in text and " j" not in text:
        return ""
    # A claim is a condition, 1 where it holds. If it is about every entry, take one.
    start = "(try dsimp only at *); (try refine if_pos ?_)"
    entries = "first | (funext i j) | (intro i j) | (funext i) | (intro i) | skip"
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
        rules = matrix_forms(text)
        reduced = "(try eta_reduce at *) <;> " if has_complex(text) else ""
        for forms in (rules, f"{rules}, {without}", f"{rules}, {across}"):
            proofs += (
                f" | ({start}; (simp only [{forms}]) <;> {reduced}({entries}) <;>"
                f" (try simp only [AxiomMatrix.T_apply]) <;> ({match} | {SUM_ALGEBRA}"
                f" | {ordered}))"
            )
        # A condition that products return an array, such as F.T @ F @ x == x.
        proofs += (
            f" | ({start}; (simp only [{rules}] at *); ({entries});"
            " first | (simp only [*] <;> done) | grind)"
        )
        # Sums over the entries of a product with weights: symmetry and signs.
        nonnegative = (
            "(refine Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => ?_;"
            f" {_NONNEGATIVE}) | (refine Finset.sum_nonneg fun i _ => ?_; {_NONNEGATIVE})"
        )
        proofs += (
            f" | ({start}; (try simp only [AxiomMatrix.T_T, AxiomMatrix.sum_mul_weight,"
            f" {without}, AxiomMatrix.sum_mul_weight_left]);"
            " (try simp only [AxiomMatrix.T_T, AxiomMatrix.sum_weight_mul,"
            " AxiomMatrix.sum_weight_mul_left]);"
            f" ({match} | {SUM_ALGEBRA} | {nonnegative}))"
        )
    proofs += fourier_proofs(text)
    proofs += (
        f" | ({start}; ({entries}); (try simp only [{_MATRIX_SUMS}]) <;> ({match}))"
    )
    return proofs


_PRODUCTS = (
    "Finset.prod_mul_distrib, Finset.prod_div_distrib, Finset.prod_const,"
    " Finset.prod_pow, Finset.prod_inv_distrib, Finset.prod_const_one,"
    " Finset.card_univ, Fintype.card_fin"
)
_EXTREMES = ", ".join(
    f"AxiomReduce.{side}_{fact}"
    for side in ("max", "min")
    for fact in ("neg", "add", "add'", "sub", "mul", "mul'", "const")
)


def reduction_proofs(text: str) -> str:
    """Equality alternatives for products, running sums, extremes and shares."""
    entries = "(first | (funext i j) | (funext i) | skip)"
    lemmas = ops.lemmas_for(text)
    facts = f"(try simp only [{', '.join(lemmas)}])" if lemmas else "skip"
    ready = f"(try dsimp only at *) <;> {entries}"
    proofs = ""
    if "AxiomReduce." in text:
        side = "first | assumption | positivity | linarith | (simp_all <;> done)"
        end = "first | rfl | ring1 | linarith | (field_simp <;> ring1)"
        proofs += (
            f" | ({ready} <;> simp (disch := ({side})) only [neg_mul, mul_neg,"
            f" sub_eq_add_neg, {_EXTREMES}] <;> {end})"
            f" | ({ready} <;> simp (disch := ({side})) only [{_EXTREMES}] <;> {end})"
        )
        closer = "first | grind [AxiomReduce.min_le_max] | grind [AxiomReduce.le_max]"
        proofs += f" | ((try dsimp only at *) <;> {entries} <;> {closer})"
    if "∏" in text:
        for more in ("", ", Real.exp_sum", ", Finset.mul_prod"):
            if more == ", Real.exp_sum" and "Real.exp " not in text:
                continue
            proofs += (
                f" | ({ready} <;> {facts} <;> simp only [{_PRODUCTS}{more}]"
                " <;> first | done | ring1 | (field_simp <;> ring1))"
            )
    if "Finset.Iic" in text or "∑ k" in text:
        proofs += f" | ({ready} <;> first | rfl | ring1 | {SUM_ALGEBRA})"
        proofs += f" | ({ready} <;> {facts} <;> {SUM_ALGEBRA})"
    if "∑" in text and "/" in text:
        # x i / total: a common factor cancels, and the shares add up to 1.
        proofs += (
            f" | ({ready} <;> {facts} <;>"
            " simp only [← Finset.sum_mul, ← Finset.mul_sum, ← Finset.sum_div]"
            " <;> first | (field_simp <;> done) | (field_simp <;> ring1))"
            " | (apply AxiomReduce.shares <;> first | assumption | (intro i; positivity))"
        )
    return proofs


def index_proofs(text: str) -> str:
    """Equality alternatives for entries at literal indices, by cases on whether
    each position is the one an index names."""
    if "AxiomIndex." not in text and "AxiomLoop.get" not in text:
        return ""
    entries = "(first | (funext i j) | (funext i) | skip)"
    grind = _grind(ops.lemmas_for(text))
    cases = (
        "first | done | rfl | ring1 | (split_ifs <;>"
        " first | rfl | ring1 | (exfalso; omega) | (simp_all <;> done) | grind)"
        f" | {grind}"
    )
    proofs = (
        f" | ((try dsimp only at *) <;> {entries}"
        f" <;> (try simp only [{_entries_of(text)}] at *)"
        f" <;> (try norm_cast at *) <;> ({cases}))"
    )
    if "∑" in text and "AxiomIndex.put" in text:
        # The sum changes by the difference of the one entry.
        side = "first | omega | ((try norm_cast at *) <;> omega)"
        proofs += (
            f" | ((try dsimp only at *) <;> simp (disch := ({side})) only"
            " [AxiomIndex.sum_put, AxiomIndex.sum_put_mul, AxiomIndex.sum_mul_put,"
            " AxiomIndex.get_put] <;> first | done | rfl | ring1 | linarith)"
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


REDUCTION_IMPORTS = (
    "Mathlib.Algebra.BigOperators.Field",
    "Mathlib.Algebra.Order.BigOperators.Group.Finset",
    "Mathlib.Order.ConditionallyCompleteLattice.Finset",
)


COMPLEX_IMPORTS = ("Mathlib.Basic.Complex.BigOperators",)
INVERSE_IMPORTS = ("Mathlib.LinearAlgebra.Matrix.SemiringInverse",)
FOURIER_IMPORTS = ("Mathlib.RingTheory.RootsOfUnity.Complex",)


def imports_for(parameters):
    imports = IMPORTS
    if any(isinstance(p, Var) and mappable(p.sort) for p in parameters):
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


_LIBRARY_ENDS = {
    f"end Axiom{name}"
    for name in (
        "Fn",
        "Loop",
        "Matrix",
        "Reduce",
        "Index",
        "Complex",
        "Fourier",
        "RealFourier",
        "Inverse",
    )
}


def with_function_imports(source: str) -> str:
    """Add the modules of the registered functions and of the tactics the source
    uses after its imports, each once, then Axiom's own definitions of the
    functions Mathlib lacks."""
    wanted = [*ops.imports_for(source)]
    if has_complex(source):
        wanted += COMPLEX_IMPORTS
    wanted += [m for t, m in TACTIC_IMPORTS.items() if re.search(rf"\b{t}", source)]
    extra = "".join(
        f"import {m}\n" for m in dict.fromkeys(wanted) if f"import {m}\n" not in source
    )
    library = ops.libraries_for(source) if "namespace AxiomFn" not in source else ""
    wanted = []
    real = "AxiomRealFourier." in source and (
        "namespace AxiomRealFourier" not in source
    )
    if (real or "AxiomLoop." in source) and "namespace AxiomLoop" not in source:
        wanted.append("loops")
    if "AxiomMatrix." in source and "namespace AxiomMatrix" not in source:
        wanted.append("matrices")
    if "AxiomReduce." in source and "namespace AxiomReduce" not in source:
        wanted.append("reductions")
    if "AxiomIndex." in source and "namespace AxiomIndex" not in source:
        if "loops" not in wanted and "namespace AxiomLoop" not in source:
            wanted.append("loops")
        wanted.append("indexing")
    # Together, since a proof added later could mention only one of them.
    products = "AxiomMatrix." in source and has_complex(source)
    if (
        products or "AxiomComplex." in source
    ) and "namespace AxiomComplex" not in source:
        if "matrices" not in wanted and "namespace AxiomMatrix" not in source:
            wanted.append("matrices")
        wanted.append("complex")
    if (real or "AxiomFourier." in source) and "namespace AxiomFourier" not in source:
        wanted.append("fourier")
    if real:
        wanted.append("real_fourier")
    if "AxiomInverse." in source and "namespace AxiomInverse" not in source:
        wanted.append("inverses")
    if "Finset.Iic" in source:
        module = "Mathlib.Order.Interval.Finset.Fin"
        if f"import {module}\n" not in source + extra:
            extra += f"import {module}\n"
    for name in wanted:
        library += files("axiom").joinpath(f"proofs/{name}.lean").read_text("utf-8")
        for module in (
            *LIBRARY_IMPORTS,
            *REDUCTION_IMPORTS * (name in ("reductions", "indexing")),
            *FOURIER_IMPORTS * (name == "fourier"),
            *INVERSE_IMPORTS * (name == "inverses"),
        ):
            if f"import {module}\n" not in source + extra:
                extra += f"import {module}\n"
    if not extra and not library:
        return source
    lines = source.splitlines(keepends=True)
    last = max(i for i, line in enumerate(lines) if line.startswith("import "))
    # After the definitions that an earlier call added, which these may use.
    end = max(
        (i for i, x in enumerate(lines) if x.rstrip() in _LIBRARY_ENDS), default=last
    )
    head = "".join(lines[: last + 1]) + extra + "".join(lines[last + 1 : end + 1])
    return head + ("\n" + library if library else "") + "".join(lines[end + 1 :])


def describe(expr: Expr) -> str:
    """The Lean term of an expression, with its variables under their own names."""
    return _term(expr, {v: v.name for v in expr.free_variables})


def render(expr: Expr, parameters: tuple[Var, ...]) -> str:
    """Standalone Lean source. Only use result at inputs satisfying defined."""
    body = definitions(expr, parameters)
    return with_function_imports(imports_for(parameters) + body)
