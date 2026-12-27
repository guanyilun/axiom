"""Proofs about operators, read off the form of the expressions.

``combination`` finds how an equation follows from equations among the premises.
Sums of products of operators are polynomials whose variables do not commute. The
premises become rewriting rules, completed as in Buchberger's algorithm. Every rule
records which multiples of which premises it is, so a proof is one linear
combination that Lean checks by expanding it.

``Signs`` finds definite operators, inverses and signs, rule by rule. Lean checks
the terms it builds. Nothing here is trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, islice

from .core import INT, ONE, Entry, Operator, Predicate, identity, walk, zero

# Bounds on the search. Completion need not end for products that do not commute.
_RULES = 80
_LENGTH = 12
_STEPS = 4000
_TERMS = 2000
_BITS = 4000
_GAPS = 40
_PROOF = 100_000

# A factor is an operator that is no sum or product, and whether it is transposed.
# A monomial is the scalars and the factors of one product.


@dataclass(frozen=True)
class Multiple:
    """A premise between a left and a right factor, times a coefficient."""

    coefficient: Fraction
    scalars: tuple
    left: tuple
    premise: int
    right: tuple


@dataclass(frozen=True)
class Premise:
    """An equation with its Lean proof."""

    left: Operator
    right: Operator
    proof: str


class _TooLong(Exception):
    pass


def _add(target, key, value):
    total = target.get(key, 0) + value
    if total:
        target[key] = total
    else:
        target.pop(key, None)


def _scalars(*groups):
    return tuple(sorted((s for g in groups for s in g), key=str))


def polynomial(expr: Operator) -> dict:
    """The sum of products an expression stands for."""
    op = expr.op
    if op == "zero":
        return {}
    if op == "id":
        return {((), ()): Fraction(1)}
    if op in ("add", "sub"):
        result = dict(polynomial(expr.args[0]))
        for key, value in polynomial(expr.args[1]).items():
            _add(result, key, value if op == "add" else -value)
        return result
    if op == "mul":
        return _product(*map(polynomial, expr.args))
    if op == "solve":
        a, b = expr.args
        inverse = Operator("inv", (a,), a.codomain, a.domain)
        return _product({((), ((inverse, False),)): Fraction(1)}, polynomial(b))
    if op == "number":
        value = Fraction(expr.name)
        return {((), ()): value} if value else {}
    if op == "scale":
        weight, a = expr.args
        if weight.op == "number":
            factor, scalars = Fraction(weight.name), ()
        else:
            factor, scalars = Fraction(1), (Entry((weight,)),)
        result = {}
        for (others, word), value in polynomial(a).items():
            _add(result, (_scalars(scalars, others), word), factor * value)
        return result
    if op == "transpose":
        return _transposed(polynomial(expr.args[0]))
    return {((), ((expr, False),)): Fraction(1)}


def _product(a, b):
    if len(a) * len(b) > _TERMS:
        raise _TooLong
    result = {}
    for (s, x), p in a.items():
        for (t, y), q in b.items():
            _add(result, (_scalars(s, t), x + y), p * q)
    return result


def _transposed(a):
    return {
        (s, tuple((f, not t) for f, t in reversed(word))): value
        for (s, word), value in a.items()
    }


class _Search:
    def __init__(self, premises):
        self.premises = premises
        self.order = {}
        self.steps = 0
        self.rules = []
        for i, premise in enumerate(premises):
            equation = polynomial(premise.left)
            for key, value in polynomial(premise.right).items():
                _add(equation, key, -value)
            self.rule(equation, (Multiple(Fraction(1), (), (), i, ()),))

    def rank(self, key):
        """Longer products first, then by the order in which factors appeared."""
        scalars, word = key
        return (
            len(word),
            len(scalars),
            tuple(self.order.setdefault(f, len(self.order)) for f in word),
            tuple(map(str, scalars)),
        )

    def rule(self, equation, proof):
        """Add equation = 0, solved for its largest product."""
        equation, proof = self.reduce(equation, proof)
        if not equation:
            return
        lead = max(equation, key=self.rank)
        if lead[0] or not lead[1] or len(lead[1]) > _LENGTH:
            # Dividing by a symbolic scalar would need it to be nonzero.
            return
        value = equation[lead]
        rest = {k: v / value for k, v in equation.items() if k != lead}
        self.rules.append((lead[1], rest, _scaled(proof, 1 / value)))

    def reduce(self, equation, proof=()):
        """Rewrite with the rules. Subtracting the proofs keeps equation = proof."""
        equation, proof = dict(equation), list(proof)
        done = {}
        while equation:
            key = max(equation, key=self.rank)
            value = equation.pop(key)
            scalars, word = key
            found = self.match(word)
            if found is None:
                done[key] = value
                continue
            self.steps += 1
            if self.steps > _STEPS or len(proof) > _STEPS:
                raise _TooLong
            (_, rest, why), at, end = found
            left, right = word[:at], word[end:]
            for (s, middle), v in rest.items():
                _add(
                    equation, (_scalars(scalars, s), left + middle + right), -value * v
                )
            proof += _between(why, -value, scalars, left, right)
        return done, _merged(proof)

    def match(self, word):
        for rule in self.rules:
            size = len(rule[0])
            for at in range(len(word) - size + 1):
                if word[at : at + size] == rule[0]:
                    return rule, at, at + size
        return None

    def complete(self, done):
        """Compare the two ways to rewrite each overlap of two rules."""
        checked = 0
        while checked < len(self.rules) <= _RULES:
            if done():
                return True
            new = self.rules[checked]
            checked += 1
            for other in self.rules[:checked]:
                for first, second in ((new, other), (other, new)):
                    self.overlaps(first, second)
        return done()

    def overlaps(self, first, second):
        a, b = first[0], second[0]
        for size in range(1, min(len(a), len(b)) + 1):
            if a[len(a) - size :] != b[:size] or first is second and size == len(a):
                continue
            right, left = b[size:], a[: len(a) - size]
            # a * right and left * b are the same product.
            equation, proof = {}, []
            for (s, w), v in first[1].items():
                _add(equation, (s, w + right), v)
            for (s, w), v in second[1].items():
                _add(equation, (s, left + w), -v)
            proof += _between(first[2], 1, (), (), right)
            proof += _between(second[2], -1, (), left, ())
            self.rule(equation, proof)


def _scaled(proof, factor):
    return _between(proof, factor, (), (), ())


def _between(proof, factor, scalars, left, right):
    return [
        Multiple(
            m.coefficient * factor,
            _scalars(scalars, m.scalars),
            left + m.left,
            m.premise,
            m.right + right,
        )
        for m in proof
    ]


def _merged(proof):
    total = {}
    for m in proof:
        _add(total, (m.scalars, m.left, m.premise, m.right), m.coefficient)
    return [Multiple(v, s, a, i, b) for (s, a, i, b), v in total.items()]


def combination(left: Operator, right: Operator, premises) -> list[Multiple] | None:
    """Multiples of the premises that add up to left = right, if found."""
    found = first_combination([(left, right)], premises)
    return found and found[1]


def first_combination(equations, premises) -> tuple[int, list[Multiple]] | None:
    """The first of several equations that follows from the premises, and how."""
    found = None

    def proved():
        nonlocal found
        for i, goal in goals.items():
            rest, proof = search.reduce(goal)
            if not rest:
                found = i, _scaled(proof, -1)
                return True
        return False

    goals = {}
    for i, (left, right) in enumerate(equations):
        try:
            goal = polynomial(left)
            for key, value in polynomial(right).items():
                _add(goal, key, -value)
            goals[i] = goal
        except _TooLong:
            continue
    try:
        search = _Search(premises)
        search.complete(proved)
    except _TooLong:
        return None
    if found and any(
        max(abs(m.coefficient.numerator), m.coefficient.denominator).bit_length()
        > _BITS
        for m in found[1]
    ):
        return None
    return found


def inverses(*roots):
    """The operators whose inverses occur."""
    return tuple(
        dict.fromkeys(
            node.args[0]
            for root in roots
            for node in walk(root)
            if isinstance(node, Operator) and node.op in ("inv", "solve")
        )
    )


def word(factors) -> Operator | None:
    """The product of the factors, or None for the identity."""
    result = None
    for factor, transposed in factors:
        factor = factor.T if transposed else factor
        result = factor if result is None else result @ factor
    return result


def _factors(expr):
    if expr.op == "transpose" and expr.args[0].op in ("mul", "solve"):
        return [f.T for f in reversed(_factors(expr.args[0]))]
    if expr.op == "mul":
        return [f for a in expr.args for f in _factors(a)]
    if expr.op == "solve":
        a, b = expr.args
        return [Operator("inv", (a,), a.codomain, a.domain), *_factors(b)]
    return [expr]


def _mirrored(a, b):
    return a == b.T or b == a.T


_ZERO = Entry((Operator("number", (), ONE, ONE, "0"),))


class Signs:
    """Lean terms for positive operators, given proofs of the premises."""

    def __init__(self, premises: dict, emit):
        self.premises, self.emit = premises, emit
        self.found = {}

    def once(self, rule, expr):
        """Search for each proof once. Both rules try the other on the same parts."""
        key = rule.__name__, expr
        if key not in self.found:
            # An equation can lead back to the same operator.
            self.found[key] = None
            proof = rule(expr) or self.through_equations(rule, expr)
            # Proofs that repeat their parts can double in size with every step.
            if proof and len(proof) <= _PROOF:
                self.found[key] = proof
        return self.found[key]

    def through_equations(self, rule, expr):
        """The same property of an operator that a premise says is equal."""
        for p, proof in self.premises.items():
            if p.op != "=" or expr not in p.args:
                continue
            left, right = p.args
            other, step = (right, proof) if expr == left else (left, f"← {proof}")
            if found := self.once(rule, other):
                return f"(by rw [{step}]; exact {found})"
        return None

    def definite(self, expr) -> str | None:
        return self.once(self._definite, expr)

    def semidefinite(self, expr) -> str | None:
        return self.once(self._semidefinite, expr)

    def known(self, op, *args):
        return self.premises.get(Predicate(op, args))

    def weight(self, expr, op, relation):
        """A proof that a scalar is positive or nonnegative."""
        if expr.op == "number":
            value = Fraction(expr.name)
            if value > 0 or op == "≤" and value == 0:
                return f"(by norm_num : (0 : ℝ) {relation} {value})"
            return None
        return self.known(op, _ZERO, Entry((expr,)))

    def _definite(self, expr) -> str | None:
        if found := self.known("posdef", expr):
            return found
        match expr.op:
            case "id":
                return "Matrix.PosDef.one"
            case "inv":
                a = self.definite(expr.args[0])
                return a and f"(Matrix.PosDef.inv {a})"
            case "diagonal":
                w = self.known("positive_entries", expr.args[0])
                return w and f"(AxiomProof.diagonal_pos {w})"
            case "scale":
                a = self.definite(expr.args[1])
                w = a and self.weight(expr.args[0], "<", "<")
                return w and f"(Matrix.PosDef.smul {a} {w})"
            case "add":
                for rule, first, second in (
                    ("add_posSemidef", self.definite, self.semidefinite),
                    ("posSemidef_add", self.semidefinite, self.definite),
                ):
                    a = first(expr.args[0])
                    b = a and second(expr.args[1])
                    if b:
                        return f"(Matrix.PosDef.{rule} {a} {b})"
            case "mul":
                return self.congruence(expr, self.definite)
        return None

    def _semidefinite(self, expr) -> str | None:
        if found := self.known("possemidef", expr):
            return found
        if found := self.definite(expr):
            return f"(Matrix.PosDef.posSemidef {found})"
        match expr.op:
            case "zero":
                return "Matrix.PosSemidef.zero"
            case "inv":
                a = self.semidefinite(expr.args[0])
                return a and f"(Matrix.PosSemidef.inv {a})"
            case "scale":
                a = self.semidefinite(expr.args[1])
                w = a and self.weight(expr.args[0], "≤", "≤")
                return w and f"(Matrix.PosSemidef.smul {a} {w})"
            case "add":
                a = self.semidefinite(expr.args[0])
                b = a and self.semidefinite(expr.args[1])
                return b and f"(Matrix.PosSemidef.add {a} {b})"
            case "mul" | "solve":
                return self.congruence(expr, self.semidefinite)
        return None

    def congruence(self, expr, inside):
        """P.T @ A @ P for a positive A, however the product is grouped."""
        first, *middle, last = _factors(expr)
        if not _mirrored(first, last):
            return None
        inner = word([(f, False) for f in middle])
        if inner is None:
            inner = identity(last.codomain)
        proof = inside(inner)
        if not proof:
            return None
        # Without the operator, Lean would have to guess it from a nested proof.
        sign = "PosDef" if inside == self.definite else "PosSemidef"
        proof = f"(show Matrix.{sign} {self.emit(inner)} from {proof})"
        if inside == self.definite:
            # Only an injective P keeps the form positive.
            injective = self.injective(last)
            if not injective:
                return None
            term = f"Matrix.PosDef.conjTranspose_mul_mul_same {proof} {injective}"
        else:
            term = f"AxiomProof.congruence {proof} {self.emit(last)}"
        return f"(by simpa only [{_GROUPING}] using {term})"

    def injective(self, expr) -> str | None:
        """Stated, or from a premise G @ P = I for some G, as for orthonormal columns."""
        if found := self.known("injective", expr):
            return found
        for p, proof in self.premises.items():
            if p.op != "=" or not all(isinstance(a, Operator) for a in p.args):
                continue
            for one, product in (p.args, p.args[::-1]):
                *rest, last = _factors(product)
                if one.op != "id" or last != expr or not rest:
                    continue
                left = self.emit(word([(f, False) for f in rest]))
                equation = f"{left} * {self.emit(expr)} = 1"
                if one is p.args[0]:
                    proof = f"({proof}).symm"
                return (
                    "(AxiomProof.injective_of_left_inverse"
                    f" (show {equation} from by simpa only [{_GROUPING}] using {proof}))"
                )
        return None

    def unit(self, expr) -> str | None:
        if found := self.known("unit", expr):
            return found
        found = self.definite(expr)
        return found and f"(Matrix.PosDef.isUnit {found})"

    def nonnegative(self, expr) -> str | None:
        """That the entry of a 1 by 1 operator is at least 0."""
        if found := self.semidefinite(expr):
            return f"(Matrix.PosSemidef.diag_nonneg {found})"
        if expr.op == "add":
            a, b = map(self.nonnegative, expr.args)
            return a and b and f"(add_nonneg {a} {b})"
        return None


_GROUPING = (
    "Matrix.mul_assoc, Matrix.mul_one, Matrix.one_mul, "
    "Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose"
)
# Expands products over sums, moves scalars out and groups to the right.
_EXPAND = (
    f"{_GROUPING}, Matrix.mul_add, Matrix.add_mul, Matrix.mul_sub, Matrix.sub_mul,"
    " Matrix.mul_zero, Matrix.zero_mul, Matrix.mul_smul, Matrix.smul_mul,"
    " Matrix.conjTranspose_mul, Matrix.conjTranspose_add, Matrix.conjTranspose_sub,"
    " Matrix.conjTranspose_smul, Matrix.conjTranspose_one, Matrix.conjTranspose_zero,"
    " star_trivial, smul_add, smul_sub, smul_smul, smul_zero"
)
IMPORTS = "import Mathlib.Tactic.LinearCombination\nimport Mathlib.Tactic.Module\n"


def _equations(facts, signs, roots, emit):
    """The premises that are equations, also those about inverses and symmetry,
    with their transposes."""
    found = []
    for p, proof in facts.items():
        if p.op == "=" and all(isinstance(a, Operator) for a in p.args):
            found.append(Premise(*p.args, proof))
        if p.op == "=" and all(isinstance(a, Entry) for a in p.args):
            left, right = (a.args[0] for a in p.args)
            sides = f"(A := {emit(left)}) (B := {emit(right)})"
            found.append(Premise(left, right, f"(AxiomProof.of_entry {sides} {proof})"))
        if p.op in ("posdef", "possemidef"):
            a = p.args[0]
            found.append(
                Premise(a.T, a, f"(Matrix.{_FORMS[p.op]}.isHermitian {proof}).eq")
            )
    stated = [p.args[0] for p in facts if p.op in ("unit", "posdef")]
    for a in dict.fromkeys((*inverses(*roots), *stated)):
        if unit := signs.unit(a):
            inverse = Operator("inv", (a,), a.codomain, a.domain)
            one = identity(a.domain)
            size = f"((Matrix.isUnit_iff_isUnit_det _).mp {unit})"
            found += [
                Premise(a @ inverse, one, f"(Matrix.mul_nonsing_inv _ {size})"),
                Premise(inverse @ a, one, f"(Matrix.nonsing_inv_mul _ {size})"),
            ]
    turned = [
        Premise(p.left.T, p.right.T, f"(congrArg Matrix.conjTranspose {p.proof})")
        for p in found
    ]
    return found + turned


def _numbers(sides, emit):
    """Products that are 1 by 1 equal their transposes: x.T @ y is y.T @ x."""
    if any((e.domain, e.codomain) != (ONE, ONE) for e in sides):
        return []
    entry = "ext i j; rw [Subsingleton.elim i j]; exact star_trivial _"
    try:
        words = dict.fromkeys(w for e in sides for _, w in polynomial(e) if w)
    except _TooLong:
        return []
    products = [word(w) for w in words]
    return [
        Premise(p.T, p, f"(by {entry} : {emit(p.T)} = {emit(p)})") for p in products
    ]


_FORMS = {"posdef": "PosDef", "possemidef": "PosSemidef"}


def tactics(facts: dict, goals, emit) -> list[str]:
    """A tactic for each goal that follows from facts, premises with their proofs."""
    signs = Signs(facts, emit)
    found = []
    for goal in goals:
        proof = facts.get(goal)
        match goal.op:
            case _ if proof:
                pass
            case "unit":
                proof = signs.unit(goal.args[0])
            case "posdef":
                proof = signs.definite(goal.args[0])
            case "possemidef":
                proof = signs.semidefinite(goal.args[0])
            case "≤" if all(isinstance(a, Entry) for a in goal.args):
                if goal.args[0] == _ZERO:
                    proof = signs.nonnegative(goal.args[1].args[0])
                proof = proof or _order(goal, facts, signs, emit)
            case "=" if not any(type(a) is int or a.sort == INT for a in goal.args):
                found += _equation(goal, facts, signs, emit)
        if proof:
            found.append(f"exact {proof}")
    return list(dict.fromkeys(found))


def _equation(goal, facts, signs, emit):
    left, right = goal.args
    lead = ""
    if isinstance(left, Entry):
        # Equal 1 by 1 operators have equal entries.
        left, right = left.args[0], right.args[0]
        lead = "refine congrArg (fun Z : Matrix (Fin 1) (Fin 1) ℝ => Z 0 0) ?_; "
    premises = _equations(facts, signs, (goal, *facts), emit)
    premises += _numbers((left, right), emit)
    found = combination(left, right, premises)
    if found is None:
        return []
    return [f"({lead}{_combined(found, premises, emit)})"]


def _combined(found, premises, emit):
    """The tactic that adds up the multiples."""
    terms = []
    for m in found:
        proof = premises[m.premise].proof
        before, after = word(m.left), word(m.right)
        if before is not None or after is not None:
            product = "Z"
            if before is not None:
                product = f"{emit(before)} * {product}"
            if after is not None:
                product = f"({product}) * {emit(after)}"
            proof = f"(congrArg (fun Z => {product}) {proof})"
        weight = " * ".join([f"({m.coefficient} : ℝ)", *map(emit, m.scalars)])
        terms.append(f"({weight}) • {proof}")
    expand = f"(try simp only [{_EXPAND}]) <;> module"
    if not terms:
        return f"({expand})"
    return f"linear_combination (norm := ({expand})) {' + '.join(terms)}"


def _order(goal, facts, signs, emit) -> str | None:
    """a ≤ b, when b = a + gap for a gap that is at least 0."""
    small, large = (a.args[0] for a in goal.args)
    gaps = _gaps(goal, facts, signs, emit)
    premises = _equations(facts, signs, (goal, *facts), emit)
    premises += _numbers((small, large, *gaps), emit)
    sums = [(large, small + gap) for gap in gaps]
    found = first_combination(sums, premises)
    if found is None:
        return None
    i, multiples = found
    gap, sign = list(gaps.items())[i]
    sides = f"(A := {emit(small)}) (B := {emit(large)}) (G := {emit(gap)})"
    equation = f"(by {_combined(multiples, premises, emit)})"
    return f"(AxiomProof.le_of_gap {sides} {equation} {sign})"


def _gaps(goal, facts, signs, emit) -> dict:
    """Scalars that are at least 0, with proofs: parts of the sums in the goal and
    in the known equations, and the gaps in known inequalities."""
    found = {zero(ONE, ONE): "le_rfl"}
    known = {}
    for p, proof in ((goal, None), *facts.items()):
        if p.op not in ("=", "≤", "<") or not all(
            isinstance(a, (Entry, Operator)) for a in p.args
        ):
            continue
        sides = [a.args[0] if isinstance(a, Entry) else a for a in p.args]
        if any((e.domain, e.codomain) != (ONE, ONE) for e in sides):
            continue
        for part in dict.fromkeys(x for e in sides for x in _parts(e)):
            if part not in found and (sign := signs.nonnegative(part)):
                found[part] = sign
        if proof and p.op != "=":
            a, b = sides
            rule = "gap_nonneg" if p.op == "≤" else "gap_pos_nonneg"
            types = f"(A := {emit(a)}) (B := {emit(b)})"
            known[b - a] = f"(AxiomProof.{rule} {types} {proof})"
    found.update(known)
    for (a, p), (b, q) in islice(combinations(known.items(), 2), _GAPS):
        found[a + b] = f"(add_nonneg {p} {q})"
    return found


def _parts(expr):
    """A sum and the parts it is a sum of."""
    yield expr
    if expr.op in ("add", "sub"):
        for a in expr.args:
            yield from _parts(a)
