"""First moments on one arbitrary probability space, checked by Lean."""

import ast
import inspect
from collections.abc import Callable
from dataclasses import dataclass, replace

from .array_ops import comparison_text as _comparison
from .equivalence import (
    Real,
    Vector,
    _annotation,
    _lower,
    _program,
    _shapes,
    _validate,
)
from .lean import Report, run_lean
from .program import Program
from .series import Series


@dataclass(frozen=True)
class Random:
    """An integrable input, componentwise for vectors."""

    shape: object

    def __class_getitem__(cls, shape):
        return cls(shape)


def expect(value):
    """Expectation over the shared outcome in a theorem."""
    raise TypeError("expect is symbolic and only available inside a theorem")


def assume(condition):
    """Declare a hypothesis in a theorem."""
    raise TypeError("assume is symbolic and only available inside a theorem")


@dataclass(frozen=True)
class MomentClaim:
    body: Callable
    reference: Callable | None = None
    implementation: Program | None = None
    guard: Program | None = None

    def on(self, implementation, *, against, requires=None):
        """Transfer the expected value of a direct spec call to a frozen program."""
        if not isinstance(implementation, Program):
            raise TypeError("expected a frozen Program")
        if not getattr(against, "__axiom_spec__", False):
            raise TypeError("against must be an @ax.spec function")
        if requires is not None and not isinstance(requires, Program):
            raise TypeError("requires must be a predicate Program")
        return replace(
            self, implementation=implementation, reference=against, guard=requires
        )


def theorem(body):
    """Declare a first-moment claim without executing its Python body."""
    if not inspect.isfunction(body):
        raise TypeError("expected a theorem function")
    return MomentClaim(body)


def _input(annotation):
    if isinstance(annotation, str):
        node = ast.parse(annotation, mode="eval").body
        if isinstance(node, ast.Subscript) and ast.unparse(node.value) in (
            "Random",
            "ax.Random",
            "axiom.Random",
        ):
            annotation = Random(_annotation(ast.unparse(node.slice)))
    random = isinstance(annotation, Random)
    shape = _annotation(annotation.shape if random else annotation)
    if shape not in (Real, Vector["n"]):
        raise ValueError("moment theorems support Real and Vector['n']")
    return shape, random


class _Moments:
    def __init__(self, reference):
        self.reference = reference
        self.arguments = ()
        self.premises = []
        self.integrable = []
        self.params = []
        self.noise = []
        self.vector = False

    def variable(self, index, annotation):
        shape, random = _input(annotation)
        name = f"x{index}"
        vector = bool(shape.dims)
        self.vector |= vector
        typ = "Fin n → ℝ" if vector else "ℝ"
        if random:
            typ = "Ω → " + typ
            term = f"(({name} ω) i)" if vector else f"({name} ω)"
            prefix = "∀ i : Fin n, " if vector else ""
            self.premises.append(f"{prefix}Integrable (fun ω => {term}) μ")
            self.noise.append(f"h{len(self.premises) - 1}")
        self.params.append(f"({name} : {typ})")
        value = f"({name} ω)" if random else name
        return Series.variable(value) if vector else value

    def moment(self, value, operator, rhs, premise):
        vector = isinstance(value, Series)
        prefix = "∀ i : Fin n, " if vector else ""
        term = value.expression if vector else value
        if isinstance(rhs, Series) and vector:
            rhs = rhs.expression
        if not isinstance(term, str) or not isinstance(rhs, str):
            raise TypeError("incompatible expectation shapes")
        if "ω" in rhs:
            raise ValueError("the target of an expectation must be deterministic")
        defined = f"{prefix}Integrable (fun ω => {term}) μ"
        if premise:
            if defined not in self.premises:
                raise ValueError("mean assumptions must refer to a Random input")
        else:
            if self.reference is not None and vector:
                raise TypeError("moment transfer requires a scalar estimator")
            self.conclusion = (term, operator, rhs)
            self.integrable.append(defined)
        return prefix + _comparison(f"(∫ ω, {term} ∂μ)", operator, rhs)


def _compile(body, reference=None):
    ctx = _Moments(reference)
    labels, _ = _program(body)
    values = [
        ctx.variable(i, body.__annotations__.get(k)) for i, k in enumerate(labels)
    ]
    if not ctx.noise:
        raise ValueError("expected a Random input")
    obligations = []

    def lower(fn, args, trail):
        def call(child, actual):
            if not getattr(child, "__axiom_spec__", False) or child in trail:
                raise ValueError("theorems may only call nonrecursive specs")
            _, shapes = _shapes(child)
            for value, shape in zip(actual, shapes, strict=True):
                _validate(value, shape)
            return lower(child, actual, trail | {child})

        root = fn is body
        return _lower(
            fn,
            args,
            call,
            obligations,
            {},
            predicate=root,
            probability=ctx if root else None,
        )

    result = lower(body, values, set())
    if any("ω" in p and "Integrable" not in p and "∫" not in p for p in ctx.premises):
        raise ValueError("random assumptions require ax.expect")
    if any("ω" in g for g in obligations):
        raise ValueError("random denominators are unsupported")
    return ctx, list(dict.fromkeys(obligations)), result


_HEADER = """import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
open MeasureTheory
set_option autoImplicit false

lemma addInt {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} {f g : Ω → ℝ}
    (hf : Integrable f μ) (hg : Integrable g μ) :
    Integrable (fun ω => f ω + g ω) μ := hf.add hg

set_option maxHeartbeats 1000000 in
"""
_SPACE = "{Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]"


def _binders(ctx):
    params = (["(n : ℕ)"] if ctx.vector else []) + ctx.params
    params += [f"(h{i} : {p})" for i, p in enumerate(ctx.premises)]
    return _SPACE + "\n    " + "\n    ".join(params)


def _source(ctx, obligations, result):
    goals = obligations + ctx.integrable + [result]
    statement = " ∧\n    ".join(f"({g})" for g in goals)
    source = _HEADER + "theorem momentProof " + _binders(ctx) + " :\n    " + statement
    holes = ", ".join("?_" for _ in goals)
    source += f" := by\n  refine ⟨{holes}⟩\n"
    for _ in obligations:
        source += "  · first | assumption | positivity | linarith\n"
    rules = [
        "assumption",
        *(f"apply {h}" for h in ctx.noise),
        "apply integrable_const",
        "apply Integrable.div_const",
        "apply integrable_finsetSum",
        "intro _",
        "apply Integrable.const_mul",
        "apply Integrable.mul_const",
        "apply addInt",
        "apply Integrable.sub'",
    ]
    solve = "repeat' first | " + " | ".join(rules)
    source += f"  · {solve}\n"
    simp = [
        "integral_div",
        "integral_finsetSum",
        "integral_const_mul",
        "integral_mul_const",
        "integral_add",
        "integral_sub",
    ]
    simp.extend(f"h{i}" for i, p in enumerate(ctx.premises) if "∫" in p)
    source += f"""  · try intro i
    simp (disch := ({solve}; done)) [{", ".join(simp)}]
"""
    for i, p in enumerate(ctx.premises):
        if p.startswith("(0 : ℝ) < "):
            source += f"    all_goals try rw [div_eq_iff (ne_of_gt h{i})]\n"
    return (
        source
        + """    all_goals try simp only [Finset.mul_sum, Finset.sum_mul]
    all_goals try (apply Finset.sum_congr rfl; intro i _)
    all_goals first | ring1 | linarith
#print axioms momentProof
"""
    )


def _check(source, theorem, scope, premises, cache):
    key = (theorem, source)
    if cache is not None and key in cache:
        return replace(cache[key], reused=True)
    proof = replace(run_lean(source, theorem), scope=scope, assumptions=premises)
    if cache is not None and proof.status == "PROVED":
        cache[key] = proof
    return proof


def verify_moment(claim, cache=None, artifact_dir=None):
    scope = "first_moment" if claim.implementation is None else "implementation_moment"
    try:
        ctx, obligations, result = _compile(claim.body, claim.reference)
        source = _source(ctx, obligations, result)
        premises = ("IsProbabilityMeasure μ", *ctx.premises)
        if claim.implementation is not None:
            from .moment_transfer import transfer

            return transfer(
                claim, ctx, obligations, source, premises, cache, artifact_dir
            )
    except (ValueError, TypeError, SyntaxError, OSError, OverflowError) as exc:
        return Report("UNSUPPORTED", "", str(exc), scope=scope)
    return _check(source, "momentProof", scope, premises, cache)
