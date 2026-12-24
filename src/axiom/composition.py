"""Compose existing scalar Lean proofs against independently lowered definitions."""

from dataclasses import replace
from importlib.resources import files

from .backends.lean import definitions
from .core import BOOL, REAL, Constant, Require, Var, obligations
from .frontends.python import lower, lower_calls
from .lean import Report, run_lean
from .real_proofs import IMPORTS
from .theorem import Theorem


def _unit(name, body):
    return f"namespace {name}\n{body}\nend {name}\n"


def _implementation(impl, x, helpers):
    """Keep the actual helper body and its guard at each call, even unused ones."""
    calls = []

    def expand(callee, formal, actual):
        if callee not in helpers:
            raise ValueError("missing checked implementation dependency")
        guard = callee.__axiom_requires__
        body = lower(callee, (formal,))
        if guard is not None:
            body = Require(lower(guard, (formal,)), body)
        calls.append((actual, callee, guard is not None))
        return body

    return lower_calls(impl, (x,), expand), calls


def _child_proof(name, proof):
    if not proof.source.startswith(IMPORTS):
        raise ValueError("unexpected scalar proof header")
    return _unit(name, proof.source.removeprefix(IMPORTS))


def _certificate(claim, spec_proof, impl_proof, helpers):
    """Return None outside the single-input scalar fragment."""
    x, r = Var("input", REAL), Var("result", REAL)
    impl = claim.implementation
    try:
        spec = lower(claim.spec, (x,))
        code, calls = _implementation(impl, x, helpers)
        post = lower(claim.ensures, (x, r))
        domain = lower(claim.requires, (x,)) if claim.requires else Constant(True, BOOL)
        guard = (
            lower(impl.__axiom_requires__, (x,))
            if impl.__axiom_requires__
            else Constant(True, BOOL)
        )
    except (ValueError, TypeError):
        # Unsupported calls, arrays and extra arguments use the original route.
        return None
    if spec.sort is not REAL or code.sort is not REAL or post.sort is not BOOL:
        return None
    if (
        domain.sort is not BOOL
        or guard.sort is not BOOL
        or obligations(domain)
        or obligations(guard)
    ):
        return None

    parts = [IMPORTS, files("axiom").joinpath("proofs/Transfer.lean").read_text()]
    for name, expr in [
        ("Reference", spec),
        ("Implementation", code),
        ("Domain", domain),
        ("Guard", guard),
    ]:
        parts.append(_unit(name, definitions(expr, (x,))))
    parts.append(_unit("Post", definitions(post, (x, r))))
    parts.append(_child_proof("SpecProof", spec_proof))
    parts.append(_child_proof("ImplProof", impl_proof))
    applications = []
    helper_names = {fn: f"Helper{i}" for i, fn in enumerate(helpers)}
    for fn, child in helpers.items():
        parts.append(_child_proof(helper_names[fn], child))
    for i, (actual, callee, guarded) in enumerate(calls):
        parts.append(_unit(f"Arg{i}", definitions(actual, (x,))))
        premise = f" (by unfold Arg{i}.result; grind)" if guarded else ""
        applications.append(
            f"  have call{i} := {helper_names[callee]}.realProof (Arg{i}.result x){premise}\n"
            f"  try unfold Arg{i}.result at call{i}\n"
        )

    spec_args = "x hd" if claim.requires else "x"
    impl_args = "x hg" if impl.__axiom_requires__ else "x"
    parts.append(f"""
theorem implementationCorrect (x : ℝ) (hg : Guard.result x) :
    Implementation.defined x ∧ Reference.defined x ∧
    Implementation.result x = Reference.result x := by
  have h := ImplProof.realProof {impl_args}
  unfold Guard.result at hg
{"".join(applications)}  unfold Implementation.defined Reference.defined Implementation.result Reference.result
  grind

theorem referenceCorrect (x : ℝ) (hd : Domain.result x) :
    Guard.result x ∧ Reference.defined x ∧
    Post.defined x (Reference.result x) ∧ Post.result x (Reference.result x) := by
  have h := SpecProof.realProof {spec_args}
  unfold Domain.result at hd
  unfold Guard.result Reference.defined Post.defined Post.result Reference.result
  grind

theorem certified (x : ℝ) (hd : Domain.result x) :
    Implementation.defined x ∧ Post.defined x (Implementation.result x) ∧
    Post.result x (Implementation.result x) := by
  have covers := fun y hy => (referenceCorrect y hy).1
  have refines := fun y hy => (implementationCorrect y hy).2.2
  exact ⟨(implementationCorrect x (covers x hd)).1,
    transfer Domain.result Guard.result Implementation.result Reference.result
      (fun y z => Post.defined y z ∧ Post.result y z)
      covers refines (fun y hy => (referenceCorrect y hy).2.2) x hd⟩
#print axioms certified
""")
    # Child proofs may bring imports of their own (functions, tactics); Lean
    # takes imports only at the top of the file.
    lines = "\n".join(parts).splitlines(keepends=True)
    imports = dict.fromkeys(line for line in lines if line.startswith("import "))
    return "".join(imports) + "".join(
        line for line in lines if not line.startswith("import ")
    )


def compose_scalar(claim: Theorem, proof: Report, cache: dict, children) -> Report:
    """Require successful replay for supported transfers, keeping child evidence."""
    (impl_proof,) = proof.steps
    helpers = dict(zip(children, impl_proof.steps, strict=True))
    source = _certificate(claim, proof, impl_proof, helpers)
    if source is None:
        return proof
    key = ("certified", source)
    checked = cache.get(key)
    reused = checked is not None
    if checked is None:
        checked = run_lean(source, "certified")
        if checked.status == "PROVED":
            cache[key] = checked
    return replace(
        checked,
        scope="implementation_property",
        steps=proof.steps,
        obligations=proof.obligations,
        dependencies=proof.dependencies,
        assumptions=proof.assumptions,
        reused=reused,
        composition_checked=checked.status == "PROVED",
    )
