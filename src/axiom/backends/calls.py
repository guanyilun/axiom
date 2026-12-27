"""Build a Lean unit for a strict tape with explicit program dependencies."""

from .. import ops
from ..core import Let, mappable, obligations
from ..helpers import Call
from .lean import (
    SUM_ALGEBRA,
    _sort,
    _term,
    binders,
    branch_proofs,
    complex_proofs,
    definitions,
    domain_tactic,
    entrywise_proofs,
    function_proofs,
    given_equations,
    imports_for,
    matrix_proofs,
    row_sum_proofs,
    size_arguments,
    with_function_imports,
)


def bindings(body):
    while isinstance(body, Let):
        yield body.var, body.value
        body = body.body
    yield None, body


def composed(step, names):
    """Emit each tape binding once. Only helper specifications are unfolded."""
    inputs = step.source.inputs
    params, args = binders(inputs)
    env = {v: f"x{i}" for i, v in enumerate(inputs)}
    parts = [imports_for(inputs), "import Mathlib.Tactic.Ring\n"]
    sums = ""
    if any(mappable(x.sort) for x in inputs):
        congruence = (
            f"((try simp only [Pi.pow_apply] at *) <;> congr 1 <;> {SUM_ALGEBRA})"
        )
        sums = f" | {SUM_ALGEBRA} | {congruence}"
    domain, proof, rules = [], [], []
    for i, (var, value) in enumerate(bindings(step.source.body)):
        name = f"step{i}"
        if isinstance(value, Call):
            dep = value.helper.contract
            ns = names[dep]
            actuals = size_arguments(dep.source.inputs)
            actuals += "".join(f" ({_term(x, env)})" for x in value.arguments)
            term = f"{ns}.P0.result{actuals}"
            guard = f"{ns}.G0.result{actuals}"
            defined = f"{ns}.P0.defined{actuals}"
            domain.append(f"({guard} ∧ {defined})")
            simp = ", ".join([f"{ns}.G0.result", *rules])
            proof.append(f"""  have guard{i} : {guard} := by
    simp only [{simp}] at hg ⊢ <;>
      first | trivial | exact hg | grind
  have call{i} := {ns}.programCorrect{actuals} guard{i}
  have valid{i} : {guard} ∧ {defined} := ⟨guard{i}, call{i}.1⟩
  have eq{i} : {name}{args} = {ns}.P1.result{actuals} := call{i}.2.2
""")
            rules.extend([f"eq{i}", f"{ns}.P1.result"])
        else:
            domain.extend(_term(g, env) for g in obligations(value))
            term = _term(value, env)
            rules.append(name)
        parts.append(
            f"noncomputable def {name} {params} : {_sort(value.sort)} := {term}\n"
        )
        if var is not None:
            env[var] = f"({name}{args})"
    conditions = " ∧ ".join(domain) or "True"
    simplify = ", ".join(dict.fromkeys(rules))
    # Facts of the functions in the programs, for definedness and the value.
    text = "".join(parts) + conditions + definitions(step.target.body, inputs)
    given = given_equations(definitions(step.guard, inputs), text)
    text += given
    domain_alt = f" | {domain_tactic(ops.lemmas_for(text), text)}"
    sums += (
        row_sum_proofs(text)
        + function_proofs(text)
        + branch_proofs(text)
        + entrywise_proofs(text)
    )
    sums += matrix_proofs(text)
    sums += complex_proofs(text, sums)
    parts.append(f"""
namespace P0
def defined {params} : Prop := {conditions}
noncomputable def result {params} : {_sort(step.source.body.sort)} := {name}{args}
end P0
namespace P1
{definitions(step.target.body, inputs)}end P1
namespace G0
{definitions(step.guard, inputs)}end G0
theorem programCorrect {params} (hg : G0.result{args}) :
    P0.defined{args} ∧ P1.defined{args} ∧ P0.result{args} = P1.result{args} := by
  unfold G0.result at hg
{given}{"".join(proof)}  unfold P0.defined P1.defined P0.result P1.result
  refine ⟨?_, ?_, ?_⟩
  · repeat' first | assumption | apply And.intro
    all_goals first | trivial | (simp_all only [{simplify}] <;> grind){domain_alt}
  · first | trivial | (simp_all only [{simplify}] <;> grind){domain_alt} | grind
  · simp only [{simplify}] <;>
      first | rfl | (funext i; ring1) | (apply Finset.sum_congr rfl; intro i _; ring1) | ring1{sums} | grind
#print axioms programCorrect
""")
    return with_function_imports("".join(parts))


def callees(step):
    return tuple(
        dict.fromkeys(
            v.helper.contract
            for _, v in bindings(step.source.body)
            if isinstance(v, Call)
        )
    )


def split_imports(source):
    imports = []
    while source.startswith("import "):
        line, _, source = source.partition("\n")
        imports.append(line)
    return imports, source


def assemble(root, standalone):
    """Check the transitive dependency graph in one self-contained Lean file."""
    names, imports, units = {}, {}, []

    def visit(step):
        calls = callees(step)
        for dep in calls:
            if dep not in names:
                body = visit(dep)
                name = f"Helper{len(names)}"
                names[dep] = name
                units.append(f"namespace {name}\n{body}\nend {name}\n")
        source = composed(step, names) if calls else standalone(step)
        lines, body = split_imports(source)
        imports.update(dict.fromkeys(lines))
        return body

    main = visit(root)
    return "\n".join(imports) + "\n" + "".join(units) + main, names
