"""Translate a contract to a closed theorem. External names are validated before emission."""

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from .contracts import Contract, ExternalLaw, Int, walk
from .core import ONE, DirectSum, Entry, Operator
from .lemmas import Using, instances
from .libraries import LeanEnvironment, lake_executable
from .operator_algebra import IMPORTS, tactics

# Lemmas may give the facts that other lemmas need.
_ROUNDS = 3


def _lean_project() -> Path:
    """Use an explicitly selected project, or this editable checkout."""
    configured = os.environ.get("AXIOM_LEAN_PROJECT")
    if configured:
        project = Path(configured).expanduser().resolve()
    else:
        source = Path(__file__).resolve().parent.parent
        if source.name != "src" or not (source.parent / "pyproject.toml").is_file():
            raise RuntimeError(
                "Set AXIOM_LEAN_PROJECT to a trusted Lake project with mathlib "
                "before requesting Lean verification."
            )
        project = source.parent
    if not any(
        (project / name).is_file() for name in ("lakefile.toml", "lakefile.lean")
    ):
        raise RuntimeError(f"No Lake project in {project}. Check AXIOM_LEAN_PROJECT.")
    return project


def _proof_context(project=None):
    """Track project selection and pins without requiring Lean for source checks."""
    try:
        root = project or _lean_project()
    except RuntimeError:
        # Unsupported source should still receive its ordinary diagnostic.
        # An actual proof attempt will report the configuration error.
        return None
    pins = ("lean-toolchain", "lakefile.lean", "lakefile.toml", "lake-manifest.json")
    return (
        root,
        tuple(
            p.read_bytes() if p.is_file() else None for p in map(root.joinpath, pins)
        ),
        shutil.which("lake"),
        os.environ.get("ELAN_TOOLCHAIN"),
        os.environ.get("LEAN_PATH"),
    )


def translate(
    c,
    *,
    applications=(),
    derived=(),
    hints=(),
    using=None,
    binding=None,
    with_assumptions=False,
):
    lemmas = {}
    declarations = []
    for step in applications:
        key = (step.lemma, step.derived)
        if key not in lemmas:
            label = f"rewriteLemma{len(lemmas)}"
            _, declaration, dims = _declaration(step.lemma, label, derived=step.derived)
            lemmas[key] = (label, dims)
            declarations.append(declaration)
    premises = []
    imports, theorem, _ = _declaration(
        c,
        "program",
        replay=applications,
        lemmas=lemmas,
        derived=derived,
        hints=hints,
        premises_out=premises,
        using=using,
        binding=binding,
    )
    checks = "".join(f"#check @_root_.{hint}\n" for hint in hints)
    theorem = checks + "".join(declarations) + theorem
    source = f"{imports}\n\n{theorem}#print axioms program\n"
    return (source, tuple(premises)) if with_assumptions else source


def matrix_library():
    return (
        f"{IMPORTS}import Mathlib.Data.Matrix.ColumnRowPartitioned\n"
        "import Mathlib.Algebra.Order.Star.Real\n"
        + Path(__file__).with_name("MatrixProofs.lean").read_text()
    )


def _declaration(
    c,
    name,
    calls=(),
    dimensions=(),
    proofs=(),
    *,
    abstract=False,
    composition=None,
    replay=(),
    lemmas=None,
    derived=(),
    definition=False,
    witness=None,
    laws=(),
    binding=None,
    hints=(),
    premises_out=None,
    using=None,
):
    names = {x: f"x{i}" for i, x in enumerate(c.inputs)}
    dims = {}

    def space(s):
        if s == ONE:
            return "(Fin 1)"
        if isinstance(s, DirectSum):
            return f"({space(s.left)} ⊕ {space(s.right)})"
        return "(Fin " + dims.setdefault(s, f"d{len(dims)}") + ")"

    def typ(e):
        if isinstance(e, Int):
            return "Int"
        return f"Matrix {space(e.codomain)} {space(e.domain)} ℝ"

    def emit(e, hole=None):
        if hole == ():
            return "z"

        def child(i):
            path = hole[1:] if hole and hole[0] == i else None
            return emit(e.args[i], path)

        if type(e) is int:
            return f"({e} : Int)"
        if isinstance(e, Entry):
            if e.args[0].op == "number" and not hole:
                return f"({e.args[0].name} : ℝ)"
            return f"({child(0)} 0 0)"
        if e in names:
            return names[e]
        if isinstance(e, Int):
            op = {"+": "+", "-": "-", "%": "%"}[e.name]
            return f"({child(0)} {op} {child(1)})"
        if e.op in ("zero", "id"):
            return f"({int(e.op == 'id')} : {typ(e)})"
        if e.op == "number":
            return f"(Matrix.of (fun _ _ => {e.name}) : {typ(e)})"
        a, *rest = map(child, range(len(e.args)))
        if e.op == "scale":
            weight = f"({a} 0 0)"
            if e.args[0].op == "number" and (hole is None or hole[0] != 0):
                weight = f"({e.args[0].name} : ℝ)"
            return f"({weight} • {rest[0]})"
        if e.op == "diagonal":
            return f"(Matrix.diagonal (fun i => {a} i 0))"
        if e.op in ("scale_rows", "scale_cols"):
            rule = "scaleRows" if e.op == "scale_rows" else "scaleCols"
            return f"(AxiomProof.{rule} {a} {rest[0]})"
        if e.op == "transpose":
            return f"({a})ᴴ"
        if e.op == "inv":
            return f"({a})⁻¹"
        if e.op == "solve":
            return f"(({a})⁻¹ * {rest[0]})"
        if e.op == "columns":
            return f"(Matrix.fromCols {a} {rest[0]})"
        op = {"mul": "*", "add": "+", "sub": "-"}[e.op]
        return f"({a} {op} {rest[0]})"

    def prop(p):
        a, *rest = map(emit, p.args)
        if p.op == "positive_entries":
            return f"(∀ i, (0 : ℝ) < {a} i 0)"
        if p.op == "posdef":
            return f"Matrix.PosDef {a}"
        if p.op == "possemidef":
            return f"Matrix.PosSemidef {a}"
        if p.op == "injective":
            return f"Function.Injective (Matrix.mulVec {a})"
        if p.op == "unit":
            return f"IsUnit {a}"
        op = {"=": "=", "≤": "≤", "<": "<"}[p.op]
        return f"{a} {op} {rest[0]}"

    params = [f"({v} : {typ(x)})" for x, v in names.items()]
    # Pass external laws explicitly, before ordinary preconditions. Abstract
    # composition modules see only helper contracts, never these hypotheses.
    for i, law in enumerate(laws):
        premises = "".join(f"{prop(p)} → " for p in law.requires)
        conclusions = " ∧ ".join(map(prop, law.ensures))
        params.append(f"(law{i} : {premises}{conclusions})")
    rewrites = []
    pending = []
    regroup = []
    for i, p in enumerate((*c.requires, *derived)):
        if i < len(c.requires):
            if premises_out is not None:
                premises_out.append(prop(p))
            params.append(f"(h{i} : {prop(p)})")
        else:
            # A proposed fact is a local proof, never a new theorem parameter.
            pending.append((i, prop(p), len(rewrites)))
        if (
            p.op in ("unit", "=")
            and isinstance(p.args[0], Operator)
            and p.args[0].op == "mul"
        ):
            left, right = map(emit, p.args[0].args)
            regroup.append((len(rewrites), f"← Matrix.mul_assoc {left} {right}"))
        if p.op == "unit":
            a = emit(p.args[0])
            for lemma in [
                "mul_nonsing_inv",
                "nonsing_inv_mul",
                "mul_nonsing_inv_cancel_left",
                "nonsing_inv_mul_cancel_left",
            ]:
                extra = " _" if lemma.endswith("_left") else ""
                rewrites.append(
                    f"Matrix.{lemma} {a}{extra} ((Matrix.isUnit_iff_isUnit_det _).mp h{i})"
                )
        elif p.op == "=":
            rewrites.append(f"h{i}")
    if abstract:
        for i, call in enumerate(calls):
            names[call.result] = f"r{i}"
            params.append(f"(r{i} : {typ(call.result)})")
            required = proofs[call.index].target.requires
            guards = call.guards[-len(required) :] if required else ()
            implication = " → ".join(
                [*(prop(p) for p in guards), " ∧ ".join(map(prop, call.ensures))]
            )
            params.append(f"(spec{i} : {implication})")
    goals = [prop(p) for p in c.defined + c.ensures]
    matrices = any(
        isinstance(x, Operator)
        for root in (*c.inputs, *c.requires, c.output, *c.ensures, *derived)
        for x in walk(root)
    )
    if matrices:
        imports = "import Mathlib.LinearAlgebra.Matrix.PosDef\nimport Mathlib.Data.Matrix.ColumnRowPartitioned\nopen Matrix"
        standard = [
            "Matrix.mul_assoc",
            "Matrix.mul_add",
            "Matrix.conjTranspose_mul",
            "Matrix.conjTranspose_add",
            "Matrix.conjTranspose_sub",
            "Matrix.conjTranspose_conjTranspose",
            "Matrix.mul_one",
            "Matrix.one_mul",
            "Matrix.mul_zero",
            "Matrix.zero_mul",
            "sub_self",
            "add_comm",
        ]
        search = None
        scaling = any(
            isinstance(x, Operator) and x.op in ("scale_rows", "scale_cols")
            for root in (*c.requires, c.output, *c.ensures, *derived)
            for x in walk(root)
        )
        if (
            scaling
            or proofs
            or any(step.derived for step in replay)
            or any(
                p.op
                in ("posdef", "possemidef", "injective", "positive_entries", "≤", "<")
                for p in (*c.requires, *c.ensures, *derived)
            )
        ):
            imports = matrix_library()
            rules = (
                "Matrix.PosDef.isUnit",
                "Matrix.PosDef.conjTranspose_mul_mul_same",
                "Matrix.PosDef.isHermitian",
                "AxiomProof.diagonal_pos",
            )
            search = "repeat' first | assumption" + "".join(
                f" | apply {rule}" for rule in rules
            )

        def automation(size):
            available = [*rewrites[:size], *standard]
            tactic = (
                "first | assumption | rfl | (solve | simp ["
                + ", ".join(available)
                + "]) | omega"
            )
            # Expose products named in hypotheses before global reassociation
            # changes their grouping, e.g. a left inverse applied to a vector.
            if size:
                local = [r for i, r in regroup if i < size]
                local.extend(rewrites[:size])
                local.extend(
                    [
                        "Matrix.one_mul",
                        "Matrix.mul_one",
                        "Matrix.mul_zero",
                        "sub_zero",
                        "sub_self",
                    ]
                )
                tactic = (
                    f"first | (solve | simp only [{', '.join(local)}]) | ({tactic})"
                )
            if search:
                tactic = f"first | (solve | {search}) | ({tactic})"
            if scaling:
                tactic = (
                    "first | (solve | simp only [AxiomProof.scaleRows_eq, "
                    "AxiomProof.scaleCols_eq, Matrix.mul_assoc] at * <;> assumption) | ("
                    + tactic
                    + ")"
                )
            return tactic
    else:
        imports = "import Std"

        def automation(size):
            return "omega"

    if definition:
        body = emit(c.output)
        domain = " ∧ ".join(map(prop, (*c.requires, *c.defined))) or "True"
        variables = [f"({d} : ℕ)" for d in dims.values()] + params[: len(c.inputs)]
        args = " ".join(variables)
        return (
            imports,
            (
                f"noncomputable def {name} {args} := {body}\n"
                f"def {name}Domain {args} : Prop := {domain}\n"
            ),
            tuple(dims),
        )

    def searched(goals, facts, tactic):
        """Try the proofs found from these premises first."""
        nonlocal imports
        direct = tactics(facts, goals, emit) if matrices else ()
        if not direct:
            return tactic
        if any("AxiomProof." in t for t in direct):
            imports = matrix_library()
        elif not imports.startswith(IMPORTS):
            imports = IMPORTS + imports
        return " | ".join(["first", *(f"({t})" for t in direct), f"({tactic})"])

    declarations, stated, numbers = [], {}, count()

    def apply_lemmas(goals, facts):
        """Add uses of the lemmas as facts, until the search proves every goal.
        Returns the lines for the uses that the proofs refer to."""
        nonlocal imports
        if using is None or not (using.lemmas and matrices):
            return [], facts
        lines = {}
        facts = dict(facts)
        for _ in range(_ROUNDS):
            open_goals = [g for g in goals if not tactics(facts, [g], emit)]
            if not open_goals:
                break
            before = len(lines)
            for use in instances(using, open_goals, facts):
                if facts.keys() >= set(use.ensures):
                    continue
                proofs = []
                for p in use.requires:
                    found = tactics(facts, [p], emit)
                    if not found:
                        break
                    proofs.append(f"(by first | {' | '.join(f'({t})' for t in found)})")
                else:
                    label = f"use{next(numbers)}"
                    lines[label] = use, proofs
                    for i, p in enumerate(use.ensures):
                        last = i == len(use.ensures) - 1
                        facts.setdefault(p, label + ".2" * i + ("" if last else ".1"))
            if len(lines) == before:
                break
        found = tactics(facts, goals, emit)
        needed, queue = set(), [*found]
        for text in queue:
            for label in re.findall(r"\buse\d+\b", text):
                if label not in needed:
                    needed.add(label)
                    queue.extend(lines[label][1])
        result = []
        for label, (use, proofs) in lines.items():
            if label not in needed:
                continue
            using.used.append(use.statement)
            if use.statement not in stated:
                lemma = f"{using.prefix}{len(stated)}"
                _, text, spaces = _declaration(
                    use.statement.contract,
                    lemma,
                    derived=use.statement.steps,
                    binding=use.statement.proof,
                )
                stated[use.statement] = lemma, spaces
                declarations.append(text)
            lemma, spaces = stated[use.statement]
            args = [dims.setdefault(s, f"d{len(dims)}") for s in spaces]
            args.extend(map(emit, use.arguments))
            statement = " ∧ ".join(map(prop, use.ensures))
            result.append(
                f"  have {label} : {statement} := {' '.join([lemma, *args, *proofs])}\n"
            )
        if result:
            imports = matrix_library()
        return result, facts

    def premises_before(end):
        known = {}
        for i, p in enumerate((*c.requires, *derived)[:end]):
            known.setdefault(p, f"h{i}")
        return known

    conclusions = c.defined + c.ensures
    known = premises_before(None)
    tactic = searched(conclusions, known, automation(len(rewrites)))
    if hints:
        choices = " | ".join(
            f"(solve | apply _root_.{hint} <;> assumption)" for hint in hints
        )
        tactic = f"first | {choices} | ({tactic})"
    links = []
    for (i, statement, size), p in zip(pending, derived, strict=True):
        lines, facts = apply_lemmas((p,), premises_before(i))
        proof = searched((p,), facts, automation(size))
        links += [*lines, f"  have h{i} : {statement} := by {proof}\n"]
    instantiations = []
    equalities = []
    if abstract:
        # A later result must never justify an earlier call's precondition.
        links.append(
            "  revert " + " ".join(f"spec{i}" for i in range(len(calls))) + "\n"
        )
    base_tactic = tactic
    for i, call in enumerate(calls):
        target = proofs[call.index].target
        if abstract:
            labels = []
            for j, guard in enumerate(call.guards):
                label = f"guard{i}_{j}"
                lines, facts = apply_lemmas((guard,), known)
                proof = searched((guard,), facts, tactic)
                links += [*lines, f"  have {label} : {prop(guard)} := by {proof}\n"]
                labels.append(label)
            args = labels[-len(target.requires) :] if target.requires else []
            links.append(f"  intro spec{i}\n")
            links.append(f"  have fact{i} := spec{i} {' '.join(args)}\n")
            if len(call.ensures) > 1:
                fields = ", ".join(f"fact{i}_{j}" for j in range(len(call.ensures)))
                links.append(f"  obtain ⟨{fields}⟩ := fact{i}\n")
            for j, p in enumerate(call.ensures):
                label = f"fact{i}_{j}" if len(call.ensures) > 1 else f"fact{i}"
                known.setdefault(p, label)
                if p.op == "=":
                    equalities.append(label)
            if equalities:
                tactic = f"first | (solve | simp only [{', '.join(equalities)} ]) | ({base_tactic})"
        else:
            args = [dims.setdefault(s, f"d{len(dims)}") for s in dimensions[call.index]]
            args.extend(map(emit, call.args))
            law_args = [f"law{j}" for j in call.laws]
            if proofs[call.index].external:
                (application,) = law_args
            else:
                application = f"helper{call.index} {' '.join(args + law_args)}"
            links.append(f"  have fact{i} := {application}\n")
            premises = " ".join(f"p{j}" for j in range(len(target.requires)))
            fact = f"(fact{i} {premises})" + ".2" * len(target.defined)
            if premises:
                fact = f"(fun {premises} => {fact})"
            instantiations.extend((emit(call.actual), fact))
    if composition is None:
        lines, known = apply_lemmas(conclusions, known)
        links.extend(lines)
        if abstract or lines:
            tactic = searched(conclusions, known, tactic)
    if composition is not None:
        args = [dims.setdefault(s, f"d{len(dims)}") for s in composition]
        args.extend(names.values())
        args.extend(f"h{i}" for i in range(len(c.requires)))
        args.extend(instantiations)
        links.append(f"  exact composeProof {' '.join(args)}\n")
    if replay:
        # The certificate is optimized = original. Build the forward proof
        # one occurrence at a time, then reverse the complete chain.
        before = c.ensures[0].args[1]
        for i, step in enumerate(replay):
            label, spaces = lemmas[step.lemma, step.derived]
            args = [dims.setdefault(s, f"d{len(dims)}") for s in spaces]
            args.extend(map(emit, step.arguments))
            args.extend(f"h{c.requires.index(p)}" for p in step.premises)
            proof = f"({label} {' '.join(args)})" + ".2" * len(step.lemma.defined)
            if step.backward:
                proof = f"(Eq.symm {proof})"
            if step.path:
                focus = before
                for index in step.path:
                    focus = focus.args[index]
                kind = (
                    "Int"
                    if type(focus) is int
                    else "ℝ"
                    if isinstance(focus, Entry)
                    else typ(focus)
                )
                proof = (
                    f"congrArg (fun z : {kind} => {emit(before, step.path)}) {proof}"
                )
            links.append(
                f"  have change{i} : {emit(before)} = {emit(step.result)} := {proof}\n"
            )
            chain = f"change{i}" if not i else f"Eq.trans chain{i - 1} change{i}"
            links.append(f"  have chain{i} := {chain}\n")
            before = step.result
    params = [f"({d} : ℕ)" for d in dims.values()] + params
    statement = " ∧\n    ".join(goals)
    binders = " ".join(params)
    if witness is not None:
        return imports, witness(binders, statement, dims, emit, prop, typ), tuple(dims)
    # Split only conjunctions we emitted. Unfolding PosDef would split its
    # definition before the congruence theorem has a chance to apply.
    split = (
        "  refine ⟨" + ", ".join(["?_"] * len(goals)) + "⟩\n" if len(goals) > 1 else ""
    )
    finish = f"{split}  all_goals {tactic}\n" if composition is None else ""
    if replay:
        # Only optional built-in lowering and definedness remain for automation.
        finish = split + "".join(f"  · {tactic}\n" for _ in c.defined)
        reverse = f"Eq.symm chain{len(replay) - 1}"
        if before == c.output:
            finish += f"  exact {reverse}\n"
        else:
            finish += f"  refine Eq.trans ?_ ({reverse})\n  {tactic}\n"
    if binding is not None:
        # Bind the full conclusion, including conjunctions. No automation fallback.
        finish = f"  apply _root_.{binding.name} <;> assumption\n"
    theorem = f"""theorem {name} {binders} :
    {statement} := by
{"".join(links)}{finish}"""
    theorem = "".join(declarations) + theorem
    return imports, theorem, tuple(dims)


@dataclass(frozen=True)
class Obligation:
    kind: str
    expression: object
    assumptions: tuple
    status: str

    terms: tuple = ()
    facts: tuple = ()

    def applicable_theorems(self, rules):
        """List matching rules whose premises are available in this context."""
        rules = tuple(rules)
        kinds = dict.fromkeys(map(type, rules))
        matches = (
            step
            for kind in kinds
            if hasattr(kind, "steps")
            for step in kind.steps(tuple(r for r in rules if type(r) is kind), self)
        )
        return tuple(dict.fromkeys(step.name for step in matches))


@dataclass(frozen=True)
class ProofArtifact:
    helper: str
    module: str
    reused: bool


@dataclass(frozen=True)
class Report:
    status: str
    source: str
    diagnostics: str
    counterexample: dict | None = None
    dependencies: tuple = ()
    steps: tuple = ()
    reused: bool = False
    obligations: tuple[Obligation, ...] = ()
    external_laws: tuple[ExternalLaw, ...] = ()
    environment: LeanEnvironment | None = None
    _contract: Contract | None = field(default=None, repr=False, compare=False)
    _derived: tuple = field(default=(), repr=False, compare=False)

    composition_checked: bool = False
    artifacts: tuple[ProofArtifact, ...] = ()
    theorem: str | None = None
    axioms: tuple[str, ...] | None = None
    context_sha256: str | None = None
    checked_source_sha256: str | None = None
    scope: str = "lean_statement"
    assumptions: tuple[str, ...] | None = None
    dependency_guards: tuple[tuple[str, tuple[str, ...]], ...] = ()
    lemmas: tuple[str, ...] = ()
    _lemmas: tuple = field(default=(), repr=False, compare=False)

    @property
    def unsolved(self):
        return tuple(g for g in self.obligations if g.status != "PROVED")


def describe(c, report, *, derived=(), lemmas=()):
    """If the conjunction failed, check each goal under the original premises."""
    goals = [("definedness", p) for p in c.defined] + [
        ("postcondition", p) for p in c.ensures
    ]
    items = []
    for kind, goal in goals:
        status = report.status
        if status == "UNKNOWN" and len(goals) > 1:
            single = replace(c, defined=(), ensures=(goal,))
            status = _run_contract(
                single, derived=derived, env=report.environment, using=Using(lemmas)
            ).status
        items.append(Obligation(kind, goal, c.requires, status))
    return replace(
        report,
        obligations=tuple(items),
        _contract=c,
        _derived=derived,
        _lemmas=lemmas,
    )


def _run_contract(
    c, *, applications=(), derived=(), env=None, using=None, binding=None
):
    source, premises = translate(
        c,
        applications=applications,
        derived=derived,
        hints=env.theorems if env else (),
        using=using,
        binding=binding,
        with_assumptions=True,
    )
    proof = (
        run_lean(source, "program")
        if env is None
        else run_lean(env.prelude + source, "program", project=env.project)
    )
    return replace(proof, environment=env, scope="contract", assumptions=premises)


def check_contract(
    c, *, applications=(), derived=(), env=None, using=None, binding=None
):
    return describe(
        c,
        _run_contract(
            c,
            applications=applications,
            derived=derived,
            env=env,
            using=using,
            binding=binding,
        ),
        derived=derived,
        lemmas=using.lemmas if using else (),
    )


def run_lean(source, theorem, *, folder=None, module=None, project=None, imports=False):
    if folder is None:
        with TemporaryDirectory() as temp:
            return run_lean(
                source,
                theorem,
                folder=Path(temp),
                module=module,
                project=project,
                imports=imports,
            )
    project = project or _lean_project()
    lake = lake_executable()
    path = folder / f"{module or 'Program'}.lean"
    path.write_text(source)
    cmd = [lake, "env", "lean", "-R", folder]
    env = os.environ.copy()
    if module:
        cmd.extend(["-o", path.with_suffix(".olean")])
    if module or imports:
        env["LEAN_PATH"] = os.pathsep.join(
            filter(None, (str(folder), env.get("LEAN_PATH")))
        )
    proc = subprocess.run(
        [*cmd, path], cwd=project, env=env, text=True, capture_output=True, check=False
    )
    context = sha256(repr(_proof_context(project)).encode()).hexdigest()
    notes = proc.stdout + proc.stderr
    report = Report(
        "UNKNOWN",
        source,
        notes,
        theorem=theorem,
        context_sha256=context,
        checked_source_sha256=sha256(source.encode()).hexdigest(),
    )
    prefix = f"'{theorem}' depends on axioms: ["
    # Long module-qualified theorem names wrap the list after a comma.
    for line in re.sub(r",\n[ \t]*", ", ", proc.stdout).splitlines():
        if proc.returncode:
            break
        if line == f"'{theorem}' does not depend on any axioms":
            return replace(report, status="PROVED", axioms=())
        if (
            line.startswith(prefix)
            and line.endswith("]")
            and set(line[len(prefix) : -1].split(", "))
            <= {
                "propext",
                "Classical.choice",
                "Quot.sound",
            }
        ):
            return replace(
                report,
                status="PROVED",
                axioms=tuple(line[len(prefix) : -1].split(", ")),
            )
    return report
