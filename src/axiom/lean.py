"""Translate a contract to a closed theorem. Only generated names enter Lean."""

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .contracts import Int, contract, walk
from .ir import DirectSum, Expr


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


def translate(c):
    names = {x: f"x{i}" for i, x in enumerate(c.inputs)}
    dims = {}

    def space(s):
        if isinstance(s, DirectSum):
            return f"({space(s.left)} ⊕ {space(s.right)})"
        return "(Fin " + dims.setdefault(s, f"d{len(dims)}") + ")"

    def typ(e):
        if isinstance(e, Int):
            return "Int"
        return f"Matrix {space(e.codomain)} {space(e.domain)} ℝ"

    def emit(e):
        if type(e) is int:
            return f"({e} : Int)"
        if e in names:
            return names[e]
        if isinstance(e, Int):
            op = {"+": "+", "-": "-", "%": "%"}[e.name]
            return f"({emit(e.args[0])} {op} {emit(e.args[1])})"
        if e.op in ("zero", "id"):
            return f"({int(e.op == 'id')} : {typ(e)})"
        a, *rest = map(emit, e.args)
        if e.op == "transpose":
            return f"({a})ᴴ"
        if e.op == "inv":
            return f"({a})⁻¹"
        if e.op == "columns":
            return f"(Matrix.fromCols {a} {rest[0]})"
        op = {"mul": "*", "add": "+", "sub": "-"}[e.op]
        return f"({a} {op} {rest[0]})"

    def prop(p):
        a, *rest = map(emit, p.args)
        if p.op == "unit":
            return f"IsUnit {a}"
        op = {"=": "=", "≤": "≤", "<": "<"}[p.op]
        return f"{a} {op} {rest[0]}"

    params = [f"({v} : {typ(x)})" for x, v in names.items()]
    rewrites = []
    for i, p in enumerate(c.requires):
        params.append(f"(h{i} : {prop(p)})")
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
    goals = [prop(p) for p in c.defined + c.ensures]
    matrices = any(
        isinstance(x, Expr)
        for root in (*c.inputs, *c.requires, c.output, *c.ensures)
        for x in walk(root)
    )
    if matrices:
        imports = "import Mathlib.LinearAlgebra.Matrix.PosDef\nimport Mathlib.Data.Matrix.ColumnRowPartitioned\nopen Matrix"
        rewrites += [
            "Matrix.mul_assoc",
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
        tactic = (
            "first | assumption | rfl | (solve | simp ["
            + ", ".join(rewrites)
            + "]) | omega"
        )
    else:
        imports = "import Std"
        tactic = "omega"
    params = [f"({d} : ℕ)" for d in dims.values()] + params
    statement = " ∧\n    ".join(goals)
    binders = " ".join(params)
    return f"""{imports}

theorem program {binders} :
    {statement} := by
  repeat' apply And.intro
  all_goals {tactic}
#print axioms program
"""


@dataclass(frozen=True)
class Report:
    status: str
    source: str
    diagnostics: str
    counterexample: dict | None = None
    dependencies: tuple = ()
    steps: tuple = ()
    reused: bool = False


def run_lean(source, theorem):
    project = _lean_project()
    lake = shutil.which("lake") or Path.home() / ".elan/bin/lake"
    if not Path(lake).is_file():
        raise RuntimeError("Install elan and prepare the Lean dependencies")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "Program.lean"
        path.write_text(source)
        proc = subprocess.run(
            [lake, "env", "lean", path],
            cwd=project,
            text=True,
            capture_output=True,
            check=False,
        )
    notes = proc.stdout + proc.stderr
    prefix = f"'{theorem}' depends on axioms: ["
    for line in proc.stdout.splitlines():
        if proc.returncode:
            break
        if line == f"'{theorem}' does not depend on any axioms":
            return Report("PROVED", source, notes)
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
            return Report("PROVED", source, notes)
    return Report("UNKNOWN", source, notes)


def verify(fn, *inputs, ensures=None, requires=None, against=None):
    """Check a mathematical reference or a predicate contract."""
    if against is not None or hasattr(fn, "__axiom_impl__"):
        from .equivalence import verify_equivalence

        if requires is not None or ensures is not None:
            raise TypeError("decorated equivalence takes its contract from @ax.spec")
        return verify_equivalence(
            fn, inputs, fn.__axiom_impl__ if against is None else against
        )
    if hasattr(fn, "__axiom__"):
        from .modular import Session

        return Session().verify(fn, *inputs, requires=requires, ensures=ensures)
    if ensures is None:
        raise TypeError("supply a postcondition")
    c = contract(fn, *inputs, ensures=ensures, requires=requires)
    return run_lean(c.lean(), "program")
