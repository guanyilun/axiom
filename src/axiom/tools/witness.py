"""Bounded exact search. Lean checks a concrete refutation of the original claim."""

from dataclasses import replace

from ..contracts import Contract, Int
from ..core import DirectSum, Operator, walk
from ..lean import Report, _declaration, run_lean


def _matrix(a):
    if not a.rows or not a.cols:
        raise ValueError("empty matrix witness")

    def row(i):
        return ", ".join(f"({int(x.p)} / {int(x.q)} : ℝ)" for x in a.row(i))

    return "(!![" + "; ".join(row(i) for i in range(a.rows)) + "])"


def _source(c, env, dimensions, failed):
    def render(binders, statement, dims, emit, prop, typ):
        lines = [
            f"theorem witness : ¬ (∀ {binders}, {statement}) := by",
            "  intro universal",
        ]
        args = []
        for space, name in dims.items():
            n = dimensions[space.name]
            if type(n) is not int or n < 0:
                raise ValueError("invalid dimension")
            lines.append(f"  let {name} : ℕ := {n}")
            args.append(name)
        for i, x in enumerate(c.inputs):
            val = c.value(x, env, dimensions)
            literal = f"({int(val)} : Int)" if isinstance(x, Int) else _matrix(val)
            lines.append(f"  let x{i} : {typ(x)} := {literal}")
            args.append(f"x{i}")
        constants = ", ".join(args)
        calc = f"norm_num [{constants}, Matrix.mul_apply, Matrix.conjTranspose_apply, Matrix.diagonal_apply, Matrix.one_apply, Fin.sum_univ_succ]"
        matrices = any(isinstance(x, Operator) for x in c.inputs)
        if not matrices:
            calc = f"norm_num [{constants}]"
        units = {}
        for p in (*c.requires, *c.defined):
            if p.op != "unit" or p in units:
                continue
            (term,) = p.args
            a = emit(term)
            b = _matrix(c.value(term, env, dimensions).inv())
            i = len(units)
            lines.append(f"  have left{i} : {b} * {a} = 1 := by")
            if i:
                lines.append(
                    "    try simp only ["
                    + ", ".join(f"inv{j}" for j in reversed(range(i)))
                    + "]"
                )
            lines.append(f"    ext i j <;> fin_cases i <;> fin_cases j <;> {calc}")
            lines.append(
                f"  have inv{i} : ({a})⁻¹ = {b} := Matrix.inv_eq_left_inv left{i}"
            )
            lines.append(
                f"  have unit{i} : IsUnit {a} := (Matrix.isUnit_iff_isUnit_det _).mpr (Matrix.isUnit_det_of_left_inverse left{i})"
            )
            units[p] = f"unit{i}"
        for i, p in enumerate(c.requires):
            if p in units:
                args.append(units[p])
            else:
                tactic = calc
                if p.op == "=" and isinstance(p.args[0], Operator):
                    tactic = "ext i j <;> fin_cases i <;> fin_cases j <;> " + calc
                if p.op == "positive_entries":
                    tactic = "intro i; fin_cases i <;> " + calc
                lines.append(f"  have h{i} : {prop(p)} := by {tactic}")
                args.append(f"h{i}")
        lines.append(f"  have instanceClaim := universal {' '.join(args)}")
        index = len(c.defined) + failed
        select = ".2" * index + (".1" if failed + 1 < len(c.ensures) else "")
        lines.append(f"  have bad := instanceClaim{select}")
        if units:
            lines.append(
                "  try simp only ["
                + ", ".join(f"inv{j}" for j in reversed(range(len(units))))
                + "] at bad"
            )
        goal = c.ensures[failed]
        if goal.op == "=" and isinstance(goal.args[0], Operator):
            a, b = (c.value(x, env, dimensions) for x in goal.args)
            i, j = next(
                (i, j)
                for i in range(a.rows)
                for j in range(a.cols)
                if a[i, j] != b[i, j]
            )
            lines.append(f"  have entry := congrArg (fun M => M {i} {j}) bad")
            target = "entry"
        else:
            target = "bad"
        if matrices:
            lines.append(
                "  try simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.mul_apply, "
                "Matrix.conjTranspose_apply, Matrix.diagonal_apply, Fin.sum_univ_succ, "
                f"Matrix.zero_apply, Matrix.one_apply] at {target}"
            )
        lines.append(f"  all_goals {calc} at {target}")
        return "\n".join(lines)

    if any(
        isinstance(x, Operator) and isinstance(x.domain, DirectSum)
        for root in (*c.inputs, *c.requires, *c.defined, *c.ensures)
        for x in walk(root)
    ):
        raise ValueError("direct sums need a separate witness encoding")
    imports, theorem, _ = _declaration(c, "witness", witness=render)
    return f"import Mathlib.Tactic.FinCases\nimport Mathlib.Tactic.NormNum\n{imports}\nset_option maxHeartbeats 4000000 in\n{theorem}\n#print axioms witness\n"


def find_counterexample(
    query, *, dimensions=None, fixed=None, values=(-1, 0, 1), limit=256
):
    """Return REFUTED only for a checked witness. Search exhaustion is UNKNOWN."""
    from .grid import cases

    if not isinstance(query, Contract):
        raise TypeError("expected a captured property")
    dimensions = {} if dimensions is None else dimensions
    tried = admissible = 0
    for env in cases(query.inputs, dimensions, fixed=fixed, values=values, limit=limit):
        tried += 1
        status = query.check(env, dimensions)
        if status in ("OUTSIDE_PRECONDITION", "UNDEFINED"):
            continue
        admissible += 1
        if status == "REFUTED":
            failed = next(
                i
                for i, p in enumerate(query.ensures)
                if replace(query, ensures=(p,)).check(env, dimensions) == "REFUTED"
            )
            try:
                source = _source(query, env, dimensions, failed)
            except ValueError as exc:
                return Report(
                    "UNKNOWN", "", f"Exact candidate could not be certified: {exc}", env
                )
            proof = run_lean(source, "witness")
            return replace(
                proof,
                status="REFUTED" if proof.status == "PROVED" else "UNKNOWN",
                counterexample=env,
            )
    return Report(
        "UNKNOWN", "", f"No refutation in {tried} cases ({admissible} admissible)"
    )
