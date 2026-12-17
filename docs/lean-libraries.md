# When the proof needs mathematics outside Axiom

Start from the exact mathematical statement you want to keep. Inspect the
generated source and ask where the gap lies.

| Situation | Action |
|---|---|
| Axiom cannot represent the operation | Model a supported subproblem or a total operator with an explicit law. Importing a theorem alone does not extend the Python language. |
| The generated statement has the wrong dimensions or hypotheses | Repair the model or specification and document the change. |
| The statement is correct and automation needs an intermediate fact | Try [`ax.Proof`](../LIBRARY.md#propose-intermediate-facts). Each proposed fact must be proved. |
| A theorem exists in mathlib or another package | Resolve its module and declaration, then choose a hint or a required binding below. |
| The result exists only on paper | Write a small Lean lemma in the domain project, check it, and replay it against Axiom's statement. |
| You need to investigate the consequences of a law you cannot prove yet | Leave the law explicitly assumed and report the pipeline as conditional. |

## Build the example module

Run from the Axiom checkout after [setting up Lean](setup.md#check-lean-separately).
Use the same shell for the example runs. The variables apply to that shell.

```sh
export AXIOM_LEAN_PROJECT="$PWD"
mkdir -p .lake/example-modules/AxiomExamples
lake env lean -R examples/lean \
  -o .lake/example-modules/AxiomExamples/TransformLaws.olean \
  examples/lean/AxiomExamples/TransformLaws.lean
export LEAN_PATH="$PWD/.lake/example-modules${LEAN_PATH:+:$LEAN_PATH}"
python -m examples.project_out
python -m examples.lean_binding
```

Expect `REFUTED` for unrestricted mode removal and `PROVED` for the
orthonormal-row claim. In the second example, the recovery helper, the
composition, and the reconstruction pipeline should all report `PROVED`.

For your own library use its trusted Lake project, build the relevant
target there, and pass its absolute directory as `project`. An ordinary
Lake target built in that project usually needs no manual `LEAN_PATH`.
All imports in one verification must resolve in the same project. Check
the selected Lean version, mathlib revision and module path before trying
to edit the proof. Rebuild after changes to the library or its dependencies.

## Choose between a hint, a binding and an assumption

**A hint helps direct automation.** Each entry in `imports` is a
module path. The theorem lives under a separate namespace. In a session
containing the [worked pilot's](projection-pilot.md) `restricted` query,
run the following check.

```python
import os
import axiom as ax

library = ax.LeanLibrary(
    project=os.environ["AXIOM_LEAN_PROJECT"],
    imports=["AxiomExamples.TransformLaws"],
)
report = ax.verify(
    restricted,
    libraries=[library],
    lemmas=["TransformLaws.project_out"],
)
```

Names must resolve. A hint can be unused when another tactic closes the
goal. `report.environment.theorems` records requested names. It does not
establish that every hint contributed to the proof.

**A binding requires a specific application.** Suppose the mathematical
model synthesizes a signal with S and analyzes it with its transpose.
The recovery theorem requires orthonormal **columns** of S. Compare that
with the row condition in the projection pilot.

```python
@ax.primitive(
    requires=lambda S, c: ax.equal(S.T @ S, ax.identity(S.domain)),
    ensures=lambda S, c, result: ax.equal(result, c),
    proof=library.theorem("TransformLaws.recover"),
)
def recover(S, c):
    return S.T @ (S @ c)
```

Verify an enclosing `@ax.verified` function, as in the
[complete binding example](../examples/lean_binding.py). The helper must
establish its full conclusion with the named theorem. The caller must
establish the precondition. If the theorem needs extra premises, write
a checked wrapper lemma or explicitly revisit the domain. Removing the
binding changes what is being claimed.

**An assumption leaves a dependency open.** An unbound primitive represents
a law you choose to assume for a particular call. Run
`python -m examples.transform_contracts` to see `ASSUMED` and `CONDITIONAL`.
Inspect `report.external_laws` for each specialized premise and conclusion.
This example uses independent analysis and synthesis operators. The
theorem-backed example specializes analysis to the transpose and adds an
orthonormality hypothesis. Its proof cannot validate a general transform
or a particular FFT or spherical harmonic implementation.

Use `ax.verify` on the decorated pipeline for modular checks. Ordinary
`ax.capture` inlines the symbolic model and does not assume its declared
postconditions. Changing to that path changes the evidence.

## Replay a proof

Use a fresh evidence directory in an approved location. The following
continues the [projection pilot](projection-pilot.md) with its successful
`proof` and checked `witness`. Use each report's own theorem name.

```python
from pathlib import Path

out = Path("pilot-evidence")
out.mkdir(exist_ok=False)
(out / "Restricted.lean").write_text(proof.source, encoding="utf-8")
(out / "Witness.lean").write_text(witness.source, encoding="utf-8")
print(proof.environment)
```

Run the following commands from the Axiom root with the same Lake project
and imports available.

```sh
lake env lean pilot-evidence/Restricted.lean
lake env lean pilot-evidence/Witness.lean
```

Check the exit status **and** the final axiom lists. Lean can compile a proof
containing `sorry` with a warning. Axiom accepts only `propext`,
`Classical.choice` and `Quot.sound` as foundational axioms. A theorem can
still depend on ordinary hypotheses in its statement. Review those separately.

Record the project, source revision, toolchain, manifest, and module hashes.
The hashes describe direct compiled imports. Preserve the transitive build
environment too. Axiom rechecks externally bound pipelines on each call.
An edited source file with an old compiled module can still use the old
proof until the library is rebuilt.

## Diagnose integration failures

- **Missing module or setup error.** Confirm the working directory,
  `lake env lean --version`, active `LEAN_PATH`, and built `.olean` file.
  Use a trusted project. Lean and Lake configurations can run code.
- **Unknown declaration.** Check the namespace in the source. Use a small
  file containing `import AxiomExamples.TransformLaws` and
  `#check TransformLaws.recover` to isolate resolution from Axiom.
- **Cannot unify the theorem.** Compare real versus complex scalars, matrix
  orientation, `Fin` dimensions, transpose conventions, and required
  premises. Match Axiom's generated types with a separate Lean lemma.
- **A proof step remains conditional.** Follow the dependency names through
  `report.steps`. A proved primitive cannot discharge a different law.
- **Unexpected axiom dependency.** Inspect the transitive proof. Preserve
  the failure and replace the unsupported dependency with a checked proof.
  An asserted theorem or a placeholder is not a completed proof.
