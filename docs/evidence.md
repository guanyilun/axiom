# Keep the evidence for a proof

A report holds everything needed to check a proof again without Axiom's Python
code: the Lean source, the theorem's name and the axioms it uses.

## Inspect and export verification evidence

```python
import axiom as ax


@ax.spec
def objective(x: ax.Real):
    return (x - 1) ** 2


@ax.implements(objective)
def expanded(x):
    return x * x - 2 * x + 1


report = ax.verify(expanded)
record = ax.evidence(report)
print(record["status"], record["scope"], record["assumptions"])
manifest = ax.write_evidence(report, "evidence")
print(manifest)
```

`ax.evidence` returns a JSON-compatible dictionary. It reads the report
without running Lean or the implementation again. `ax.write_evidence` writes
a versioned JSON manifest and one file for each distinct Lean source. It
rejects conflicting contents at an existing filename.

| Field | Interpretation |
|---|---|
| `scope` | The claim being checked. Rewrite preservation can retain a partial domain. Program correctness requires definedness under the guard. |
| `assumptions` | Generated mathematical premises. An empty list means no explicit premises. A null value means the report lacks a structured list. |
| `composition` | `lean` means Lean checked the composition. `separate` means Python tracks the dependencies. `unproved` marks an unsuccessful composition attempt. |
| `axioms` | Lean axioms for the checked theorem. For a refutation this is the witness theorem. |
| `context_sha256` | Fingerprint of the project path, pins and configured search environment at check time. Changes to installed files in place may escape this fingerprint. |
| `checked_source_sha256` | Digest of the Lean unit actually submitted. Imports from the helper cache can make this differ from the standalone replay digest. |
| `trusted`, `unchecked` | Components the claim relies on and runtime behavior outside its scope. |

For replay, use the trusted Lake project matching the original check.
Resolve each `replay.file` relative to the JSON manifest, verify its SHA-256
digest, then run `lake env lean` from the project with that file's path.
The recorded command uses the basename. Check the final theorem name and
its printed axioms. For separate proofs, replay the child steps as well.
An `UNKNOWN` report can include a failed proof attempt. An unsupported
claim may have no replay source.

For an `Audit`, inspect `formal` and `last_case` independently. The manifest
includes the number of cases attempted and the last case examined, including
its inputs and tolerances. A failure stops the audit. Rational values are
strings to preserve exactness. A passing sample gives no universal error
bound. Review numerical inputs and diagnostic paths before sharing exports.
