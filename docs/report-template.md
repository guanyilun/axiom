# Verification pilot report

Copy the section below into your project. Replace the bracketed text. Mark
untested items explicitly, with a reason. Keep commands, proof files and
reproducible inputs together. Use approved references for sensitive data.

## [Routine and scientific question]

**Decision** — [Continue testing / investigate a failure / ready for a larger
comparison / inconclusive]. [One sentence explaining the evidence.]

### Scope and baseline

| Record | Details |
|---|---|
| Target repository, revision, relevant local changes and imported file | […] |
| Function, caller, purpose, units and input shapes | […] |
| Original mathematical claim and intended input domain | […] |
| Production behavior omitted from the model | […] |
| Baseline test command, counts, skips and pre-existing failures | […] |
| Axiom commit, installed location, Python version and dependency lock | […] |
| Lean project, toolchain, mathlib revision and build instructions | […] |
| Numerical tolerances and scientific justification | […] |

### Evidence

| Question | Status | Evidence and scope |
|---|---|---|
| Does the original claim hold? | […] | Statement, hypotheses, generated theorem or unresolved goals |
| Was a counterexample checked? | […] | Bindings, dimensions, grid budget, witness source and replay result |
| Does a narrower claim hold? | […] | New statement, added conditions, satisfying input and caller evidence |
| Which contracts remain assumed? | […] | Dependency names, call-site hypotheses and outstanding external laws |
| Does the actual project implementation agree? | […] | Imported routine or isolated body, fixtures, counts and mismatches |
| Does the compiled executable meet the tolerance? | […] | Device, dtype, x64, shapes, precision of supplied data, checked versus planned cases |
| Is the change faster on the intended workload? | […] | Baseline, warm-up, synchronization, repeats and held-out measurements |

### Assumptions and missing evidence

For each condition, say whether it comes from a caller check, construction,
a proved lemma, an external contract, or a conjectured repair. Record how
it can fail and which results would no longer apply. Explain why the domain
is nonempty. List untested platforms, unsupported operations and unknowns.

### Reproduction

1. [Environment creation and exact project paths or path variables.]
2. [Commands to rebuild project lemmas, run the check and reproduce failures.]
3. [Paths to the original and revised proof sources, diagnostics, execution
   records and the hashes or revisions needed for replay.]
4. [Commands to rerun baseline tests and inspect differences.]

### Recommendation

[Name the next check, the evidence that would change the decision and the
specific change, if any, proposed for review. State whether production
behavior changed.]

---

## Example of a scoped conclusion

> Lean refuted the claim that mode subtraction always leaves an orthogonal
> residual. For data `[1, 0]` and mode `[1, 1]` the remaining component was
> −1. A separate proof establishes orthogonality when the rows are
> orthonormal. The isolated NumPy function agreed with the formula on 81
> small cases. Those cases do not establish that the production caller
> supplies orthonormal rows. Check its mode construction and masked inputs
> before relying on the theorem. No production behavior changed.

This example summarizes the [mode-removal pilot](projection-pilot.md).
Use your own results and distinguish an isolated function comparison from
an end-to-end run.
