# Agent runbook for a scientific verification pilot

Use this workflow when someone asks whether a routine in their project is
correct, whether Axiom can check it, or whether a proposed optimization is
safe to try. The default pilot compares results in isolation. A change to
the deployed pipeline is a separate decision.

## Give this task to an agent

Replace the bracketed fields. Give the agent access to the Axiom checkout
as well as the target repository. Installing the wheel alone does not copy
the examples or this guide.

> Read `docs/agent-guide.md` in [Axiom checkout]. Work in [target checkout]
> on [function or pipeline stage]. Investigate [claim] over [intended
> inputs]. Use [approved test fixtures] and [scientific tolerances, if known].
> Keep the existing implementation and its tests as the baseline. Write
> the smallest independent model that captures the claim. Try to falsify it,
> check what can be proved, and compare against the real routine. Keep the
> original claim if you find a narrower one. Report using
> `docs/report-template.md`. Explain any missing support or assumptions.

## 1. Locate the computation

Read the project's own instructions, existing tests, callers, and data
contracts. Pick one small, deterministic function with accessible inputs.
Follow one caller far enough to see how it prepares those inputs. For
example, a caller might normalize each mode individually without making
different modes orthogonal.

Record both repository revisions, local changes affecting the test, and
the actual file imported at runtime. Run the existing relevant tests before
introducing Axiom. Record any baseline failures. Keep new checks in the
project's normal test area or a separate `verification/` directory. An
example layout is below.

```text
verification/
    model.py             mathematical specification and assumptions
    test_agreement.py    comparisons with the imported project routine
    cases.py             synthetic fixtures or approved data references
    lean/                optional project-specific lemmas
    report.md            statement, results, limitations, replay commands
```

A pilot can run on a small synthetic input. Avoid writing back to science
products or sending data to a model service as a side effect of testing.

## 2. State the claim before choosing the proof

Write one sentence containing the input domain, result, and property. For
instance, “For each real column vector d and real matrix V with orthonormal
rows, the residual is orthogonal to every row of V.”

List dimensions, units, axis order, real or complex values, masks, allowed
singular cases, and the result convention where relevant. Identify the
source of each assumption. Label a condition introduced by search as a
candidate until you have checked whether the caller enforces it.

| Starting point | Recommended path | Important limit |
|---|---|---|
| A reference formula and a second implementation | `@ax.spec`, `@ax.implements`, `ax.verify` | Source inspection needs supported code in a real Python file. Keep the reference independent of the candidate. |
| A new algorithm and a property | `ax.capture`, then `program.property` | The symbolic path supports straight-line integer and real operator expressions. |
| Several helpers with separate contracts | `@ax.verified` and `ax.Session` | The caller must establish each helper's domain. Inspect every dependency. |
| An external transform with a law | [Operator contracts](lean-libraries.md) | Unbound laws stay assumptions. Use the decorated pipeline for the modular proof. |
| Arbitrary Python, data-dependent loops, complex transforms, or an opaque kernel | Isolate a supported mathematical step and compare the actual routine separately | State the omitted behavior. A proof about the smaller model covers only that step. |

Read the [setup guide](setup.md) and choose only the dependencies needed
for this investigation.

## 3. Check that the model means what you think

- Use `ax.equal` for mathematical equality. Python `==` can test the
  structure of symbolic expressions and select a branch during tracing.
- For `ax.LinearOperator("V", X, Y)`, columns belong to X and rows to Y.
  An operator vector has shape `(n, 1)`. Source-backed array vectors use
  `(n,)`. Verify orientation with a rectangular example.
- Inspect `program.expression`, `program.assumptions`, and
  `program.definedness`. A solve requires a usable coefficient matrix.
  Review `query.requires`, `query.defined`, and `query.ensures` too.
- Evaluate one hand-computable valid case and one boundary case. Check
  that a false precondition excludes the intended input. If possible,
  deliberately break a sign or transpose in a test-only candidate and
  check that your property catches it.
- Compare the actual imported routine with the independent model. If
  imports fail and you test an isolated function body or a translation,
  label precisely what ran. Keep the full integration check open.

## 4. Try to disprove the claim

Follow the [worked pilot](projection-pilot.md). Use a small, explicit grid
with named dimensions. Record fixed inputs, entry values, order and limit.
Include a valid point. A grid consisting entirely of invalid points offers
no evidence for the claim.

For a checked witness, save the original query, witness, concrete outputs
and Lean source. Reproduce it with the actual routine when possible.
Investigate whether the witness can occur at the production call site
before filing a bug.

If the desired domain is unclear, use `ax.refine(query, ...)` or
`ax.sufficient_conditions(query, ...)`. Keep the original refutation and
the new theorem side by side. Check each new condition against a real
caller. A sufficient condition can be stronger than necessary.

## 5. Decide what the evidence permits

| Observation | Next action |
|---|---|
| `PROVED` | Read the generated statement. Confirm the same inputs, assumptions, and quantifiers as the intended claim. Show at least one satisfying case. |
| `REFUTED` from Lean witness search | Preserve the witness. Discontinue claims of universal correctness on that domain. |
| `REFUTED` from `Contract.check` | Report a failed exact evaluation. Request a checked witness separately. |
| `UNKNOWN` | Read diagnostics and inspect open obligations. Distinguish failed automation, exhausted search, missing dependencies, and unverified witness candidates. |
| `CONDITIONAL` or an `ASSUMED` step | List the exact outstanding laws and where they enter the computation. Follow the [Lean guide](lean-libraries.md). |
| `UNSUPPORTED` or tracing exception | Preserve a minimal reproducer. Describe what could be modeled faithfully and what remains outside the language. |
| Numerical `FAILED` with mathematical `PROVED` | Reproduce the failing case at the target precision. Keep the current implementation in place while investigating. |
| No justified tolerance or no target device | Report observed errors or available-device results. Leave target acceptance undecided. |

An agent can propose conjectures or intermediate facts. Use the
[structured proposal API](../LIBRARY.md#check-model-generated-conjectures)
for model output. Preserve the original statement independently. Never
accept an agent's success message, a passing grid, or a changed goal as
the proof of the original claim.

## 6. Hand off a reproducible result

Run the [numerical checks](numerical-audits.md) relevant to the actual
execution path. Rerun the project's baseline tests and inspect the final
diff. Fill in the [report template](report-template.md), including failures,
skips, untested devices, and the exact command for each piece of evidence.
Keep credentials and private observations out of published artifacts.

If the result supports a larger pilot, name the next dataset, platform or
caller to test. A successful pilot by itself does not authorize a deployment,
a replacement implementation, or a change to the scientific specification.
