# Axiom foundations • implementation team

The first milestone is a replayable Lean theorem about the **implementation** of
a Python function. Start with a guarded scalar square. Then reproduce the two
least-squares properties and the mean of the estimator. Keep each extension
small enough to compare with a specification written independently of the backend.

The [architecture decision](../../docs/architecture.md) sets the direction for
native tracing and optional execution backends. Follow its acceptance criteria
for that work. The existing foundations plan tracks the source-based verifier.
Keep its non-executing source path intact. The trace pilot is a separate
experiment and does not change any verification status.

## Start locally

From the repository root, after the Lean setup in [LIBRARY.md](../../LIBRARY.md),

```sh
.venv/bin/python workflows/foundations/team.py plan
.venv/bin/python -m unittest workflows.foundations.test_planner
.venv/bin/python workflows/foundations/pilot.py
.venv/bin/python workflows/foundations/team.py prepare foundations-01
.venv/bin/python workflows/foundations/team.py check foundations-01
.venv/bin/python workflows/foundations/team.py draft foundations-01 contract
```

Use a new name per round. The last command **prints** a Crew dispatch and wait
pair. Nothing here contacts a provider. Each private run under `out/agent-sh/`
contains a SHA-256 manifest, working copies including untracked Python sources,
and one design per task. Keep that directory private. The snapshot covers
listed inputs, source, tests, examples and build metadata. It excludes secrets,
the virtual environment and Lean caches. Review the actual read list before dispatch.

## Core ownership and review

The coordinator maintains [the core API](../../docs/core.md) and
[its acceptance tests](../../tests/foundations/test_core.py). The original
single-file draft remains rejected. The planner refuses a whole-core draft.
Assign one bounded operation or module at a time against the frozen signatures.
Builders must report missing semantics instead of inventing a second tree or
extending the public API. Only the coordinator changes interfaces or tests.

Use two fresh reviewers for the integrated core. Supply the same frozen sources
and separate instructions. For example, after contract and oracle acceptance,

```sh
.venv/bin/python workflows/foundations/team.py review foundations-01 core --focus math
.venv/bin/python workflows/foundations/team.py review foundations-01 core --focus design
```

The mathematical review challenges type, scope and domain rules. The design
review checks construction, import direction, accidental duplication and
traversal costs. Reproduce each objection and record the resolution. Both
review IDs are required on the core receipt. Distinct IDs document which
reviews took place. The coordinator still judges the evidence and reruns the
tests. A subsequent change to an accepted module or locked test invalidates
downstream dispatch.

For code changes, run Ruff checks and the focused suite before the full suite.

```sh
uvx ruff check src/axiom/{core,frontends,transforms} tests/foundations/test_core.py
uvx ruff format --check src/axiom/{core,frontends,transforms} tests/foundations/test_core.py
.venv/bin/python -m unittest tests.foundations.test_core tests.test_ir workflows.foundations.test_planner workflows.foundations.test_architecture
```

## Architecture decisions

1. Keep Python functions and decorators as the public interface. Trace operator
   programs and parse the supported source subset into a shared typed graph.
   Reject opaque calls and unsupported effects with the original source span.
2. Separate sorts, terms, predicates, binders and obligations. Use stable bound
   identities, immutable nodes and explicit dimensions. Represent a call before
   inlining. Preserve a denominator obligation even if cancellation removes it.
   Preserve input aliasing, scalar versus vector distinctions, transposes and
   symmetry. Treat `Random[T]` as an integrable function on a shared space.
3. Give the graph a mathematical interpretation in Lean. A separate rational
   interpreter checks concrete instances. A transformation returns its input,
   output, relation and obligations. Test that the actual translated statement
   agrees with a separately authored statement. Lean cannot establish that an
   incorrect translation matches Python.
4. Separate a claim from a checked proof. A proof artifact records its statement,
   child statements and applications, assumptions, supported semantics, source
   and toolchain hashes, and replayable Lean source. Cache on this complete
   context. A cache hit never excuses invalid dependencies. Keep public status
   meanings and leave legacy routes explicitly identified during migration.
5. Keep the existing linear-operator and integer routes working through adapters.
   Document each unsupported conversion. Retire an old route only after parity
   and an independent check of the new theorem. Keep analysis tools outside core.
   General convergence, a verified Python compiler and full IEEE semantics are
   separate projects.

### The proof contract

Let D be the claim domain, G the implementation guard, f the implementation,
g the reference and P the desired predicate. The coordinator fixes the statement.

```text
D x → G x             domain coverage
G x → f x = g x       implementation theorem
D x → P x (g x)       specification theorem
─────────────────────────────────────────
D x → P x (f x)       theorem the user asked for
```

All lines are universally quantified. Prove definedness separately for both
sides on their applicable domains. [pilot.py](pilot.py) exercises this implication
with opaque functions. It checks the proposed contract and five negative controls.
It does not validate a generated backend. For the backend, import its certificate
into an independently authored Lean file and typecheck the exact expected goal
against the exported theorem. Check the final axiom list via `run_lean`, forbid
extra assumptions, and inspect the proof term for the expected dependency uses.
Remove a necessary dependency and rerun. A valid proof of a different theorem fails.

For the first public test use `square(x) = x**2`, `product(x) = x*x` and
`P(x,r) = 0 ≤ r`. With implementation guard `x > 0`, the unrestricted
transfer must fail even though the mathematical square is always nonnegative.
Test a second case with a stronger claim domain that does imply the guard.
A cached reference proof must not rescue `x*x+1`. This is an equality transfer
test even though that incorrect implementation independently stays nonnegative.

## Team and order

The [task inventory](plan.json) fixes the prerequisite IDs, owner, input files,
exclusive output paths, requested change and rejection test for each task.
The coordinator owns integration, public interfaces, locked controls and decisions.
Outside the coordinator-owned core, a builder drafts one patch. A fresh reviewer looks for a counterexample before
seeing the builder's explanation. Only the coordinator accepts evidence.

| Stage | Concurrent work | Exit condition |
|---|---|---|
| 1 | contract | Review types, exact statements, examples and trust boundary |
| 2 | oracle, transfer | Freeze independent controls and check the generic Lean lemma |
| 3 | coordinator, math review, design review | Typed construction, domain safety, dependencies and regression controls pass |
| 4 | frontend, evaluate, lean | Check scalar consumers first, then extend together to named calls and arrays before Stage 5 |
| 5 | compose | Replay guarded square, nested helpers and least squares end to end |
| 6 | moments, refine, report | Transfer expectations, compose relations and expose proof scope |
| 7 | numeric | Check one conditional perturbation bound and distinguish measured error |
| 8 | release | Reproduce results from a wheel and document remaining gaps |

A task can start as soon as its own parents are accepted. Run at most three
builders at once. Keep sibling patches separate. The coordinator integrates
one at a time, reruns checks after each merge, and owns changes that touch
multiple modules. A file collision or needed interface change returns to the
contract owner. Amend the inventory before redispatch. New tests beyond the
locked controls go through the independent test author and coordinator.

## Execution and handoff

- Before changing code, capture the entire baseline suite with Lean and NumPy
  enabled, test IDs, skips, dependency versions and expected statuses. Use a
  disposable copy of the snapshot with the pinned Lake project and verify the
  imported package path. Never reset the user's checkout. Do not assume HEAD
  includes local edits. Baseline failures get classified before judging patches.
- For live runs select an authorized Flatiron model ID and its thinking level
  in MODEL and THINKING. Run `crew doctor --model "$MODEL" --thinking "$THINKING"`
  first. Log the actual model, thinking, run name and manifest. Use another
  authorized family for the reviewer when available. Do not switch providers
  on failure. The planner uses supplied-file Crew workers with no shell.
  The coordinator runs builds and judges. Each dispatch is a bounded draft,
  never an unattended loop.
- Crew publishes draft patches to `.axiom-drafts/RUN-TASK.diff` because job records are protected. Keep both directories private. Inspect and run the printed commands. Save the wait result and the candidate
  diff. Check allowed paths, edited tests and imports before applying anything.
  Use `team.py review RUN TASK` to print the fresh reviewer commands. Require
  a reproducer for each objection. Missing feedback, invalid patches and
  provider errors confer no approval. Keep at most two drafts and two reviews
  per task, then escalate with the smallest failing case. At most 52 calls
  across this inventory, excluding preflight. Stop earlier for scope changes,
  unexplained baseline divergence or any false proof.
- In a separate checkout based on the frozen inputs, use `git apply --check`
  and inspect the actual diff. Run reviewed changes in isolation. Save the
  full command, exit status, source hashes, proof source, axiom list and logs.
  Run `AXIOM_LEAN=1 .venv/bin/python -m unittest discover -s tests -v` with the
  intended environment. Explicitly discover any added nested tests. Compare
  test IDs and skips against baseline. Run the two examples with
  `python -m examples.least_squares` and `python -m examples.unbiased`.
  Check installed wheel behavior outside the source tree. Require the expected
  failure reason for each mutation, since a broken Lean installation also
  produces failures. Inspect actual scientific assumptions before approval.
- Integrate only reviewed changes. From the integrated baseline,
  `team.py record TASK` prints a **proposed** receipt. Save under
  `out/agent-sh/accepted/TASK.json` with reviewer, evidence path and status
  `accepted` only after the coordinator checks the logs and statement. Archive
  old receipts with their run. The planner checks hashes of outputs, task
  definitions and parent receipts recursively. It does not authenticate a
  reviewer or judge the contents of logs. Recheck changed external inputs
  and toolchains manually. Freeze a fresh snapshot for the next wave.
- Keep `out/agent-sh/HANDOFF.md` current with run IDs, pending gates, rejected
  cases, next owner and evidence paths. Record established findings and their
  dependencies in the project knowledge base before reusing them across jobs.
  On interruption recover with `crew result NAME --json`. Reuse completed
  evidence only against unchanged inputs. Roll back a failed candidate by
  discarding its isolated copy. No automatic merges, commits or publication.

## Release smoke test

Run `uv run --locked python workflows/foundations/check_release.py` from a
prepared checkout. The check uses the local uv cache, an isolated environment
and the checkout's trusted Lean project. It builds a wheel from the source
archive, compares both proof resources against the checkout, checks the archive
pins and runs the standalone library tests outside the source tree. The core
install intentionally skips the optional NumPy test. Exercise numerical extras
separately.
