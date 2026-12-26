# Documentation

## Learn

1. [README](../README.md): a first check in five minutes.
2. [Guide](../LIBRARY.md): install, set up Lean, prove a claim and read the result.
3. [Programs Axiom can read](programs.md), [functions it knows](functions.md) and [loops](loops.md).
4. [When a check does not pass](troubleshooting.md).

## Do a task

| Task | Page |
|---|---|
| Try Axiom on an existing research code | [Pilot](#test-axiom-on-a-research-project), below |
| Measure rounding errors in Python and JAX | [Numerical audits](numerical-audits.md) |
| Run a proved program without storing its matrix | [A function in place of a matrix](jax.md#run-with-a-function-in-place-of-a-matrix) |
| Test code that Axiom cannot read | [Outside code](outside-code.md) |
| Compile a proved program | [JAX](jax.md) |
| Prove a property of a formula, or trace a function | [Captured programs](captured-programs.md) |
| Reason about filters, projections and solvers | [Linear operators](operators.md) |
| Look for a counterexample or missing conditions | [Discovery](discovery.md) |
| Apply proved equalities | [Rewrites](rewrites.md) |
| Add lemmas for your field | [Packages](packages.md) |
| Use a theorem from a Lean library | [Lean libraries](lean-libraries.md) |
| Save a proof for others to check | [Evidence](evidence.md) |
| See complete examples | [Examples](../EXAMPLES.md) |

## Understand or change Axiom

- [Semantics](semantics.md): exactly what a claim means, and what is trusted.
- [Architecture](architecture.md): the layers and how a program passes through them.
- [Core](core.md): the expressions every program is made of.

## Test Axiom on a research project

Axiom is ready to try alongside an existing analysis. It is a research
prototype. Keep your current pipeline authoritative while you learn which
claims Axiom can check and how well your mathematical model represents the
code you run.

Suppose a routine removes a signal from a sky map. You can ask three
different questions about it.

| Question | Evidence you need |
|---|---|
| Does the formula remove that signal for every allowed input? | A theorem with explicit hypotheses, or a checked example that violates the claim |
| Does the project's routine implement that formula? | A review of the translation and comparisons against the actual routine on identified inputs |
| Is the result accurate enough on the intended device? | Numerical tests of the executable at the intended precision and a tolerance justified by the science |

It is possible to prove the first claim and fail either of the other two.
Keep all three answers in your report.

### Follow a pilot from start to finish

1. [Agent runbook](agent-guide.md) covers task selection, boundaries, decision points, and handoff. It includes a prompt for an agent in another checkout.
2. [Prepare the environment](setup.md) separates the project under test from the Axiom checkout and tests each dependency.
3. [Work through mode removal](projection-pilot.md) starts from a real scientific routine, reproduces a failure, and proves a corrected claim.
4. [Use external Lean results](lean-libraries.md) explains what to do when the automatic proof fails or only an assumed operator law is available.
5. [Audit numerical behavior](numerical-audits.md) compares a reference, Python execution, and a compiled JAX kernel.
6. [Record the result](report-template.md) gives a reusable evidence checklist and an example conclusion.

These pages describe the checkout containing them. Record its commit before
starting. For changing CI results, inspect the [run for the commit you use](https://github.com/guanyilun/axiom/actions).
