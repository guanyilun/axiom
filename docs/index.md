# Testing Axiom on a research project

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

## Follow a pilot from start to finish

1. [Agent runbook](agent-guide.md) covers task selection, boundaries, decision points, and handoff. It includes a prompt for an agent in another checkout.
2. [Prepare the environment](setup.md) separates the project under test from the Axiom checkout and tests each dependency.
3. [Work through mode removal](projection-pilot.md) starts from a real scientific routine, reproduces a failure, and proves a corrected claim.
4. [Use external Lean results](lean-libraries.md) explains what to do when the automatic proof fails or only an assumed operator law is available.
5. [Audit numerical behavior](numerical-audits.md) compares a reference, Python execution, and a compiled JAX kernel.
6. [Record the result](report-template.md) gives a reusable evidence checklist and an example conclusion.

## Find an API or example

| Task | Reference |
|---|---|
| Start with a small Python calculation | [First check](../README.md#try-it-in-python) |
| Choose supported input types and contracts | [Public API](../LIBRARY.md#public-api) |
| Explore a new algorithm without an independent implementation | [Property discovery](../LIBRARY.md#discover-properties-and-sufficient-conditions) |
| Give a model a proof or conjecture task | [Conjecture format](../LIBRARY.md#check-model-generated-conjectures) and [intermediate facts](../LIBRARY.md#propose-intermediate-facts) |
| Verify a solver or reuse a proof | [Mapmaking example](../EXAMPLES.md#verify-a-generalized-least-squares-mapmaker) |
| Compare proved implementations | [Measured selection](../LIBRARY.md#select-a-measured-implementation) |

These pages describe the checkout containing them. Record its commit before
starting. For changing CI results, inspect the [run for the commit you use](https://github.com/guanyilun/axiom/actions).
