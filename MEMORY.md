# Axiom project memory

Axiom is a mathematical compiler for scientific computing. The agreed direction
is to use JAX as the primary high-performance execution backend, Lean for
mathematical verification and exact rational evaluation as an independent
numerical reference. JAX stays optional. Preserve a shared mathematical
program before backend-specific lowering.

## Development priorities

Make scientific programs independently accessible as mathematical objects.
Keep translation separate from the ability to prove a particular conjecture.
Use experiments from multiple domains to exercise general primitives.

1. Capture programs before choosing properties. Unify typed terms, dimensions,
   definedness and lowering across array and operator frontends.
2. Query the same captured graph for multiple mathematical properties.
3. Search for exact counterexamples and check witnesses in Lean.
4. Reason about abstract operators through explicit assumptions and hierarchical
   contracts. Track external models and proof dependencies.
5. Extend reusable theorem libraries and model-independent proof search.
6. Discover conjectures and sufficient conditions, checking satisfiability
   and avoiding vacuous assumptions.
7. Add piecewise, nonlinear and iterative semantics and differentiation rules.
8. Develop probability and statistical estimator properties.
9. Certify approximation bounds and optimize implementations with proofs,
   numerical audits and synchronized device measurements.

Use weighted least squares, the cancellation example and the generalized
least-squares mapmaker as regression cases. A theorem about exact real inputs
does not certify JAX lowering, device arithmetic, convergence or transformed
functions. A passing audit covers only the cases executed. Preserve the
specification independently of the implementation being optimized.

## Current baseline

`ax.capture` traces symbolic integer and real operator functions for independent
property queries, exact evaluation, Lean definition export and operator JAX
execution. `ax.find_counterexample` checks bounded rational grid witnesses
with Lean. The first experiment, `examples/template_removal.py`, refutes
sequential template removal and proves joint removal for template-span data
when the Gram matrix is invertible. No invertibility of the mask is needed.
`ax.discover` generates type-directed property queries. The bounded
`ax.sufficient_conditions` search recovers weighted orthogonality from
scalar products in the graph and fit invertibility from domain obligations.
Lean proves the conditional claim. The exact evaluator supplies a satisfying
input. Greedy minimization rechecks each deletion within the verification
budget. Named postcondition templates and a model-independent JSON proposer
extend discovery. See `examples/conjectures.py`. The proposal vocabulary is
shared with `ax.Proof`. Conjectures also allow bounded nested
expression construction. `ax.refine` uses checked counterexamples to choose
additional conditions or call a JSON feedback provider. Keep each original
goal and refutation visible. See `examples/refinement.py` for the first-mode
orthogonality experiment. Future work includes branching refinement search,
weaker bounds and Lean certificates of satisfiability.
Nested operator pipelines support external laws through `@ax.primitive`.
Keep each law as a call-site hypothesis in the linked Lean theorem and
surface it in `report.external_laws`. An unbound primitive is ASSUMED and dependent
helpers are CONDITIONAL. See `examples/transform_contracts.py`. Models are
total real operator expressions. Concrete transform validation, array
capture through this API and direct-sum witness certificates remain open.

`LeanLibrary` imports prebuilt modules from a single trusted Lake project.
A bound primitive must prove its exact contract via the supplied theorem.
Direct contracts can also use optional lemma hints. External checks bypass
cross-call caching. Inspect `report.environment` for direct artifact hashes.
The examples in `examples/lean_binding.py` and `examples/project_out.py`
exercise a coefficient round trip and a real mode-removal model. The latter
matches the isolated `sotodlib.mapmaking.utils.project_out` function at
sotodlib revision `f915bfab` on 81 two-sample integer-valued NumPy cases.
This was a local comparison of one function, not a full pipeline validation.
Keep external library pins compatible. Axiom currently targets Lean 4.34.0.

The first execution milestone supports optional JAX, proof-gated JIT,
compiled audits, and a checked normal-product reassociation. Array programs
use expression graphs with ordered assignments across formal, exact and JAX
interpreters. The shared `fold` traversal also drives exact and JAX operator
evaluation. Preserve discarded computations for definedness checks. Array
shape inference, symbolic sums and Lean operator translation retain specialized
logic. Operator graphs keep solves explicit.

Local Lean-checked equalities can drive bounded search on integer and operator
expressions. Plan verification replays selected applications in Lean using
specialized lemmas, explicit premises, congruence and transitivity. Each
specialization is proved once within the generated source. Search ranks
by expression size or a supplied score. Direct contracts expose individual
proof obligations. See `examples/rewrite.py` and `LIBRARY.md`.

Array identities from guarded or unconditional `@ax.implements` pairs now share contextual
traversal and bounded search with operator rules. Symbolic vector equality is
pointwise. Array plans certify the final graph against the original in Lean
and preserve the specification for exact audits. See `examples/array_rewrite.py`.
Array guards must match structurally after substitution. Array proof reports
now separate definedness, helper preconditions, equivalence, postconditions
and blocked dependencies.

`ax.optimize` selects among bounded array or operator candidates using Lean,
exact audits and synchronized JAX measurements. See `examples/optimize.py`.
Timings are workload-specific. No kernel is returned when every audit fails.

`ax.Proof(report)` accepts intermediate facts for direct integer and operator
predicate proofs. The JSON interface references existing terms by index.
Lean replays accepted facts in order inside the original theorem and any
specialized rewrite lemma. See `examples/proof_proposal.py`. Keep the proposal
source independent from the checker. Future work includes bounded multi-step
search, array lemma replay, deriving guards by implication and external model
integration.

Run `python -m examples.jax_benchmark` with `JAX_ENABLE_X64=1`. In one local
JAX 0.12.1 CPU run, the synchronized medians over seven warmed calls were
39 µs for the Axiom residual and 37 µs for handwritten JAX. For the 512 × 32
mapmaker they were 241 µs and 228 µs respectively. The first mapmaker call
took 293 ms for Axiom and 74 ms for handwritten JAX in that order. These are
observations from a single run with shared initialization, not performance
guarantees. Rebenchmark on the intended device.

The first opt-in operator optimization pass reassociates applications to
vectors and lowers diagonal products to row or column scaling. It checks
output equality and transfers inverse obligations in a separate Lean theorem.
See `examples/diagonal_mapmaker.py`. The pointing operator and normal matrix
are still dense. Future steps include sparse pointing operators, implicit
normal products and residual-based contracts for approximate iterative solves.
