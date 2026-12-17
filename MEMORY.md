# Axiom project memory

Axiom is a mathematical compiler for scientific computing. The agreed direction
is to use JAX as the primary high-performance execution backend, Lean for
mathematical verification and exact rational evaluation as an independent
numerical reference. JAX stays optional. Preserve a shared mathematical
program before backend-specific lowering.

## Development priorities

Prioritize generality across mathematical domains. Use an identity supplied
outside the compiler and applied to a different program as a regression test.

1. Unify typed terms, shape checking, substitution, definedness and lowering
   across operators, scalar projections, integers, predicates and array graphs.
   Preserve solves and symbolic finite sums until backend selection.
2. Extend the theorem library and local transformation rules. Reuse checked
   lemmas in larger proof constructions and make side conditions explicit.
3. Surface structured proof obligations throughout all frontends, including
   assumptions, matching theorems and the reasons automation stopped.
4. Search equivalent candidates with bounded cost models. Compare compiled
   kernels with synchronized benchmarks and audit them against exact references.
   Support sparse and implicit operators. Cache proofs independently of device
   specializations with environment-aware invalidation.
5. Let agents propose proof steps for unresolved goals and check them in Lean.
6. Verify differentiation rules, including gradients and Hessians.
7. Connect residuals to objective error under spectral assumptions, then
   develop certified floating-point bounds for approximate programs.
8. Search over implementations with AI, requiring independent checks of
   correctness, numerical behavior and measured performance.

Use weighted least squares, the cancellation example and the generalized
least-squares mapmaker as regression cases. A theorem about exact real inputs
does not certify JAX lowering, device arithmetic, convergence or transformed
functions. A passing audit covers only the cases executed. Preserve the
specification independently of the implementation being optimized.

## Current baseline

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
