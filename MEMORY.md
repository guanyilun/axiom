# Axiom project memory

Axiom is a mathematical compiler for scientific computing. The agreed direction
is to use JAX as the primary high-performance execution backend, Lean for
mathematical verification and exact rational evaluation as an independent
numerical reference. JAX stays optional. Preserve a shared mathematical
program before backend-specific lowering.

## Development priorities

1. Execute the existing examples with JAX, including JIT, gradients and batching.
2. Share typed expressions across Lean, exact arithmetic and JAX. Keep solve
   explicit so the numerical backend can choose an algorithm.
3. Audit compiled kernels against exact references and benchmark against
   handwritten JAX. Keep proof reuse independent from JIT specialization.
4. Prove mathematical rewrites, starting with matrix-free normal products.
5. Represent sparse, diagonal and implicit operators explicitly.
6. Connect iterative solver residuals to objective error under a spectral
   lower bound. Track floating-point error separately.
7. Verify differentiation rules and check the gradient and Hessian of
   generalized least squares.
8. Persist proof and compilation artifacts with environment-aware invalidation.
9. Search over implementation candidates with AI, using proofs, numerical
   audits and synchronized hardware measurements as separate acceptance tests.

Use weighted least squares, the cancellation example and the generalized
least-squares mapmaker as regression cases. A theorem about exact real inputs
does not certify JAX lowering, device arithmetic, convergence or transformed
functions. A passing audit covers only the cases executed. Preserve the
specification independently of the implementation being optimized.

## Current baseline

The first execution milestone supports optional JAX, proof-gated JIT,
compiled audits, and a checked normal-product reassociation. Array programs
share captured instructions across interpreters. Operators retain their typed
expression graph with first-class solves. These two representations have not
yet been fully unified. The operator example uses dense inputs.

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
