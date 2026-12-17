# Axiom

Axiom is a mathematical compiler for scientific Python. Capture an algorithm,
ask whether a property holds, and inspect a Lean proof or a checked
counterexample. For supported programs, compile a numerical kernel with JAX
and compare its output with exact rational arithmetic.

Axiom is a research prototype. Pilot it alongside your existing tests.
Review the generated statement, its assumptions and the numerical cases
before relying on a result. The Python translation and JAX lowering remain
trusted.

## Start here

Use Python 3.11 or later. From a checkout, run `uv sync` and activate the
environment with `source .venv/bin/activate` on Linux or macOS. For JAX,
use `uv sync --extra jax` instead. See the [installation guide](LIBRARY.md#install-from-a-checkout)
for pip and use from other projects.

Try an exact calculation in the checkout with the core package alone.
The two programs below remove the same pair of templates from a map made
entirely of the second template.

```python
import sympy as sp
from examples.template_removal import DIMS, FIXED, seq, simultaneous

sky = {**FIXED, "w": sp.Matrix([1, 1, 0])}
print(seq.evaluate(sky, DIMS).T)           # Matrix([[0, 1/2, 1]])
print(simultaneous.evaluate(sky, DIMS).T)  # Matrix([[0, 0, 0]])
```

Why did the sequential fit leave a residual? After [setting up Lean](LIBRARY.md#lean-setup),
run the examples below from the same directory. The first three use the core
package. The last also needs JAX.

| Command | What to look for |
|---|---|
| `python -m examples.template_removal` | A checked counterexample and a proof for the joint fit |
| `python -m examples.refinement` | A second failure and sufficient conditions for a corrected theorem |
| `python -m examples.transform_contracts` | A conditional pipeline proof with its external transform law |
| `python -m examples.optimize` | Which mathematically equivalent kernels pass a numerical audit before timing |

### Choose a workflow

| Your question | Start with |
|---|---|
| Does an implementation match my reference? | [Specifications and implementations](#verify-an-implementation-against-a-mathematical-reference) |
| What can I prove about a new algorithm? | [Program capture](LIBRARY.md#capture-a-program) and [property discovery](LIBRARY.md#discover-properties-and-sufficient-conditions) |
| Can a model suggest a conjecture or a proof step? | [Conjectures](LIBRARY.md#check-model-generated-conjectures) and [intermediate facts](LIBRARY.md#propose-intermediate-facts) |
| Which assumptions does a pipeline rely on? | [External operator contracts](LIBRARY.md#external-operator-contracts) and [report statuses](LIBRARY.md#read-a-result) |
| Can I use a theorem from my own Lean project? | [Library imports and proof binding](LIBRARY.md#use-an-external-lean-library) |
| Can I reuse a proof after changing a helper? | [Incremental verification](#reuse-a-caller-proof-after-a-solver-edit) |
| Can I speed up a program without losing accuracy on my cases? | [Rewrite rules](#teach-axiom-an-equality), [JAX execution](#compile-verified-programs-with-jax) and [audits](#audit-numerical-accuracy) |

A proof covers the generated mathematical statement under its hypotheses.
A numerical audit covers the inputs tested. See the [public API](LIBRARY.md#public-api)
and [project roadmap](MEMORY.md) for supported operations and open work.

## Investigate a new algorithm

Run `python -m examples.template_removal` to test a masked-sky preprocessing
algorithm. Axiom captures a composition of matrix operations and solves, then
asks whether sequentially fitting and subtracting two templates removes a
map made entirely of the second template.

For templates `[1, 1, 1]` and `[-1, 0, 1]`, search finds mask `[1, 1, 0]`.
Lean checks that the proposed universal property fails. Exact arithmetic
gives the sequential residual `[0, 1/2, 1]`. A joint fit leaves zero.
[Property discovery](LIBRARY.md#discover-properties-and-sufficient-conditions)
finds sufficient conditions for the sequential claim. Both fits must be
defined for the proposed proof, and the search adds `u.T @ W @ v = 0`.
Lean proves the resulting theorem. The full mask `[1, 1, 1]` satisfies
the inferred conditions.
A separate Lean proof shows that joint fitting removes any input of the form
`T @ c` whenever `T.T @ W @ T` is invertible. The mask itself may be singular.

Run `python -m examples.refinement` for a second question. Does fitting
the second template preserve orthogonality to the first? Axiom finds a
weighted inner product of 1/2 on the same mask and [refines the conjecture](LIBRARY.md#build-expressions-and-refine-a-conjecture)
until Lean proves a conditional version.

See [program capture and property queries](LIBRARY.md#capture-a-program)
for the API, search bounds and assumptions. The
[conjecture example](LIBRARY.md#check-model-generated-conjectures) shows
how to check model proposals alongside reusable property templates.

## Reason about an external transform

Run `python -m examples.transform_contracts` to check a filter and
reconstruction pipeline. With [external operator contracts](LIBRARY.md#external-operator-contracts),
Lean checks the composition under a stated analysis–synthesis round-trip
law on the filtered coefficients. The pipeline reports `CONDITIONAL` and
lists the exact assumption in `report.external_laws`.

## Use a theorem from your own library

The [theorem-backed example](examples/lean_binding.py) specializes the
transform pair to synthesis by `S` and analysis by its transpose. Under
`S.T @ S = I`, an [external Lean theorem](examples/lean/AxiomExamples/TransformLaws.lean)
proves recovery of the input coefficients. Axiom checks the theorem against
the primitive's contract and checks that the caller supplies the premise.
The linked pipeline reports `PROVED` under that premise.

The [projection pilot](examples/project_out.py) models the real column-vector
case of `sotodlib.mapmaking.utils.project_out`. Does subtracting
`V.T @ (V @ d)` remove the modes? For `d = [1, 0]` and a single row
`V = [[1, 1]]`, the residual is `[0, -1]`. Its inner product with the
row is −1. Lean checks this counterexample and, using a separate library
lemma, proves orthogonality for every real input when `V @ V.T = I`.
This result covers the mathematical model. It leaves the NumPy implementation,
complex inputs and numerical error for separate checks.

Follow the [build and replay instructions](LIBRARY.md#use-an-external-lean-library)
to run both examples.

## Teach Axiom an equality

The [rewrite example](examples/rewrite.py) declares a theorem in Python,
checks it in Lean and uses it to turn two applications of a shared linear map
into one. The theorem is stated for rectangular matrices and applied to vectors
in a different program. Run `python -m examples.rewrite` with JAX and Lean
installed. See [local rewrite rules](LIBRARY.md#local-rewrite-rules) for
search, side conditions and proof inspection.

For arrays, [the weighted residual example](examples/array_rewrite.py)
registers a sum-to-dot-product identity and applies it inside a larger
objective. Run `python -m examples.array_rewrite` to check both proofs and
audit the compiled result. See [array rules](LIBRARY.md#array-rewrite-rules).

## Help Lean close an open goal

Run `python -m examples.proof_proposal` to see how an intermediate
invertibility fact lets Lean prove matrix cancellation. The
[proof proposal API](LIBRARY.md#propose-intermediate-facts) accepts a typed
predicate or a JSON object referring to terms in the original contract.
Each accepted fact is proved again inside the final theorem.

## Select a verified JAX implementation

Run `python -m examples.optimize` to compare two formulas for a squared
difference. `ax.optimize` checks each rewrite with Lean, audits the compiled
kernel on the supplied cases, and times only candidates that pass.
The [selection guide](LIBRARY.md#select-a-measured-implementation) explains
the search bound, timing method and numerical tolerances.

## Compile verified programs with JAX

Install the optional backend with `uv sync --extra jax` or
`python -m pip install '.[jax]'`. Set `JAX_ENABLE_X64=1` before starting
Python for float64 experiments. Lean is needed for verification and audits.
JIT execution alone works without Lean.

Save this example in a Python source file.

```python
import axiom as ax
import axiom.numpy as anp
import jax
import jax.numpy as jnp

@ax.spec
def energy(x: ax.Vector["n"]):
    return anp.sum(x ** 2)

@ax.jit(verify=True)
@ax.implements(energy)
def dot(x):
    return x @ x

x = jnp.arange(4.0)
print(dot.proof.status)           # PROVED
print(dot(x))                     # 14
print(jax.grad(dot)(x))           # [0, 2, 4, 6]
print(jax.vmap(dot)(jnp.stack([x, 2*x])))  # [14, 56]
```

The array frontend captures the straight-line program and its direct helper
calls once. Lean translation, exact reference evaluation and JAX lowering use
the same expression graph and preserve assignment order. Construct a new kernel after editing the source.
`axiom.numpy` currently exposes `sum`. Use ordinary Python operators for the
other supported array expressions.

For the [operator mapmaker](examples/mapmaker.py), provide the symbolic inputs
when building the kernel. Vectors are column matrices of shape `(n, 1)`.

```python
import axiom as ax
import numpy as np
from examples.mapmaker import mapmaker, d, P, W, m

solve = ax.jit(mapmaker, d, P, W, forall=(m,), verify=True, dtype="float64")
args = (np.array([[1.], [2.], [4.]]),
        np.array([[1., 0.], [0., 1.], [1., 1.]]), np.diag([1., 2., 3.]))
print(solve(*args))
print(solve.audit([args]))
```

`ax.solve` stays explicit in the operator graph. Lean uses inverse
multiplication with an invertibility obligation, while JAX uses
`jax.numpy.linalg.solve`. The [normal product](examples/jax_normal.py)
checks that applying three operators successively is equivalent to multiplying
by the dense normal matrix. Its implementation avoids explicitly forming that
matrix. The example still takes dense inputs.

### Optimize diagonal weights

For independent observations, pass a column of weights instead of a dense
weight matrix. The [diagonal mapmaker](examples/diagonal_mapmaker.py)
uses `ax.diagonal(w)` in its equations and requires positive entries in
`w` and an injective pointing operator. Lean derives positive definiteness
of the diagonal operator from those entrywise inequalities.

```python
import axiom as ax
from examples.diagonal_mapmaker import mapmaker, d, P, w, m

kernel = ax.jit(mapmaker, d, P, w, forall=(m,), optimize=True, verify=True)
print(kernel.plan.rules)            # ('scale_cols', 'associate_vector', 'scale_rows')
print(kernel.proof.status)          # PROVED
print(kernel.rewrite_proof.status)  # PROVED
```

Run `python -m examples.diagonal_mapmaker` to execute and audit this kernel.
With `optimize=True`, the operator compiler looks for products ending in
a column vector and applies the rightmost operator first. A diagonal factor
on the left scales rows. One on the right scales columns. For \(n\)
observations and \(p\) map pixels, this example takes \(n\) weights and
avoids forming the \(n \times n\) diagonal matrix. It still constructs the
\(p \times p\) normal matrix and uses a direct solve.

The original expression remains in `kernel.ir.contract.output`. The JAX
backend executes `kernel.plan.output`. The separate rewrite theorem assumes
the original inverse obligations, proves that the new inverses are defined,
and checks equality of the two outputs. With `verify=True` both proofs must
succeed. With verification disabled the rewrite remains unchecked until an
audit requests its proof. Reassociation can change rounding, so optimization
is opt-in and the audit compares the optimized output to the original exact
reference. Exact audits can materialize dense matrices and are intended for
small test cases.

### What a kernel guarantees

- `ax.jit(fn)` defaults to `NOT_CHECKED`. With `verify=True`, Axiom requires
  a successful Lean check before constructing the JAX callable. JAX then
  specializes on execution inputs. Repeated calls do not invoke Lean.
- `kernel.ir` and `kernel.proof` describe the original mathematical program.
  JAX lowering and device arithmetic are trusted. Gradients, batching and
  further compilation do not acquire a proof of their own.
- The kernel checks dimensions when tracing. Callers are responsible for
  assumptions such as symmetry, positive definiteness and injectivity.
- `kernel.audit(cases)` compares synchronized device results against exact
  arithmetic on the original supplied values, including any loss from
  conversion to the kernel dtype. For operator contracts the reference is
  the exact implementation expression. For equivalence checks it is the
  independent specification. The audit records device, JAX version, output
  dtype, x64 setting and input shapes in `report.executions`.
- An audit checks individual cases. It gives no universal floating-point
  error bound. Set tolerances for the working precision. A requested
  float64 kernel raises an error when JAX x64 is disabled.

Run the compiled cancellation experiment and synchronized benchmark from the
repository root with the optional backend installed.

```sh
JAX_ENABLE_X64=1 python -m examples.jax_audit
JAX_ENABLE_X64=1 python -m examples.jax_benchmark
```

The benchmark checks outputs against handwritten JAX, times the first call
separately and reports median warmed execution. First-call timing includes
backend initialization and compilation effects. Treat results as local to the
current device and software stack.

## Verify an implementation against a mathematical reference

Put both functions in a Python source file. Once Lean is set up, run the file with `uv run python`.

```python
import axiom as ax

@ax.spec
def power(b: ax.Vector[2], D: ax.SymmetricMatrix[2]):
    return b.T @ D @ b

@ax.implements(power)
def optimized(b, D):
    x = b[0]
    y = b[1]
    return D[0, 0] * x**2 + 2 * D[0, 1] * x * y + D[1, 1] * y**2

result = ax.verify(optimized)
print(result.status)  # PROVED
print(result.source)  # Lean statement and proof
```

The decorators preserve ordinary calls. The verifier reads both functions from source, pairs inputs by position and expands their outputs into exact real polynomials. Each independent input entry becomes a universally quantified variable. Symmetric matrices share a variable between mirrored entries. Lean checks each output equality. No handwritten proof is needed for this example.

Run `uv run python -m examples.quadratic` for the [three-component version](examples/quadratic.py). It checks a deliberate missing factor and uses `ax.verify(expanded, against=general_power)` to ask whether the same optimization works without symmetry. The optional `against` argument selects an explicit reference, including for an undecorated implementation.

- Declare inputs on the spec with `ax.Real`, `ax.Vector[n]`, `ax.Matrix[m, n]` or `ax.SymmetricMatrix[n]`. For an unannotated spec supply all shapes positionally to `ax.verify`.
- Use positional arguments, straight-line local assignments, literal indices, `.T`, `@`, real scalar arithmetic with `+`, `-`, `*` and nonnegative integer powers. Literal indexing and matrix shapes require fixed dimensions. Vectors use one-dimensional NumPy transpose semantics. Float literals denote their exact binary values.
- `PROVED` covers the source expressions under those assumptions. The Python translator is trusted. Runtime inputs are unchecked, and the proof gives no rounding or overflow guarantee.
- `REFUTED` includes a Lean-checked witness in `result.counterexample`. Convert tuples to arrays for NumPy evaluation. The current search tries one deterministic assignment. If neither direction succeeds, the result is `UNKNOWN`. Unavailable source, unsupported syntax and incompatible shapes give `UNSUPPORTED` with diagnostics.

## Verify a composition for every vector length

Run `uv run python -m examples.least_squares` to check the [full example](examples/least_squares.py). The two implementations share a weighted inner product. One expands the quadratic objective, the other computes a minimizer.

```python
from examples.least_squares import fast_objective, fit
import axiom as ax

session = ax.Session()
quadratic = session.verify(fast_objective)
minimum = session.verify(fit)
print(minimum.status, minimum.dependencies)
print(minimum.steps[0].reused)  # same helper theorem
print(minimum.source)           # caller theorem
```

For arbitrary real vectors of the same finite length, write
\(Q(t)=\sum_i w_i(y_i-tx_i)^2\) and \(A=\sum_i w_ix_i^2\).
The reference returns \(r=\sum_i w_ix_iy_i/A\). The contract requires \(A>0\)
and compares \(Q(r)\) with \(Q(t)\) for every real \(t\). Lean checks the
nonzero denominators, equality with the reference and the inequality using
\(Q(t)-Q(r)=A(t-r)^2\). The guard is a premise. The caller remains
responsible for establishing it on concrete data.

- `ax.Vector["n"]` introduces one shared length quantified over the natural numbers. Use pointwise addition, subtraction, multiplication, literal powers from 0 through 16, inner products and `ax.sum`. Results can be scalar or vector-valued. Lean checks vector equality at every index. Symbolic expansion is bounded. Matrices still require fixed sizes in this API.
- `@ax.implements(ref, requires=guard, ensures=post)` accepts named functions returning one scalar comparison each. The guard takes the inputs and must be total. The postcondition takes the inputs, the result and optionally extra universally quantified real scalars. Scalar division creates a nonzero obligation even if both formulas use the same denominator.
- Use direct positional calls. Specs may call specs. Implementations may also call decorated implementations. Each caller must establish the helper's precondition at every call. A failed dependency leaves the caller `UNKNOWN`. Inspect `steps` for the child proof or counterexample.
- A session reconstructs obligations on every pass and reuses successful checks in memory. Lean checks separate theorems. Python handles source translation, helper substitution and dependency tracking, all of which remain trusted. Ordinary calls skip contract checks. Numerical agreement and floating-point error bounds require separate evidence.

## Verify a generalized least-squares mapmaker

Run `python -m examples.mapmaker` with the [Lean environment](LIBRARY.md#lean-setup)
configured. The [example](examples/mapmaker.py) proves that a linear solve
minimizes a separately specified weighted residual over every competing map.

```python
import axiom as ax

M, D = ax.Space("Map"), ax.Space("Data")
P = ax.LinearOperator("P", M, D)
W = ax.LinearOperator("W", D, D)
d, m = ax.vector("d", D), ax.vector("m", M)

@ax.spec
def objective(x, d, P, W):
    r = d - P @ x
    return ax.scalar(r.T @ W @ r)

@ax.verified(
    requires=lambda d, P, W: (ax.positive_definite(W), ax.injective(P)),
    ensures=lambda d, P, W, result, m:
        objective(result, d, P, W) <= objective(m, d, P, W),
)
def mapmaker(d, P, W):
    return ax.solve(P.T @ W @ P, P.T @ W @ d)

report = ax.verify(mapmaker, d, P, W, forall=(m,))
print(report.status)  # PROVED
```

The dimensions of `Map` and `Data` are independent natural numbers. Each
`ax.vector` is a column with exactly one column index. `ax.scalar` extracts
the sole entry of a 1 × 1 expression. The competitor `m` is universally
quantified and passed only to the postcondition, after the result.

Lean derives invertibility of \(P^T W P\) from symmetry and positive definiteness
of \(W\) and injectivity of \(P\). It then derives the normal equations and
residual orthogonality. The [matrix lemmas](src/axiom/MatrixProofs.lean) use
orthogonality to establish the identity

\[
Q(m) = Q(\hat m) + (P(\hat m-m))^T W (P(\hat m-m)).
\]

The last term is nonnegative. Lean checks these steps together in the generated
theorem, without expanding matrix entries. The theorem establishes exact
optimality. It gives no error bound for a floating-point solver.

This example traces pure Python on symbolic operators. For an exact check,
supply rational SymPy column matrices for vectors, including the competitor,
and dimensions keyed by space name. See the [exact tests](tests/test_mapmaker.py).

### Verify a solver and its caller together

The [composed mapmaker](examples/composed_mapmaker.py) delegates the solve
to a helper whose contract only mentions the linear system.

```python
@ax.verified(
    requires=lambda A, b: ax.invertible(A),
    ensures=lambda A, b, result: ax.equal(A @ result, b),
)
def solve_system(A, b):
    return ax.solve(A, b)
```

Run `python -m examples.composed_mapmaker`. Inspect `report.source` to see
Lean prove the helper contract for arbitrary inputs, establish invertibility
at the call site and apply the helper theorem. Repeated calls with the same
input spaces share one declaration. Each call needs its own preconditions,
even if its result is discarded.

### Reuse a caller proof after a solver edit

Run `python -m examples.incremental_mapmaker`. The [demo](examples/incremental_mapmaker.py)
checks the original program twice, then adds a double transpose to the
solver result. The change preserves the solver contract.

| Lean check | First pass | Unchanged | Edited solver |
|---|---|---|---|
| Solver implementation | Proved | Reused | Proved |
| Optimality from the solver contract | Proved | Reused | Reused |
| Application to the concrete solver | Proved | Reused | Proved |

The composition theorem quantifies over an arbitrary solver result subject
to its contract. It must establish each guard before using that call's
guarantees. An implementation detail omitted from the contract cannot
justify the caller's proof. The final theorem imports the checked modules
and instantiates the composition theorem with the concrete result.

`report.steps` records each check and its `reused` flag. A successful
`report.source` contains a standalone Lean program that can be checked after
the session closes. In a `with ax.Session() as session:` block, Lean modules
are kept in a private temporary directory until block exit. Only successful
checks are cached. Start a fresh session when changing Lean or mathlib.

Operator helpers accept symbolic matrices and vectors and can return a matrix,
vector or scalar projection. Use `forall` on the outer contract. Nested helpers
with additional quantified arguments and recursive calls are unsupported.
The tracing restrictions of [predicate contracts](#predicate-contracts) apply.

### Check an operator implementation from source

Passing symbolic operators to `@ax.implements` verification uses the same typed
expressions and Lean backend as operator contracts. For example, save this
code in a Python file with the space declarations above.

```python
@ax.spec
def normal(P, W):
    return P.T @ W @ P

@ax.implements(normal)
def regrouped(P, W):
    return P.T @ (W @ P)

print(ax.verify(regrouped, P, W).status)  # PROVED
```

Use unannotated specifications for this interface. Source translation supports
straight-line assignments, transpose, operator sums, differences, products,
column concatenation, inverses, solves, scalar projections and calls to other
specifications. It tracks inverse obligations even in discarded assignments.
Named `requires` and `ensures` functions can use operator predicates and
scalar comparisons. See the [source mapmaker test](tests/test_operator_calls.py)
for simultaneous equivalence and optimality. Fixed arrays and pointwise
`Vector["n"]` polynomials retain their existing specialized translations.

## Audit numerical accuracy

Run the [cancellation experiment](examples/numerical_audit.py) with Lean and optional NumPy.

```sh
uv run --with numpy python -m examples.numerical_audit
```

Both implementations satisfy the same exact theorem. In the experiment,
`x = w = np.ones(2)`, `y = np.array([t - 1, t + 1])` and the fitted coefficient
is set to `t`. The objective is exactly 2 throughout the sweep.

| Implementation | Lean | Local float64 sweep from 1 through 10¹² |
|---|---|---|
| Expanded quadratic | PROVED | First failure at 10⁸, returned 0 instead of 2 |
| Residuals first | PROVED | Passed all 13 offsets |

The expanded formula subtracts large rounded terms, losing the small residual.
Prefer the residual form here.

```python
import axiom as ax
from examples.numerical_audit import cases, fast_objective, residual_objective

report = ax.audit(fast_objective, cases(), rtol=1e-12, atol=0)
print(report)
if report.numerical.status == "FAILED":
    # Replay the same inputs without invoking Lean.
    replay = ax.check_numerics(residual_objective, *report.numerical.inputs)
    print(replay.status)
```

Supply a nonempty iterable of positional input tuples for an annotated
`@ax.implements` function. The audit runs verification once, then executes
the actual Python implementation for each case. Use finite real scalars and
NumPy arrays. Shape and symmetry violations raise an error. A false entry
precondition or division by zero in the reference gives `OUT_OF_DOMAIN`.
The audit stops on the first invalid case or failure.

The checker interprets the reference with rational arithmetic on the exact
values of the supplied inputs and literals, including any rounding already
present in them. For each output entry it checks
`abs(computed - expected) <= atol + rtol * abs(expected)`. The defaults are
`atol=0` and `rtol=1e-12`. A nonfinite output fails. Relative error is
undefined when the expected value is zero. Choose tolerances for your units and
precision. Exact arithmetic can be expensive, so start with small arrays.

`PASSED` covers the sampled outputs only. It provides no universal rounding
bound and does not check floating-point postconditions or intermediate values.
The formal and numerical statuses remain separate.

## Predicate contracts

```python
import axiom as ax

def reverse_index(i, n):
    return n - 1 - i

def valid(i, n):
    return 0 <= i, i < n

def reversed_position(i, n, j):
    return 0 <= j, j < n, ax.equal(i + j, n - 1)

i, n = ax.Int("i"), ax.Int("n")
report = ax.verify(reverse_index, i, n, requires=valid, ensures=reversed_position)
print(report.status)  # PROVED
print(report.source)  # The generated Lean theorem

bad = ax.contract(lambda i, n: i, i, n, requires=valid, ensures=reversed_position)
print(bad.find_counterexample())  # {'i': 0, 'n': 2}
```

Returning the original index always stays in bounds. Only the equation in the specification tells us that it fails to reverse the index.

The same interface describes a linear solve by the equation its result must satisfy.

```python
X, Y = ax.Space("X"), ax.Space("Y")
A = ax.LinearOperator("A", X, X)
B = ax.LinearOperator("B", Y, X)
report = ax.verify(ax.solve, A, B,
    requires=lambda a, b: ax.invertible(a),
    ensures=lambda a, b, result: ax.equal(a @ result, b))
```

[Contracts](src/axiom/contracts.py) collect assumptions, inverse obligations and goals. The [Lean backend](src/axiom/lean.py) quantifies inputs and space dimensions and attempts a proof. Its tactics cover linear integer arithmetic and a small collection of matrix rewrites.

- `PROVED` means Lean checked the generated implication. Inconsistent assumptions can make it vacuous. A weak specification can admit unintended programs.
- `UNKNOWN` means no accepted proof. Inspect `report.diagnostics`. This also covers compilation failures.
- `contract.check(bindings, dimensions)` returns `CHECKED`, `REFUTED`, `UNDEFINED` or `OUTSIDE_PRECONDITION` on one input. Integer grid search can supply a witness. An empty search proves nothing.

Use pure straight-line expressions. Python builds a symbolic graph once. The guarantee covers the returned graph and specification, excluding discarded operations, side effects, Python branches, loops, machine overflow and floating point. Use `ax.equal` for mathematical equality. Python `==` compares expression structure and can silently select a branch during tracing. Treat the trace, the translator and the interpretation of the specification as trusted.

## Verify ordinary nested calls

Run `uv run python examples/nested.py` to change an encoder body and its contract separately. The [example](examples/nested.py) checks the round trip without listing pipeline stages.

```python
import axiom as ax

@ax.verified(ensures=lambda x, y: ax.equal(y, x + 1))
def encode(x):
    return x + 1

@ax.verified(requires=lambda y: y > 0, ensures=lambda y, x: ax.equal(x + 1, y))
def decode(y):
    return y - 1

@ax.verified(requires=lambda x: x >= 0, ensures=ax.equal)
def pipeline(x):
    return decode(encode(x))

session = ax.Session()
report = session.verify(pipeline)
print(report.status)
for step in report.steps:
    print(step.name, step.dependencies, step.proof.status, step.reused)
```

Here `ensures=ax.equal` compares the original argument to the final result. The caller must establish that the value passed to `decode` is positive. It can use only the guarantee on `encode` and its own precondition to do so. If the encoder guarantees only `y > x`, both functions still satisfy their local contracts, but the round trip no longer follows. Axiom returns `UNKNOWN`.

Normal calls such as `pipeline(5)` run Python. Verification traces each reachable decorated function once per pass, records each call separately and checks its preconditions even for discarded results. A shared helper has one proof step. Undecorated helpers are traced inline. Use `ax.verify(pipeline)` for a single pass or reuse a session to cache proofs after edits. A bare `@ax.verified` on the entry point takes its specification from `session.verify(pipeline, requires=..., ensures=...)`. Nested functions need their own postconditions.

The integer path shown here covers pure, acyclic, straight-line functions with one integer result. For matrix and vector helpers, see [operator contracts](LIBRARY.md#operator-contracts). Fixed positional parameters, keyword calls and integer defaults are supported. Avoid branching on symbolic values, including Python equality tests. A proof applies to the trace, not to arbitrary Python execution. The Python tracer and the linkage of independently checked Lean theorems remain trusted.

## Verify an explicit pipeline incrementally

Run `uv run python examples/pipeline.py` to see which Lean checks are reused when the zero-to-one-based index converter changes. The [example](examples/pipeline.py) proves that converting there and back recovers the original index.

```python
session = ax.Session()
inc = ax.Component("increment", lambda x: x + 1,
                   ensures=lambda x, y: ax.equal(y, x + 1))
dec = ax.Component("decrement", lambda x: x - 1,
                   requires=lambda x: x > 0,
                   ensures=lambda x, y: ax.equal(y + 1, x))
report = session.verify([inc, dec], ax.Int("x"),
                        requires=lambda x: x >= 0, ensures=ax.equal)
for step in report.steps:
    print(step.name, step.proof.status, step.reused, step.dependencies)
```

Each component receives the preceding result as its first argument. Any other arguments pass through unchanged. [Session](src/axiom/modular.py) generates separate Lean theorems for the implementations and their composition. The latter must prove each call's preconditions before using its guarantees and works for **every** intermediate result allowed by those guarantees. In the example above, removing the pipeline precondition leaves the decrement call unjustified.

- `PROVED` requires successful checks for all implementations and the composition.
- `CONDITIONAL` means the composition passed but some implementation guarantee remains unproved. Pass `None` as an implementation to record an explicit assumption. Inspect each step to distinguish `ASSUMED` from `UNKNOWN`.
- `UNKNOWN` means the composition itself was not established. Inspect `step.proof.source` and `step.proof.diagnostics` for the exact theorem and Lean output.

Only successful checks are cached, by full generated Lean source within a session. A changed contract can invalidate both its local theorem and the composition. An implementation rewrite preserving the contract leaves the composition reusable. Start a fresh session if the Lean environment changes. The explicit list interface supports linear chains over mathematical integers. Python links the separately checked obligations, so the translator and composition bookkeeping remain trusted.
