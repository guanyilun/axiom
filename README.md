# Axiom

See the [Python library guide](LIBRARY.md) for installation, the public API and using Lean from another project.

Run `uv sync` for the [core library](src/axiom) or `uv sync --extra numerics` to include NumPy.

Axiom checks whether a mathematical program meets a specification supplied separately from its implementation. For every input satisfying the preconditions, the returned expression must be defined and satisfy every postcondition.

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

- `ax.Vector["n"]` introduces one shared length quantified over the natural numbers. Use pointwise addition, subtraction, multiplication, literal powers from 0 through 16, inner products and `ax.sum` to produce scalar results. Symbolic expansion is bounded. Matrices still require fixed sizes in this API.
- `@ax.implements(ref, requires=guard, ensures=post)` accepts named functions returning one scalar comparison each. The guard takes the inputs and must be total. The postcondition takes the inputs, the result and optionally extra universally quantified real scalars. Scalar division creates a nonzero obligation even if both formulas use the same denominator.
- Use direct positional calls. Specs may call specs. Implementations may also call decorated implementations. Each caller must establish the helper's precondition at every call. A failed dependency leaves the caller `UNKNOWN`. Inspect `steps` for the child proof or counterexample.
- A session reconstructs obligations on every pass and reuses successful checks in memory. Lean checks separate theorems. Python handles source translation, helper substitution and dependency tracking, all of which remain trusted. Ordinary calls skip contract checks. Numerical agreement and floating-point error bounds require separate evidence.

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

The decorator currently covers pure, acyclic, straight-line functions over mathematical integers with one integer result. Fixed positional parameters, keyword calls and integer defaults are supported. Avoid branching on symbolic values, including Python equality tests. A proof applies to the trace, not to arbitrary Python execution. The Python tracer and the linkage of independently checked Lean theorems remain trusted.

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
