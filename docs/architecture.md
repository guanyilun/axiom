# Axiom architecture: trace once, interpret in several ways

Axiom's typed mathematical IR, the [core](core.md), defines the program under
discussion. Native tracing is the preferred way to construct a new program
from trusted Python, and source parsing remains available. JAX is an optional
execution target. A scientist can state and prove a property before choosing
an implementation, precision or device.

Both frontends produce a `Program` whose body the exact interpreter and the
Lean renderer consume, including [vectors of symbolic length](#weighted-least-squares).
The [executable example](#executable-example) runs the path through JAX for
two functions. Exact rewrites, numerical lowering and the JAX backend are
internal interfaces. The [v1 semantics](semantics.md) govern the public APIs.

```text
  trusted Python       source subset       explicit construction
       │                     │                       │
  native trace            AST reader                 │
       └─────────────────────┼───────────────────────┘
                         Program
                  inputs + strict body
                    │       │       │
                exact     Lean      lower with a numerical policy
                checks    proofs                │
                                          numerical program
                                                │
                                    ┌───────────┴──────────┐
                                  NumPy             JAX primitives
                                                           │
                                                     JIT / device
```

## Layers

A module imports only its own layer and the layers below it. Frontends and
backends stand side by side and do not import each other.

| Layer | Holds | Must be right for a proof to mean what it says |
|---|---|---|
| Core | Expressions, types, binding, obligations | Yes |
| Language | Programs, contracts, the functions of `axiom.numpy`, exact values | Yes |
| Frontends | Reading and tracing Python into programs | Yes: Lean proves a claim about the program they build |
| Backends | Lean statements and proofs, JAX, numerical lowering | The Lean statement, yes. The proof text is checked by Lean |
| Verification | Splitting a claim into Lean checks and combining the reports | Yes |
| Tools (`axiom.tools`) | Rewriting, discovery, optimization, audits, error bounds, `ax.jit` | No for proofs: Lean checks what they propose. An audit, an error bound or a compiled kernel is evidence of its own kind |

The lists of modules are in [the test](../tests/test_architecture.py) that
checks every import, including those inside functions. It also lists the few
exceptions with their reasons, such as `Program.to_lean()`.

A new node belongs in the core only if it cannot be built from existing nodes
and is needed to say what a program means, what is claimed about it, or how
programs combine. For example, `zeros_like` is a composite, not a node.

The same holds for facts. Axiom keeps those that can be stated without naming a
method or a use. Others belong in a [package](packages.md) outside it.

## What passes between modules

| Interface | Responsibility |
|---|---|
| `capture(fn, inputs) -> Program` | Execute trusted code with symbolic inputs. Record operations in evaluation order. |
| `from_source(fn, inputs) -> Program` | Parse the supported subset without calling the function. |
| `Program(inputs, body)` | Ordered, distinct typed variables and a closed body relative to those inputs. The result sort and domain follow from the body. |
| `ax.verify(program, against=reference, requires=guard)` | [Check scalar or vector program equality and definedness](captured-programs.md#check-a-captured-program-against-a-source-reference) under a total guard. |
| `transform(program, rule, guard=...) -> ExactStep` | Propose a scalar or vector rewrite with a source, target and total guard. |
| `backends.rewrites.check(first, *rest) -> Report` | Ask Lean to check every rewrite and compose the results. |
| `numerical.lower(program, policy, n=None) -> NumericalProgram` | Select a dtype and lower to ordered scalar or vector instructions. |
| `backends.jax_program.build(plan, jit=True)` | Produce a callable that returns a validity flag and a result. |

These interfaces are internal; `ax.trace` remains the public entry point for
linear operators. The core depends only on the standard library, not on
execution libraries or Lean. Both frontends construct the same nodes. A tape
is temporary builder state. Backend code consumes the frozen program and never
calls the user's function again.

Keep occurrence information alongside the program. An AST occurrence has a source
span. A native trace has an operation index, input bindings and call context,
with source locations only when available. Never invent a span. A proof about a
trace without source provenance is scoped to the captured program. It cannot be
reported as a v1 source certificate.

## How the layers are tested against each other

Lean proves a claim about the program Axiom built. That this program is the one
you wrote, and that the kernel computes it, is tested and not proved. The
[random programs](../tests/foundations/test_random_programs.py) do this on
source text that NumPy also runs, on exact rational numbers and arrays of up
to three entries, the empty ones included:

| Compared with NumPy | Finds mistakes in |
|---|---|
| The exact value and domain of the captured and the parsed program | reading Python |
| The value and domain that Lean computes from the generated definitions | stating a program in Lean |
| `kernel(...)` and `kernel.checked(...)` in float64 | compiling |

The tests also break each of these steps on purpose and must notice. They cover
arithmetic, comparisons, reductions, running sums, indexing, updates, products,
branches, `fori_loop` and `ax.vmap`. They do not cover functions such as `exp`,
`while_loop`, linear operators or the "for every n" in a Lean statement.

### Checking one kernel in Lean (experimental)

`axiom.tools.kernel_check.check_kernel(f, sizes={"n": 2000})` traces the kernel of
an `@ax.implements` function once and [reads](../src/axiom/tools/jaxpr_reader.py) that
trace, JAX's own description of the kernel, back as a program. Lean then proves, for
all inputs of that size that satisfy the guard, that every operation of the kernel is
defined and that it equals the specification. The result holds the executable
compiled from the same trace.

This covers arithmetic, functions of entries, comparisons, reductions, running sums,
matrix products, reading and updating at literal positions such as `x[-1]`, rows of a
matrix with `ax.vmap`, the loops `fori_loop`, `scan` and `while_loop`, and the branches
of `lax.cond`. A loop that needs `invariant=` or `decreases=` in `ax.verify` needs it
here too. Only the selected branch must be defined, except inside `ax.vmap`: there JAX
evaluates both branches for every row, so both must be. `UNSUPPORTED` are solves, loops
up to the index of another loop, nested `vmap` with an entry for each pair of rows, and
branches inside `ax.vmap` that use a row of a matrix. JAX moves positions that are out
of range back into it, so every position must be known to be in range: a number or a
loop's index. The
numbers are exact reals: rounding, XLA and the device are not covered, and a kernel
whose constant had to be rounded, such as `0.1` in float32, is `UNKNOWN`. The reader
itself is trusted, so it shares no code with the compiler and refuses every primitive
and parameter it does not know.

## Native scalar capture

This internal example runs without JAX or a source file.

```pycon
>>> from axiom.core import REAL, Var, obligations
>>> from axiom.frontends.tracing import capture
>>> from axiom.backends.exact import evaluate
>>> x = Var("x", REAL)
>>> def twice_inverse(x):
...     y = 1 / x
...     return y + y
>>> p = capture(twice_inverse, (x,))
>>> len(obligations(p.body))
1
>>> evaluate(p.body, {x: 3})
Fraction(2, 3)

```

For an inspectable function, `axiom.frontends.python.from_source(fn, inputs)`
returns the same program container without executing the function. Pass a tuple
of distinct `Var` objects in parameter order: reals, or arrays with named sizes.
[Functions Axiom knows](functions.md) and [loops](loops.md) list what both
frontends record. The tape index is the position
of each strict binding from outermost to innermost. No call context or
source certificate is emitted yet. Ordinary helpers execute inline and no decorator
contracts are checked during capture. Passing a frozen `Program` to `ax.verify` checks its exact semantics. Decorated functions keep their source-based verification paths.

## Capture is an explicit trust decision

Tracing runs Python. Never fall back from source inspection to execution.
Start with pure straight-line scalar arithmetic. Python computes static values
before capture, so `1 / 10` evaluated by Python becomes the binary float literal
seen by the tracer. Exact rational construction must be explicit. A proof
applies to that specialization. Retrace before reusing evidence for a new
capture and include captured constants and input sorts in its identity.

Reject symbolic branching, conversion to concrete scalars and unsupported
primitives. Python side effects and introspection can escape operator overloading.
Purity is a caller assumption. The tracer cannot certify arbitrary Python.
[Explicit program helpers](captured-programs.md#compose-captured-programs) preserve
their frozen contract and ordered operands in a strict `Call` binding. The
[Lean emitter](../src/axiom/backends/calls.py) visits dependencies before their
callers. It emits one theorem per distinct helper contract in the generated
file and applies it to each call, including discarded results. Each caller
proves the guard on the actual operands and includes both the guard and the
implementation domain in its own domain. The caller uses the helper equality
to rewrite results to the specification. The complete file is the session
cache key within the current proof environment.

With [persistent reuse](captured-programs.md#reuse-helper-proofs-across-sessions)
enabled, the [module builder](../src/axiom/backends/artifacts.py) compiles
each helper in dependency order. Module names depend on the generated body,
direct imports, Lean version and proof context. Each import carries its own
dependency identity, so changing a leaf changes the keys of its ancestors.
Labels such as `Helper0` are local to a report and never determine module
identity. The session still provides a standalone source file for replay.

This mode trusts the local cache just as it trusts the selected Lean project.
A missing or mismatched checksum triggers recompilation. Only checked modules
are published, and only the modules needed for the current graph are staged
for import. The [tests](../tests/foundations/test_artifacts.py) change the
caller in a fresh process, damage a module, replay after deleting the cache
and verify that a failed helper leaves no reusable module.

Exact evaluation and numerical lowering execute the guarded implementation.
For expression passes such as `obligations`, use
`axiom.helpers.expand_calls(program.body)` to get ordinary strict lets.
Expansion erases proof dependencies, so retain the original program for
verification. Calls in a reference or guard are currently unsupported.

The trace records **every evaluated primitive**, including unused ones. Bind
each result once with a fresh variable. Close the tape into strict `Let` nodes.
For example, both of these bodies require a nonzero input.

```python
def ratio(x):
    return x / x

def discard(x):
    _unused = x / x
    return 1
```

The second body is `let t = x / x in 1`. Walking backward from the returned
constant alone would silently enlarge its domain. Extract obligations before
dead code removal and preserve them through rewrites, for example with
`Require(x ≠ 0, 1)`. Frontend agreement means equal domains and equal values
where defined. Temporary names and graph shapes can differ.

## What a transformation must prove

Write D_P(x) for definedness of program P, and G(x) for the declared input guard.
A reference can describe a set of acceptable results S(x, y). For implementation
P the claim is

```text
∀ x, G(x) → D_P(x) ∧ S(x, P(x)).
```

Include definedness of the specification wherever it is partial. For a reference
function F and exact equality, this includes D_F(x) and P(x) = F(x).

| Step from P to Q | Required on inputs satisfying G |
|---|---|
| Exact rewrite | D_P ↔ D_Q, and P = Q wherever defined |
| Implementation refinement | D_P, D_Q and the declared relation between P and Q |
| Absolute error bound | Both defined, ε ≥ 0 and abs(Q − P) ≤ ε in a common mathematical representation |

To chain steps, prove the next guard from the available premises and compose
the relations. Two absolute errors add by the triangle inequality when they
bound successive outputs in the same metric at the same input. Passing an
approximation through a new function needs a stability argument. For example,
an error ε in x can become 100ε in 100x. An expectation claim needs its own
measure and integrability obligations.

Keep a proposed step separate from its evidence. A successful proof identifies
the exact claim, program, relation, assumptions and checked dependencies.
A cached proof must match those and the proof environment. A changed numerical
policy invalidates numerical evidence without invalidating an unchanged real theorem.

### Checking exact rewrites

The following example requires Lean. The first rule cancels a quotient and
retains the nonzero condition. The second removes that condition under an
explicit guard. Lean must prove that positive inputs satisfy the second guard.

```python
from axiom.backends.rewrites import check
from axiom.core import REAL, Binary, Constant, Var
from axiom.frontends.tracing import capture
from axiom.transforms import simplify
from axiom.transforms.exact import transform

x = Var("x", REAL)
p = capture(lambda t: t / t, (x,))
positive = Binary("lt", Constant(0), x)
nonzero = Binary("ne", x, Constant(0))

safe = transform(p, simplify)
assert check(safe).status == "PROVED"
assert check(transform(p, lambda _: Constant(1))).status == "UNKNOWN"

first = transform(p, simplify, guard=positive)
second = transform(first.target, lambda _: Constant(1), guard=nonzero)
report = check(first, second)
assert report.status == "PROVED"
```

The first guard fixes the scope of the entire chain. Adjacent steps must
share the same intermediate program, including input identities and order.
The checker rebuilds every step from the program bodies. In `report.source`,
`preserved` proves domain equivalence and value equality on the original
domain. Replay with Lean in the configured project. `UNKNOWN` means no
certificate was established. It does not by itself refute a proposal.

The separate source-based `Theorem.on` path checks direct unary scalar
implementation helpers one level deep. It binds the actual argument once,
retains the helper guard and body, and instantiates the helper proof at each
call site. Native capture preserves explicit `ax.helper` calls separately.

## Numerical execution

The [lowering pass](../src/axiom/numerical.py) records input slots, ordered
instructions and a result slot. A strict binding allocates its value once,
including a discarded operation, and a node shared under the same bindings is
evaluated once. Inputs may be real scalars, vectors of fixed or symbolic
length, fixed-size matrices or linear operators whose space sizes come from
the input arrays. The instructions cover arithmetic, comparisons, sums,
products, indexing, transposes, calls inlined from their lowered programs and
the operator primitives `inv`, `solve`, column blocks, diagonals and row or
column scaling. Quantifiers and expectations are outside the executable
subset. An estimator or discretization requires an explicit refinement step.

The [JAX backend](../src/axiom/backends/jax_program.py) is the only one. `ax.jit`
lowers once per traced input shape and dtype. `build` compiles a lowered
program for its fixed shapes. See the [runnable example](jax.md#execute-a-scalar-program-with-jax).
Use `jit=False` to compose JAX transforms before staging. No user function
runs during lowering or compilation.

- Choose float32 (default) or float64. Convert rational literals through Python
  binary64 to the selected dtype and reject overflow and nonzero literals that
  become zero or subnormal.
- In checked mode, return `(valid, value)`; `ax.jit` kernels expose this as
  `kernel.checked`. The value is unusable where the flag is false.
  Check inputs and real instruction results for finite, normal-or-zero values.
  Reject failed `Require` conditions, zero divisors and arithmetic results
  flushed to zero when the operands rule out exact zero. Exact cancellation
  remains valid. Division substitutes a safe denominator on invalid lanes.
- The flag concerns represented values at instruction boundaries. It cannot
  recover precision lost during input conversion, inspect internal compiler
  operations or certify a transformed program's external guard. A caller
  using a rewrite under a premise must establish that premise separately.
  For `inv` and `solve` it checks only that the result is finite; a singular
  or ill-conditioned matrix can still produce finite, meaningless values.

Emit JAX operations from the numerical program and let JAX stage them. No
Jaxpr dependency enters the core. Keep three pieces of evidence distinct.

1. Lean checked an exact mathematical claim.
2. A separate argument relates represented inputs and computed outputs to that
   claim, with explicit rounding assumptions or an error bound.
3. A backend produced executable code and passed specified runtime tests.

The third item supplies no compiler correctness theorem. A verified backend
would need a preservation proof or validation of the emitted artifact against
a formal target model. Report missing links explicitly.

## Executable example

From a checkout with Lean dependencies prepared, run the
[example](../examples/trace_pilot.py).

```sh
JAX_PLATFORMS=cpu uv run --locked --extra jax python -m examples.trace_pilot
```

For each function above, compare both frontends against the expected domain
and exact samples. Lean checks the captured domain and value for all reals.
Run the compiled CPU kernel on two regular values, signed zeros, NaN and
infinity. These samples exercise the validity flag. They establish no general
float32 bound. The example uses the same lowering pass and backend as the library example.

## Weighted least squares

Run the [example](../examples/weighted_fit.py) with Lean prepared in the checkout.
Omit both `--extra jax` and `--jax` to run only the proofs and exact evaluation.

```sh
JAX_PLATFORMS=cpu uv run --locked --extra jax python -m examples.weighted_fit --jax
```

The example captures the existing Python implementation and its separate
positive-curvature guard, then binds the guard with `Require`. The vectors share
one length `n`. The exact interpreter
takes tuples of integers or fractions. The JAX backend takes a concrete
length via `lower(program, ScalarPolicy(), n=2)` and checks every input shape.
A dot product lowers to a pointwise product and a reduction. Numerical validity
covers the resulting sum and cannot inspect every internal reduction step.

For every natural length, let \(A=\sum_i w_i x_i^2\) and
\(B=\sum_i w_i x_i y_i\). The [independent Lean statement](../examples/WeightedFit.lean)
checks the domain is exactly \(A>0\). On that domain the captured result
\(r=B/A\) satisfies the normal equation \(\sum_i w_i x_i(y_i-rx_i)=0\)
and minimizes \(Q(t)=\sum_i w_i(y_i-tx_i)^2\) over all real \(t\).
The proof uses \(Q(t)-Q(r)=A(t-r)^2\). Individual weights can be negative.
Empty inputs have zero curvature and fail the guard.

The [separate perturbation theorem](../examples/FitError.lean) assumes that
the computed denominator \(a\), numerator \(b\) and final estimate \(z\)
satisfy

\[
 |a-A|\le e_a,\quad |b-B|\le e_b,\quad |z-b/a|\le e_d,\quad e_a<m\le A.
\]

Then \(a\ge m-e_a>0\) and

\[
 |z-r|\le e_d+\frac{e_b+|r|e_a}{m-e_a}.
\]

### From local rounding to an absolute error bound

The [analyzer](../src/axiom/tools/error_bounds.py) walks the actual numerical instructions
before execution. It keeps an exact rational center and an absolute error for
each scalar or vector component. Each literal retains both its source rational
and its converted value. Input values must already be represented at the chosen
precision. In particular, this analysis excludes errors in the input measurements.

The premise for a basic operation with exact result \(t\) on its **computed**
operands and rounded result \(v\) is \(|v-t|\le u|t|\). The example takes
\(u=2^{-24}\) for float32 and \(u=2^{-53}\) for float64. The
[Lean reduction proof](../src/axiom/proofs/Rounding.lean) allows any binary
addition tree using each term exactly once. Each triple product uses two
multiplications and traverses at most \(n-1\) additions. Thus for \(n\ge1\),

\[
 C=(1+u)^{n+1}-1,\quad
 e_a=C\sum_i |w_i x_i^2|,\qquad e_b=C\sum_i |w_i x_i y_i|.
\]

The absolute sums matter when terms cancel. The guard uses
\(w_i(x_i x_i)\) and the denominator uses \((w_i x_i)x_i\). Both have the
same bound, even when their computed values differ. The
[instruction translator](../examples/fit_execution.py) emits separate premises
for these reductions. For \(A>e_a\), the [combined theorem](../examples/RoundedFit.lean)
proves that both computations are positive and applies the perturbation theorem
with \(m=A\) and \(e_d=u(|B|+e_b)/(A-e_a)\).

The general theorem is conditional on that operation model. A backend using a
different evaluation scheme, overflow, underflow or a less accurate division
can violate it. The runtime validity flag cannot establish every local premise.
The theorem does not certify XLA, device instructions, or the Python translator.
The existing source-based vector theorem API still checks dependencies separately.

For the example, `verify_budget` asks Lean to check the particular rational
bound independently of the Python arithmetic. Its proof includes the general
theorem. Concrete replay is intended for small inputs. The general theorem
uses symbolic lengths and avoids enumerating samples.

## Where the tests are

- **Native scalar capture.** The [tracing tests](../tests/foundations/test_tracing.py)
  cover discarded division, duplicated operations, reuse of one intermediate,
  symbolic branches, cross-trace inputs and changing a captured constant.
  Lean checks both frontends against an independently written statement.
- **Checked transformations.** [Rewrite tests](../tests/foundations/test_rewrites.py)
  exercise cancellation, guard coverage and intermediate values.
  [Vector tests](../tests/foundations/test_vector_program.py) check dot product
  rewrites, pointwise equality, discarded operations and an independently
  stated sum of squares for all lengths.
  [Helper tests](../tests/foundations/test_helper_transfer.py) check repeated
  calls, discarded results and changes to a cached dependency.
- **JAX execution.** The [backend tests](../tests/foundations/test_jax_backend.py)
  cover eager and compiled execution, shape and dtype checks, underflow,
  overflow, JAX transformations and operation without the extra.
- **Weighted least squares.** The [fit tests](../tests/foundations/test_weighted_fit.py)
  cover the mathematical proofs, an altered numerator, a dropped guard, exact inputs,
  concrete JAX execution and invalid shapes.
- **Rounding analysis.** The [rounding tests](../tests/foundations/test_rounding.py)
  check cancellation, uncertain guards, stale instructions, a too-small error
  budget, both precisions and the measured error of the example.
