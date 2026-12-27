# Reason about linear operators and integers

Use this part of Axiom when a claim is about matrices as a whole, such as a filter,
a projection or a least-squares solution, for spaces of any dimension. It has
inverses and solves, which array programs do not have.

| Next | Page |
|---|---|
| Find a counterexample, or conditions under which a claim holds | [Search for properties](discovery.md) |
| Rewrite an expression with a proved equality | [Rewrites](rewrites.md) |
| Add lemmas for your field | [Packages](packages.md) |
| Use a theorem from mathlib or your own library | [Lean libraries](lean-libraries.md) |

## Capture a program

Use `ax.capture` to trace a pure Python function on symbolic integers or
finite-dimensional real operators. The function needs no reference
implementation or postcondition. Capturing and exporting Lean source work
without running Lean or importing JAX.

```python
import axiom as ax

X, Y = ax.Space("X"), ax.Space("Y")
H = ax.LinearOperator("H", X, Y)
G = ax.LinearOperator("G", Y, X)
x = ax.vector("x", X)

def roundtrip(H, G, x):
    return G @ (H @ x)

program = ax.capture(roundtrip, H, G, x)
print(program.expression)
print(program.to_lean())

identity = program.property(
    lambda H, G, x, result: ax.equal(result, x),
    requires=lambda H, G, x: ax.equal(G @ H, ax.identity(X)),
)
report = ax.verify(identity)
print(report.status, report.obligations[0].assumptions)
```

Here Lean proves a conditional theorem about arbitrary matrices between
symbolic spaces. The caller supplies the left-inverse law. Applying the
result to an external transform requires evidence for that law on the
intended domain and for the implementation's agreement with the model.

Each `program.property(ensures, requires=..., forall=...)` returns a
`Contract` with the captured inputs and result. The property receives the
original inputs, result, then optional universal variables. Query assumptions
extend `program.assumptions`. Other queries are unaffected. Use
`ax.verify(program, ensures=...)` for a single question. Exact and compiled
execution use the original program.

- `program.evaluate(bindings, dimensions)` checks the program's domain and
  returns the exact result. Bind by variable name using Python integers or
  SymPy rational matrices and supply sizes by space name.
- `program.to_lean()` emits a function and a separate `programDomain`
  predicate. Interpret the function on this domain since Lean's matrix
  inverse is total.
- `program.to_jax(dtype=...)` returns a JIT function for operator programs.
  Column vectors have shape `(n, 1)`. The caller must satisfy the domain.
  This operation performs no verification or runtime assumption checks.

The tracer executes Python once with symbolic inputs. Use straight-line
mathematical code. Captured programs can be called symbolically inside
another capture or property. Nested captured functions and `@ax.verified`
helpers contribute their domain conditions to `program.definedness`.
Capture inlines their computations and does not assume declared
postconditions. A top-level `@ax.verified` function retains its original
preconditions. For modular helper proofs use `ax.Session`. Source-backed
`@ax.implements` array programs still use their own capture path.

## Operator contracts

For a symbolically sized real vector, use `ax.vector("x", space)`. The result
is a linear expression with a fixed one-dimensional domain. For a quadratic
form, `ax.scalar(x.T @ W @ x)` extracts a real value for comparison.
`ax.positive_definite(W)` includes symmetry. `ax.injective(P)` requires full
column rank. A premise `ax.equal(P.T @ P, ax.identity(X))`, for orthonormal columns,
implies it. `ax.positive_semidefinite(H)` allows `x.T @ H @ x` to be zero. These
predicates support exact rational checks and Lean translation.

A scalar times an operator is `2 * A`, `Fraction(1, 10) * A` or `ax.scalar(c) * A`.
Floats are rejected, since `0.1` is not exactly one tenth. Compare a scalar with
another or with an exact number, as in `ax.scalar(x.T @ H @ x) >= 0`.

A precondition can use an inverse if an earlier one states `ax.invertible` or
`ax.positive_definite` of the same operator.

Use `ax.verify(fn, *inputs, forall=(competitor,))` with a decorated operator
contract or an explicit postcondition. The postcondition receives the inputs,
result and competitors in order. For a concrete check, build `ax.contract`
with explicit `requires` and `ensures`, then pass bindings for every variable
to its `check` method. The [mapmaker example](../examples/mapmaker.py) demonstrates
the universal proof.

For nested `@ax.verified` operator calls, Lean checks the helper declarations
and their applications in separate modules. Use `forall` only at the entry
point. A session reuses the abstract caller proof across implementation edits
that preserve the helper contract. Lean rechecks the changed implementation
and its application. Inspect `report.steps` for reuse and diagnostics.
Use `with ax.Session() as session:` or call `session.close()` to release
temporary compiled modules. Successful reports include standalone Lean source.
See the [incremental mapmaker](../examples/incremental_mapmaker.py).

You can also pass symbolic operators to `ax.verify(implementation, P, W)`
for a source-backed `@ax.implements` comparison. Use an unannotated reference
and source-backed named predicate functions. This path supports calls to
other specifications. Calls to decorated implementations inside an operator
source comparison are currently unsupported.

### What Axiom proves by itself

- **Equations.** Axiom expands products over sums and searches for a combination of
  the premises that gives the claim. The premises can be equations, symmetry and
  the defining equations of inverses.
- **Definite operators and inverses.** Sums, positive multiples, inverses and
  products `P.T @ M @ P` keep an operator definite or semidefinite, and a definite
  operator has an inverse.
- **Signs.** Quadratic forms of semidefinite operators are at least 0.
- **Comparisons.** `a <= b` holds if `b` is `a` plus something that is at least 0.
  Axiom looks for it among the parts of the claim and the assumptions.

```python
import axiom as ax

X, Y = ax.Space("X"), ax.Space("Y")
P = ax.LinearOperator("P", X, Y)
W = ax.LinearOperator("W", Y, Y)
K = ax.LinearOperator("K", X, X)
r = ax.vector("r", X)


def form(P, W, K, r):
    return ax.scalar(r.T @ ax.solve(P.T @ W @ P + K, r))


report = ax.verify(
    form,
    P,
    W,
    K,
    r,
    requires=lambda P, W, K, r: (
        ax.positive_semidefinite(W),
        ax.positive_definite(K),
    ),
    ensures=lambda P, W, K, r, result: result >= 0,
)
print(report.status)  # PROVED
```

The search is bounded, so a claim that follows can still be `UNKNOWN`. Then state
the missing fact as a lemma in [a package](packages.md).

### External operator contracts

Use `@ax.primitive` for a symbolic model of an external operation with a
law you are willing to assume. Call it from a nested `@ax.verified`
operator pipeline. The [transform example](../examples/transform_contracts.py)
models analysis `A` and synthesis `S` between a real coefficient space and
a pixel space. The contract describes a round trip on synthesized data.

```python
import axiom as ax
from examples.transform_contracts import A, S, B, c

@ax.primitive(ensures=lambda A, S, c, result: ax.equal(result, c))
def roundtrip(A, S, c):
    return A @ (S @ c)

@ax.verified(ensures=lambda A, S, B, c, result: ax.equal(result, B @ c))
def filtered(A, S, B, c):
    return roundtrip(A, S, B @ c)

@ax.verified(ensures=lambda A, S, B, c, result: ax.equal(result, S @ (B @ c)))
def pipeline(A, S, B, c):
    return S @ filtered(A, S, B, c)

report = ax.verify(pipeline, A, S, B, c)
assert report.status == "CONDITIONAL"
(law,) = report.external_laws
assert law.ensures == (ax.equal(A @ (S @ (B @ c)), B @ c),)
```

Lean checks the composition of the helper contracts. The linked theorem
takes the specialized equality `A @ (S @ (B @ c)) = B @ c` as a hypothesis.
No general inverse law on arbitrary pixel maps follows. Distinct calls
can require different hypotheses. Axiom merges identical laws from the
same named primitive. Each `ExternalLaw` records its `name`, `requires`
and `ensures` at the actual arguments. In the presence of `requires`,
the hypothesis is an implication. The caller must prove those preconditions
before using the result, even for calls whose return value is discarded.

Inspect `report.steps` and `report.dependencies`. The primitive step is
`ASSUMED`. Successfully linked helpers depending on it and their callers are
`CONDITIONAL`, including on a session cache hit. An unresolved caller proof
returns `UNKNOWN`. The standalone Lean source includes the law parameters.

The primitive body and its predicates must be total symbolic expressions.
Keep primitives as leaves without nested decorated calls or partial solves.
Verify the caller with `ax.verify` or `Session.verify`. Ordinary
`ax.capture` inlines the model, retains its domain obligations and makes no
use of its assumed postconditions.

An application to an actual transform library needs separate evidence for
the sampling, quadrature, band limit and numerical accuracy of that
implementation. Axiom does not establish the consistency of user-supplied
laws. A contradictory hypothesis can make the theorem vacuous.

## Inspect contract goals

```python
import axiom as ax

i = ax.Int("i")
report = ax.verify(lambda i: i, i, requires=lambda i: i >= 1,
                   ensures=lambda i, r: (r >= 0, ax.equal(r, i + 1)))
for goal in report.unsolved:
    print(goal.kind, goal.expression, goal.assumptions)
```

Direct predicate contracts, theorem checks, operator contracts with no helper
calls and plan proofs report definedness and postcondition goals. When Lean
returns `UNKNOWN` for a conjunction, Axiom checks each goal separately under
the same assumptions. With [rewrite rules](rewrites.md), `goal.applicable_theorems(rules)`
names the ones that match. Check the overall `report.status` for proof success.

Array reports distinguish `definedness`, helper `precondition`, `equivalence`
and `postcondition` goals. Their expressions and assumptions use generated
Lean names. For equivalence, `goal.terms` retains the two typed return graphs
and `goal.facts` contains the typed guard. Rule suggestions search both graphs
under those facts. An unproved helper gives the parent a `dependency` goal.
Inspect `report.steps` for the helper's own obligations. Unsupported programs
and linked operator proofs can still return empty obligation lists.

## Certify that a matrix is injective

For one exact matrix, `certify_injectivity` finds a left inverse, or a vector the
matrix maps to zero. `check_certificate` checks it without the search. This needs
neither Lean nor NumPy.

```python
import axiom as ax
import sympy as sp

A = sp.Matrix([[1, 0], [0, 1], [1, 1]])
certificate = ax.certify_injectivity(A)
assert certificate["kind"] == "left_inverse"
assert ax.check_certificate(A, certificate)
```
