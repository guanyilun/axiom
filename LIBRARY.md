# Axiom for Python

Axiom checks mathematical Python programs against separately written specifications.
It supports exact rational certificates, numerical comparisons and formal checks
with Lean. Python 3.11 or later is required.

For a project pilot, start with the [field guide](docs/index.md) or the
[agent runbook](docs/agent-guide.md).

## Install from a checkout

From the repository root, choose one command in your target environment.

```sh
python -m pip install .                # Core with SymPy
python -m pip install '.[numerics]'    # Core with SymPy and NumPy
python -m pip install '.[jax]'         # Optional JAX execution and audits
```

For use in another project with uv, run `uv add /path/to/axiom` there.
The distribution is named `axiom-prototype` and the import is `axiom`.
The examples live in the source checkout. Run `python -m examples.NAME`
from its root with the installed environment active. Nothing is downloaded by Axiom at import time.

## Try the core

```python
import axiom as ax
import sympy as sp

A = sp.Matrix([[1, 0], [0, 1], [1, 1]])
certificate = ax.certify_injectivity(A)
assert certificate["kind"] == "left_inverse"
assert ax.check_certificate(A, certificate)
```

## Compare an implementation with its specification

Save this example as a Python file so Axiom can inspect the source.

```python
import axiom as ax

@ax.spec
def objective(x: ax.Real):
    return (x - 1)**2

@ax.implements(objective)
def expanded(x):
    return x*x - 2*x + 1

print(ax.check_numerics(expanded, 1.5).status)  # PASSED, requires NumPy
print(ax.verify(expanded).status)               # PROVED, requires Lean
```

The formal check covers every real input under the specified assumptions.
The numerical check compares one concrete execution with an exact rational
evaluation of the reference. A mathematical proof gives no floating-point
error guarantee. The source translator and Python dependency tracking are trusted.

## Inspect and export verification evidence

Continue the example above to inspect the check and save its Lean source.

```python
report = ax.verify(expanded)
record = ax.evidence(report)
print(record["status"], record["scope"], record["assumptions"])
manifest = ax.write_evidence(report, "evidence")
print(manifest)
```

`ax.evidence` returns a JSON-compatible dictionary. It reads the report
without running Lean or the implementation again. `ax.write_evidence` writes
a versioned JSON manifest and one file for each distinct Lean source. It
rejects conflicting contents at an existing filename.

| Field | Interpretation |
|---|---|
| `scope` | The claim being checked. Rewrite preservation can retain a partial domain. Program correctness requires definedness under the guard. |
| `assumptions` | Generated mathematical premises. An empty list means no explicit premises. A null value means the report lacks a structured list. |
| `composition` | `lean` means Lean checked the composition. `separate` means Python tracks the dependencies. `unproved` marks an unsuccessful composition attempt. |
| `axioms` | Lean axioms for the checked theorem. For a refutation this is the witness theorem. |
| `context_sha256` | Fingerprint of the project path, pins and configured search environment at check time. Changes to installed files in place may escape this fingerprint. |
| `checked_source_sha256` | Digest of the Lean unit actually submitted. Imports from the helper cache can make this differ from the standalone replay digest. |
| `trusted`, `unchecked` | Components the claim relies on and runtime behavior outside its scope. |

For replay, use the trusted Lake project matching the original check.
Resolve each `replay.file` relative to the JSON manifest, verify its SHA-256
digest, then run `lake env lean` from the project with that file's path.
The recorded command uses the basename. Check the final theorem name and
its printed axioms. For separate proofs, replay the child steps as well.
An `UNKNOWN` report can include a failed proof attempt. An unsupported
claim may have no replay source.

For an `Audit`, inspect `formal` and `last_case` independently. The manifest
includes the number of cases attempted and the last case examined, including
its inputs and tolerances. A failure stops the audit. Rational values are
strings to preserve exactness. A passing sample gives no universal error
bound. Review numerical inputs and diagnostic paths before sharing exports.

## Check a captured program against a source reference

Use `axiom.frontends.tracing.capture` with a sequence of typed variables to
build an `axiom.program.Program` for scientific verification. The separate
`ax.capture(fn, *inputs)` API builds an `ax.Program` for symbolic execution,
rewrites and `ax.jit`.

This experimental API takes two real scalar or vector programs sharing the same ordered input
variables. The optional guard is a total predicate program. Save this example in
a Python file so the reference reader can inspect its source.

```python
import axiom as ax
from axiom.core import REAL, Var
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture

def reference(x):
    return x / x

inputs = (Var("x", REAL),)
spec = from_source(reference, inputs)
implementation = capture(lambda x: 1, inputs)
positive = capture(lambda x: x > 0, inputs)

session = ax.Session()
report = session.verify(implementation, against=spec, requires=positive)
assert report.status == "PROVED"
assert ax.verify(spec, against=spec).status == "UNKNOWN"
```

The same keywords work with `ax.verify`. In `report.source`, the theorem
`programCorrect` requires both programs to be defined and equal everywhere
the guard holds. Comparing the reference with itself without the guard
still fails at zero. A rewrite alone may preserve an existing partial domain.

Capture executes trusted code once. This claim concerns the resulting frozen
program under exact real semantics. It does not assert that every Python
execution produces this trace or that a floating-point kernel is exact.

### Verify a sum of squares for any vector length

Both frontends support real vectors of one shared length. Lean quantifies over
every natural number `n`, including zero. Here the reference sums squared
residuals and the implementation reuses one residual vector in a dot product.

```python
import axiom as ax
from axiom.core import REAL, Var, Vector
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture

def squared_error(a, x, y):
    return ax.sum((a * x - y) ** 2)

def implementation(a, x, y):
    r = a * x - y
    return r @ r

inputs = (Var("a", REAL), Var("x", Vector("n")), Var("y", Vector("n")))
reference = from_source(squared_error, inputs)
report = ax.verify(capture(implementation, inputs), against=reference)
assert report.status == "PROVED", report.diagnostics
```

A vector result means equality at every index. Supported operations include
pointwise addition, subtraction and multiplication, scalar broadcasting,
negation, squaring, dot products and `ax.sum`. Division takes two scalars.
The source reader recognizes Axiom's sum by function identity. Arbitrary Python
helpers can run during tracing but have no separate proof in this example.
Fixed shapes and matrices still use the decorated function API.

### Compose captured programs

Use `ax.helper` to keep a call explicit during capture. This example gives the
residual its own specification and uses it to prove a sum of squares.

```python
import axiom as ax
from axiom.core import REAL, Var, Vector
from axiom.frontends.tracing import capture

inputs = (Var("a", REAL), Var("x", Vector("n")), Var("y", Vector("n")))
residual = ax.helper(
    capture(lambda a, x, y: -(y - x * a), inputs),
    against=capture(lambda a, x, y: a * x - y, inputs),
)

def loss(a, x, y):
    r = residual(a, x, y)
    return r @ r

reference = capture(lambda a, x, y: ax.sum((a * x - y) ** 2), inputs)
report = ax.verify(capture(loss, inputs), against=reference)
assert report.status == "PROVED" and report.composition_checked
assert report.dependencies == (("Helper0", "PROVED"),)
```

Declaring a helper makes a claim. Lean checks the claim once in the generated
file and applies its theorem at each call. An optional `requires=` predicate
on the helper must hold at every call, even when its result is discarded.
Helpers can call other helpers. Keep references and guards free of explicit
helper calls. By default a new caller replays the dependencies in its own Lean file.
A session can reuse a successful proof of the same complete file.

On failure, Axiom checks dependencies separately. A `PROVED` helper alongside
an `UNKNOWN` caller means the helper's claim holds under its own assumptions.
Check whether the caller establishes those assumptions and its own result.

### Reuse helper proofs across sessions

Continue the residual example above. Choose a private directory that only
trusted processes can write. Lean imports compiled code from this cache.

```python
from pathlib import Path

cache = Path.home() / ".cache" / "axiom" / "helpers"
program = capture(loss, inputs)
for _ in range(2):
    session = ax.Session(artifact_dir=cache)
    report = session.verify(program, against=reference)
    assert report.status == "PROVED", report.diagnostics
    print([(a.helper, a.reused) for a in report.artifacts])
```

With an empty cache, the first session compiles the residual theorem and the
second imports it. Each session checks the caller. `report.artifacts` describes
the helper modules used for that check. `report.reused` indicates that the
complete result came from the session's in-memory cache. `report.source` remains
standalone Lean source for replay without the cache.

Changing a helper, its specification, its guard or a dependency changes the
module key. Axiom also tracks the Lean version, project location, pins and
search path. Checksums detect damaged files. Anyone who can replace both a
module and its checksum can supply arbitrary compiled code. Do not use a
downloaded or shared untrusted cache. After editing installed Lean dependencies
in place without changing their pins, use a fresh cache and session.
Deleting the cache between runs only costs recompilation.

## Prove a property before choosing an implementation

Using the functions above, state a claim about the reference alone.

```python
def nonnegative(x, result):
    return 0 <= result

bound = ax.Theorem(spec=objective, ensures=nonnegative)
session = ax.Session()
print(session.verify(bound).status)               # PROVED
print(session.verify(bound.on(expanded)).status)  # PROVED
```

A `Theorem` is an immutable claim. Construction performs no proof.
The optional `requires` predicate takes a prefix of the inputs. The
`ensures` predicate takes all inputs, the specification result and any extra
universally quantified real scalars. Both predicates return comparisons,
possibly chained (`0 < x < 1`) or joined by `and`.

`bound.on(expanded)` creates a new claim for an implementation of the same
specification. Axiom checks the implementation separately and checks that
the theorem's domain satisfies its precondition. Inspect `report.source`
for the mathematical claim and `report.steps` for the implementation proof.
For this vector example, Python tracks dependencies and substitutes the reference result.
A session rebuilds the obligations before reuse and clears cached checks
when the Lake project, toolchain pin, Lake configuration or manifest changes.
Start a fresh session after changing installed dependencies or toolchain
binaries in place.
A failed implementation proof leaves the dependent claim `UNKNOWN`.

## Replay a scalar proof

For every positive real `x`, the reference `x / x` is defined and equals one.
The implementation returns a constant. Lean checks that the precondition covers
the implementation guard and that the property holds for the implementation.

```python
from pathlib import Path
import axiom as ax

@ax.spec
def normalize(x: ax.Real):
    return x / x

def positive(x):
    return x > 0

@ax.implements(normalize, requires=positive)
def unit(x):
    return 1

def equals_one(x, result):
    return result == 1

claim = ax.Theorem(spec=normalize, requires=positive, ensures=equals_one)
report = ax.verify(claim.on(unit))
assert report.status == "PROVED" and report.composition_checked
Path("Certified.lean").write_text(report.source)
```

Run `lake env lean Certified.lean` in the configured Lean project. The final
theorem `certified` states that the implementation is defined and satisfies the
postcondition, including its domain conditions. Removing the positive input
restriction would leave a division by zero in the reference at zero.

This check currently covers direct scalar arithmetic with one real input,
one real result, total guards and a comparison on the input and result.
Direct calls to single-input scalar implementation helpers are supported
one level deep. Arrays, deeper calls and additional quantified arguments
still use the existing dependency checks. A false `composition_checked` means the report
does not establish a composed Lean theorem. Translation from Python remains
trusted, and the theorem concerns exact reals, independent of runtime rounding.

## Execute a scalar program with JAX

Install the `jax` extra, or run this example with `uv run --extra jax`.
The following interfaces are experimental. Capture executes trusted Python
once. Both execution modes consume the resulting mathematical program.

```python
import jax
import jax.numpy as jnp
from axiom.backends.jax_program import build
from axiom.core import REAL, Var
from axiom.frontends.tracing import capture
from axiom.numerical import ScalarPolicy, lower

x = Var("x", REAL)
program = capture(lambda x: 1 / x, (x,))
plan = lower(program, ScalarPolicy("float32"))
compiled = build(plan)
valid, value = compiled(jnp.float32(2))
assert bool(valid) and float(value) == 0.5
assert not bool(compiled(jnp.float32(0))[0])

# Apply JAX transformations before compilation.
kernel = build(plan, jit=False)
batch = jax.jit(jax.vmap(kernel))
mask, values = batch(jnp.array([2, 0, -4], dtype=jnp.float32))
assert mask.tolist() == [True, False, True]
```

Only consume values where the flag is true. A false flag invalidates the
corresponding value, including any derivative computed there. Supply scalar
arrays of the selected dtype. For `float64`, enable `JAX_ENABLE_X64=1` before
running. The backend rejects an unavailable precision instead of changing it.

The flag checks the represented inputs, numerical operations and explicit
conditions in this program. It cannot enforce a separate theorem's premises
or detect rounding that occurred before the call. It gives no accuracy guarantee
or proof about the compiled executable.

The [weighted least-squares example](docs/architecture.md#weighted-least-squares)
uses the same interfaces for vectors with shared symbolic length. Supply
`n` to `lower` to specialize the program for JAX.

## Use elementwise functions

`axiom.numpy` provides real functions that work in every layer: specifications,
captured programs, Lean proofs, exact evaluation, JAX kernels and numerical
audits. A partial function adds its definedness condition as a goal, as
division adds a nonzero denominator.

```python
import axiom as ax
import axiom.numpy as anp


@ax.spec
def shifted(x: ax.Real, y: ax.Real):
    return x + y * y


def nonnegative(x, y):
    return x >= 0


@ax.implements(shifted, requires=nonnegative)
def via_sqrt(x, y):
    return anp.sqrt(x) * anp.sqrt(x) + y * y
```

`ax.verify(via_sqrt)` proves `0 ≤ x` from the precondition and then the
identity. Without `requires`, the definedness goal fails. Under `ax.jit`,
`kernel.checked(...)` reports a false flag for arguments outside the domain.

Available now: `abs`, `exp`, `sin`, `cos`, `maximum`, `minimum` (total),
`sqrt` (domain `x ≥ 0`), `log` (domain `x > 0`) and `where(c, a, b)`. As in
NumPy, `where` evaluates both branches, so both must be defined: a guard on
`c` does not excuse `sqrt(x)` in the branch it does not select. Its condition
is one scalar comparison, or for vectors of length `n` a
[comparison per entry](#put-conditions-on-every-entry). Real arguments may be fixed-size arrays of one
shape, mixed with scalars, and apply entrywise. Each function is one module in
`src/axiom/ops/` that gives its Lean name, imports, domain, exact value, NumPy
and JAX names and runtime check; `tests/test_ops.py` holds its reference points
and Lean claims and runs the same checks for every registered function.

A function Mathlib does not define, such as the real cube root `anp.cbrt`, comes
with Axiom's own Lean definition and the facts its proofs use, in
`src/axiom/ops/lean/` under the `AxiomFn` namespace. Every fact there is proved
from Lean's standard axioms, and generated proofs include the definitions of the
functions they mention.

A function's proof facts come in two kinds: identities (`lemmas`, such as
`sinh (-x) = -sinh x`) and unfoldings of its definition (`expansions`, such as
`sinh x = (exp x - exp (-x)) / 2`). Proofs try the identities alone first and
unfold only if that fails, so one function's definition does not rewrite
another's goal out of the form its identities need.

Functions of `jax.nn`, `scipy.special` and `scipy.stats` live in `axiom.nn`,
`axiom.scipy.special` and `axiom.scipy.stats`, for example
`axiom.scipy.stats.norm.logpdf(x, loc, scale)`, with the same checks.
`axiom.lax` has the `jax.lax` names: most are the `axiom.numpy` function
itself (`lax.max` is `maximum`, `lax.logistic` is `sigmoid`), exported again
with its facts and proofs, and the rest are defined there.

## Use reductions

`anp.mean`, `anp.var`, `anp.std` and `anp.dot` are defined from Axiom's
primitives: `mean(x)` is `sum(x) / size(x)`, `var(x)` is the mean squared
deviation (NumPy's default, dividing by the length), `std(x)` is
`sqrt(var(x))` and `dot(x, y)` is `sum(x * y)`. Every layer sees those
primitives, so a reduction needs no proof support of its own. `anp.size(x)`
and, in source, `len(x)` give a vector's length as a real. On ordinary
arrays these functions run NumPy's functions of the same name.

Dividing by the length adds the goal `len(x) ≠ 0`, so claims about a mean
need a nonempty vector:

```python
import axiom as ax
import axiom.numpy as anp
from axiom.core import REAL, Var, Vector
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture

inputs = (Var("x", Vector("n")), Var("c", REAL))


def reference(x, c):
    return anp.var(x)


def shifted(x, c):
    return anp.var(x + c)


nonempty = capture(lambda x, c: anp.size(x) > 0, inputs)
report = ax.verify(
    capture(shifted, inputs), against=from_source(reference, inputs), requires=nonempty
)
assert report.status == "PROVED", report.diagnostics
```

Without `requires`, the same claim is not proved: for the empty vector both
sides are undefined. Proof search expands the summands, splits the sums and
clears the length from denominators. It also proves the definedness of `std`
(`0 ≤ var(x)`), since a sum of squares is nonnegative.
`tests/test_reductions.py` holds each reduction's reference values and Lean
claims.

`anp.prod`, `anp.max`, `anp.min` (also `amax` and `amin`), `anp.cumsum` and
`anp.cumprod` combine entries in the same way. These, `sum`, `size`, `mean`,
`ptp`, `count_nonzero` and `special.logsumexp` take a literal `axis`:

```python
import axiom as ax
import axiom.numpy as anp


def some_columns(A, c):
    return anp.size(A, axis=1) > 0


@ax.spec
def row_peaks(A: ax.Matrix["m", "n"], c: ax.Real):
    return anp.max(A, axis=1) + c


@ax.implements(row_peaks, requires=some_columns)
def shifted_peaks(A, c):
    return anp.max(A + c, axis=1)


print(ax.verify(shifted_peaks).status)  # PROVED
```

The largest or smallest of no entries is undefined, so `max`, `min` and `ptp`
need a guard such as the one above. A product or running sum of no entries is
defined. On a matrix, `cumsum` and `cumprod` need an `axis`, unless its sizes are
fixed. `nn.softmax`, `nn.log_softmax` and `nn.standardize` take one vector.
`anp.isclose` and `anp.allclose` are conditions, for `anp.where` or a guard, with
NumPy's tolerances.

## Put conditions on every entry

On vectors of length `n`, comparisons give one truth value per entry. Combine
them with `&`, `|`, `~` or `anp.logical_and`, `logical_or`, `logical_not` and
`logical_xor`, select with `anp.where`, and reduce them with `anp.all` and
`anp.any`. A guard is one truth value, so it uses `all` or `any`:

```python
import axiom as ax
import axiom.numpy as anp


def positive(x, y):
    return anp.all(x > 0) & anp.all(y > 0)


@ax.spec
def log_likelihood(x: ax.Vector["n"], y: ax.Vector["n"]):
    return anp.sum(anp.log(x)) + anp.sum(anp.log(y))


@ax.implements(log_likelihood, requires=positive)
def of_products(x, y):
    return anp.sum(anp.log(x * y))
```

`ax.verify(of_products)` proves this for every `n`. A function with a domain,
such as `log`, `sqrt` or division by a vector, needs its condition at every
entry, so without the guard the result is `UNKNOWN`. `where` still evaluates
both branches: `anp.where(x > 0, anp.log(x), 0)` needs every entry of `x` to be
positive.

Programs with conditions per entry or branches may use inputs of sort `Real` and arrays with named sizes, such as `Vector["n"]`. They cannot yet
call other `@ax.spec` or `@ax.implements` functions, take `ensures=` or be used
in an `ax.Theorem`, and arrays of fixed size have no conditions per entry.

## Use matrices and several sizes

A name stands for a size that can be any natural number, including 0. Equal
names mean equal sizes, so products and sums check their shapes:

```python
import axiom as ax
import axiom.numpy as anp


@ax.spec
def misfit(A: ax.Matrix["m", "n"], x: ax.Vector["n"], y: ax.Vector["m"]):
    return anp.sum((A @ x - y) ** 2)


@ax.implements(misfit)
def expanded(A, x, y):
    return x @ (A.T @ (A @ x)) - 2 * (y @ (A @ x)) + y @ y


print(ax.verify(expanded).status)  # PROVED
```

Matrices have `@`, `.T`, `.shape`, arithmetic and functions per entry, and
conditions such as `anp.all(A > 0)`. A loop over `A.shape[0]` reads the row `A[i]`
or, with a second loop, the entry `A[i, j]`; `lax.scan` over a matrix passes one
row per step. An index of one size cannot read an axis of another, which would be
out of range.

- A matrix has two named sizes or two fixed ones, not one of each.
- A slice such as `x[1:]` is not available, because its size has no name.
- Shapes do not broadcast, except scalars.
- Symmetric matrices and the linear algebra of operators, such as inverses, do not
  mix with named sizes. Use operator contracts for those.

## Read and replace entries

Arrays take literal indices, and `x.at[index]` returns an updated copy as in
JAX. The methods are `set`, `add`, `subtract`, `multiply` (or `mul`), `divide`,
`min` and `max`:

```python
import axiom as ax
import axiom.numpy as anp


def some(x, c):
    return anp.size(x) > 0


@ax.spec
def shifted_total(x: ax.Vector["n"], c: ax.Real):
    return anp.sum(x) + c


@ax.implements(shifted_total, requires=some)
def shift_first(x, c):
    return anp.sum(x.at[0].add(c))


print(ax.verify(shift_first).status)  # PROVED
```

An index must be in range, so with named sizes it needs a guard such as the one
above: `x[2]` needs more than two entries and `x[-1]` at least one. Without the
guard the claim is `UNKNOWN`, because JAX reads the nearest entry instead or
leaves out the update.

- With named sizes an index is an integer or `:` for each axis, as in `A[0]`,
  `A[:, -1]` and `A.at[0, 1].set(c)`. Inside a loop, reading also takes the loop's
  index: `A[i, 0]`.
- With fixed sizes an index is an integer, a slice or, on one axis, a list of
  integers. An update takes each index once.
- The new value is a real or has exactly the shape it replaces.
- `anp.zeros_like(x)`, `anp.ones_like(x)` and `anp.full_like(x, c)` give an array
  of the shape of `x` to start from.
- Loops update an array at their own index. See
  [Fill an array in a loop](#fill-an-array-in-a-loop).

## Prove a loop

`lax.fori_loop` and `lax.scan` follow JAX. This loop updates a mean one entry at
a time, for vectors of every length:

```python
import axiom as ax
import axiom.numpy as anp
from axiom import lax


def nonempty(x):
    return anp.size(x) > 0


@ax.spec
def mean(x: ax.Vector["n"]):
    return anp.mean(x)


@ax.implements(mean, requires=nonempty)
def running_mean(x):
    def body(i, m):
        return m + (x[i] - m) / (i + 1)

    return lax.fori_loop(0, x.shape[0], body, 0.0)


report = ax.verify(running_mean)
print(report.status)  # PROVED
```

The proof is by induction. A loop that adds a term or multiplies by a factor per
step becomes a sum or a product. For other loops Axiom tries the reference on the
entries read so far, here the mean of the first `i` entries. When that fails,
state what holds before step `i` yourself. `x[:i]` is the first `i` entries:

```python
report = ax.verify(running_mean, invariant=lambda i, m, x: m * i == anp.sum(x[:i]))
```

The function takes the index, the state (a tuple if the loop carries several
values) and the program's inputs. It can return several conditions as a tuple.
With several loops, pass a tuple with one function or `None` per loop, in order.
Lean proves the invariant as well, so a wrong one makes the result `UNKNOWN` and
never adds an assumption. `ax.jit(..., verify=True)` takes the same option.

- A loop runs from 0 to a vector's length, or to the index of the loop around it.
  Reading `x[i]` is then always in range. Computed subscripts such as `x[i + 1]` are
  rejected, because JAX replaces an index out of range by the nearest valid one.
- A loop carries real scalars, arrays with named sizes or a tuple of them. Each
  step must be defined, so `1 / x[i]` needs a guard such as `anp.all(x != 0)`.
- `scan` runs over an array with named sizes or a tuple of them. Each output per
  step is a vector.
- A loop with literal bounds, such as `lax.fori_loop(0, 3, body, x)`, is written out.
  This works for arrays of fixed size too, where `a[i + 1]` is allowed, up to 1000
  steps.
- In source programs a body is a lambda or a function defined inside the program.
- A program that uses several of a loop's states or outputs runs the loop once for
  the states and once for each output under `ax.jit`.

## Fill an array in a loop

A loop can carry an array and update it at its own index with `s.at[i]`. That index
is always in range, so no guard is needed:

```python
import axiom as ax
import axiom.numpy as anp
from axiom import lax


@ax.spec
def scaled(x: ax.Vector["n"], c: ax.Real):
    return c * x


@ax.implements(scaled)
def fill(x, c):
    def body(i, s):
        return s.at[i].set(c * x[i])

    return lax.fori_loop(0, x.shape[0], body, anp.zeros_like(x))


print(ax.verify(fill).status)  # PROVED
```

Axiom proves two kinds of loops by itself:

- Each step replaces one entry `s.at[i]`, row `A.at[i]` or column `A.at[:, i]`. The new
  value can use what was there before, as in `s.at[i].multiply(c)`, but no other
  entry of the state.
- Each step adds an array to the whole state, as in `s + w[j] * A[:, j]`.

A loop that carries a running value beside the array needs an invariant. Compare
the entries filled so far as `out[:i]`:

```python
@ax.spec
def totals(x: ax.Vector["n"]):
    return anp.cumsum(x)


@ax.implements(totals)
def running(x):
    def body(i, state):
        total, out = state
        total = total + x[i]
        return total, out.at[i].set(total)

    total, out = lax.fori_loop(0, x.shape[0], body, (0, anp.zeros_like(x)))
    return out


def filled(i, state, x):
    total, out = state
    return total == anp.sum(x[:i]), out[:i] == anp.cumsum(x)[:i]


print(ax.verify(running, invariant=filled).status)  # PROVED
```

A comparison of arrays in an invariant holds if it holds for every entry. When each
step only replaces entry `i`, Axiom adds that the entries from `i` on are still those
at the start.

- Computed indices such as `s[i - 1]` are rejected. Carry the previous value as a
  scalar, as `total` above.
- Updates at two loop indices, `A.at[i, j]`, run but have no proof yet. Fill whole rows
  instead.
- A `while_loop` cannot carry an array.

## Prove a loop that stops on a condition

`lax.while_loop` follows JAX. Its result exists only if the loop stops, so Axiom
proves that too:

```python
import axiom as ax
from axiom import lax


@ax.spec
def interest(base: ax.Real, rate: ax.Real):
    return base + 10 * rate


@ax.implements(interest)
def accrue(base, rate):
    def running(s):
        return s[0] < 10

    def step(s):
        return s[0] + 1, s[1] + rate

    year, total = lax.while_loop(running, step, (0, base))
    return total


report = ax.verify(accrue, invariant=lambda s, base, rate: s[1] == base + s[0] * rate)
print(report.status)  # PROVED
```

The invariant takes the state and the inputs. There is no index. At the end Axiom
knows that the invariant holds and the condition does not. It also knows that a
state such as `s[0]`, which starts at a whole number and moves by whole numbers,
stays whole, so here it ends at exactly 10.

A loop stops if some quantity is positive while the loop runs and drops by 1 or
more in every step. For a condition `a < b` Axiom tries `b - a` itself. For other
loops state one with `decreases=`, a function of the state and the inputs. This
loop halves its state, so `s` drops by more than 1/2 and `2 * s` by more than 1:

```python
@ax.spec
def one(c: ax.Real):
    return 1


@ax.implements(one)
def halve(c):
    last = lax.while_loop(lambda s: s > 1, lambda s: s / 2, c)
    return anp.where(last <= 1, 1, 0)


ax.verify(halve, decreases=lambda s, c: 2 * s)  # PROVED
```

Returning 1 where a condition holds, as here, proves a property of the result
instead of its value. Newton's method for a square root can be proved to end
within a tolerance this way.

- With several loops, `invariant=` takes a tuple with one entry per loop of either
  kind and `decreases=` one entry per `while_loop`, in order.
- Lean proves both hints. A wrong one makes the result `UNKNOWN`. If the condition
  suggests no quantity and you state none, verification asks for `decreases=`.
- The state is a real scalar or a tuple of them, and entries such as `x[s]` cannot
  be read, since a state is not an index known to be in range.
- A `while_loop` inside another loop is read and run, but Axiom has no way yet to
  prove that it stops.
- The proof is about real numbers. In floating point a loop can take more steps,
  or never stop, for example when `s + d` rounds back to `s`.

## Rearrange fixed-size arrays

`anp.reshape`, `ravel`, `concatenate`, `stack`, `hstack`, `vstack`, `flip`,
`roll`, `diff`, `outer` and slices such as `M[:, 1:]` work on arrays of fixed
size in `@ax.spec` and `@ax.implements` programs, with NumPy's meaning:

```python
import axiom as ax
import axiom.numpy as anp


@ax.spec
def total(a: ax.Vector[2], M: ax.Matrix[2, 2]):
    return a[0] + a[1] + anp.sum(M)


@ax.implements(total)
def joined(a, M):
    return anp.sum(anp.concatenate((a, anp.ravel(M))))
```

These functions work the same way:

- Repeat or fill in: `repeat`, `tile`, `pad` (zeros), `diag`, `tril`, `triu`.
- Move or select: `diagonal`, `fliplr`, `flipud`, `rot90`, `swapaxes`,
  `moveaxis`, `expand_dims`, `squeeze`.
- Move, then combine: `ediff1d`, `trapezoid` (unit spacing), `trace`, `kron`,
  `convolve` (mode `full`), `correlate` (mode `valid`).

Sizes, axes, shifts and slice bounds are literals, and results have one or two
dimensions. `diff` takes first differences along the last axis. Captured
programs and arrays with named sizes do not have these functions.

## Evaluate one branch

`lax.cond(p, f, g, *operands)` runs only the function its condition selects, as
in JAX. Each branch needs to be defined only where it is selected, so this
program needs no guard:

```python
import axiom as ax
import axiom.numpy as anp
from axiom import lax


@ax.spec
def log_or_zero(x: ax.Real):
    return lax.cond(x > 0, lambda t: anp.log(t), lambda t: 0, x)


@ax.implements(log_or_zero)
def halved(x):
    return lax.cond(x > 0, lambda t: anp.log(t * t) / 2, lambda t: 0, x)
```

The operands and the condition are always evaluated: passing `1 / x` as an
operand requires `x ≠ 0` whichever branch runs. In source programs a branch is
a lambda, a function defined inside the program or a function of Axiom such as
`anp.log`; captured programs accept any
Python function. Program helpers cannot be called inside a branch. Under
`ax.jit` this is `jax.lax.cond`, so the validity flag and the gradient come
from the selected branch alone.

## Derive a conditional rounding bound

Run this example from a checkout. It requires Lean for the replay and works
without JAX. The analysis runs before any numerical execution.

```python
from axiom.numerical import ScalarPolicy, lower
from axiom.tools.error_bounds import analyze
from examples.weighted_fit import weighted_fit, verify_budget

data = ((1, 2), (3, 5), (1, 1))
plan = lower(weighted_fit(), ScalarPolicy("float32"), n=2)
analysis = analyze(plan, *data)
print(analysis.result.exact)         # 13/5
print(float(analysis.result.error))  # about 1.085e-6
print(verify_budget(plan, data).status)  # PROVED
```

`analyze` accepts already represented inputs. It propagates errors through
addition, subtraction, multiplication, binary reductions and scalar division.
It accounts for literal conversion and checks scalar guards. An unsupported
operation, ambiguous comparison or possible zero denominator raises
`Inconclusive`. The numerical result remains conditional on the
[local rounding assumptions](docs/architecture.md#from-local-rounding-to-an-absolute-error-bound).
The Lean replay currently specializes to the weighted fit. A Python analysis
alone does not produce a proof.

## Lean setup

Formal verification uses a trusted Lake project with mathlib. To use the pinned
project shipped in the source repository, install elan, then run these commands
in the repository root, in an environment where `axiom` is installed (the last
line asks it which modules its `axiom.numpy` functions import). The wheel includes the Lean matrix lemmas. The Lean toolchain and mathlib are installed separately.

```sh
export PATH="$HOME/.elan/bin:$PATH"
MATHLIB_NO_CACHE_ON_UPDATE=1 lake update
lake exe cache get Mathlib.LinearAlgebra.Matrix.PosDef Mathlib.Data.Matrix.ColumnRowPartitioned \
  Mathlib.Tactic.FinCases Mathlib.Tactic.NormNum Mathlib.Tactic.Ring \
  Mathlib.Tactic.FieldSimp Mathlib.Tactic.Linarith \
  Mathlib.Data.Fintype.Basic Mathlib.Data.Fintype.Card \
  Mathlib.Algebra.BigOperators.Group.Finset.Basic Mathlib.Algebra.BigOperators.Ring.Finset \
  Mathlib.Algebra.BigOperators.Fin Mathlib.Algebra.BigOperators.Field \
  Mathlib.Algebra.Order.Archimedean.Real.Basic Mathlib.Tactic.CasesM \
  Mathlib.Tactic.Positivity.Finset Mathlib.Algebra.Order.BigOperators.Group.Finset \
  Mathlib.Order.ConditionallyCompleteLattice.Finset Mathlib.Order.Interval.Finset.Fin \
  $(python -c 'from axiom import ops; print(*ops.all_imports())')
export AXIOM_LEAN_PROJECT="$PWD"
```

Keep `AXIOM_LEAN_PROJECT` set to that absolute directory in the process running
the installed library. Editable installations default to their own checkout.
Only select a trusted project, since Lake can execute its configuration.
The repository pins Lean and mathlib to v4.34.0. With the Python package
installed, run `python -m examples.template_removal` from the checkout
to exercise both theorem and witness checking. The `AXIOM_LEAN=1` flag
enables optional tests. Normal verification calls do not need that flag.

## Public API

| Task | Names under `axiom` |
|---|---|
| Identify the installed package | `__version__` |
| Specify real programs | `spec`, `implements`, `Real`, `Vector`, `Matrix`, `SymmetricMatrix`, `sum` |
| Capture and query a program | `capture`, `Program`, `Contract`, `Predicate`, `find_counterexample` |
| Discover and refine properties | `discover`, `conjectures`, `refine`, `sufficient_conditions`, `Finding` |
| Import and bind Lean theorems | `LeanLibrary`, `LeanTheorem`, `LeanEnvironment`, `Report.environment` |
| Declare external operator contracts | `primitive`, `ExternalLaw`, `Report.external_laws` |
| Inspect expressions | `Term`, `Sort`, `sort_of`, `walk`, `fold`, `substitute` |
| Declare and apply local rules | `theorem`, `register_rewrite`, `plan` |
| Propose and check intermediate facts | `Proof` |
| Inspect contract goals | `Obligation`, `Report.obligations`, `Report.unsolved` |
| Verify and reuse proofs | `verify`, `Session`, `Report`, `PipelineReport` |
| Write predicate contracts | `Int`, `contract`, `verified`, `Component`, `equal`, `invertible`, `positive_definite`, `positive_entries`, `injective` |
| Build linear expressions | `Expr`, `Space`, `LinearOperator`, `vector`, `scalar`, `trace`, `identity`, `zero`, `diagonal`, `columns`, `inv`, `solve` |
| Evaluate and check exact certificates | `evaluate`, `certify_injectivity`, `check_certificate` |
| Select a measured implementation | `optimize`, `Optimization`, `Trial` |
| Compile a mathematical program | `jit`, `Kernel`, `axiom.numpy` (`sum`, `size`, the functions and reductions above) |
| Check numerical behavior | `check_numerics`, `audit`, `NumericalReport`, `Audit` |

## Read a result

Start with `report.status`. For a discovery or refinement step, inspect
`finding.query` for the statement and `finding.report` for the evidence.

| Result | Meaning and next check |
|---|---|
| `PROVED` | Lean accepted the generated theorem. Read its preconditions and any added `finding.conditions` before applying it. |
| `REFUTED` from witness search | Lean checked a counterexample. Inspect `report.counterexample` and reproduce it with the exact evaluator. |
| `ASSUMED` | A pipeline step relies on a supplied contract. Inspect the corresponding assumption. |
| `CONDITIONAL` | The composition passed with outstanding dependencies. Check `report.steps` and, for operator pipelines, `report.external_laws`. |
| `UNKNOWN` | No conclusive result. Read `report.diagnostics` and available `report.unsolved` goals. A candidate counterexample here is unverified. |
| `UNSUPPORTED` | A translator or proposal checker rejected the input. Read its diagnostic before changing the mathematical claim. |

`Contract.check` evaluates **one binding** in Python. Its `CHECKED` and
`REFUTED` results describe that instance. `OUTSIDE_PRECONDITION` means a
hypothesis failed and `UNDEFINED` indicates an unmet domain obligation.
Use `find_counterexample` to request a Lean certificate of a violation.

A proof can hold vacuously under inconsistent hypotheses. Discovery and
condition search require a concrete satisfying example before reporting a
proof. Direct `verify` calls do not establish satisfiability. The Python
translation and linkage remain trusted. Read [what a kernel guarantees](EXAMPLES.md#what-a-kernel-guarantees)
before applying a mathematical result to compiled code.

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

## Search for a checked counterexample

The [template experiment](examples/template_removal.py) uses the same
mathematical program for a property query and two concrete evaluations.

```python
from examples.template_removal import DIMS, FIXED, query, seq, simultaneous

report = ax.find_counterexample(
    query, dimensions=DIMS, fixed=FIXED, values=(1, 0), limit=8,
)
if report.status == "REFUTED":
    print(seq.evaluate(report.counterexample, DIMS))
    print(simultaneous.evaluate(report.counterexample, DIMS))
```

Supply a predicate contract, fixed symbolic dimensions and optional
`fixed` input bindings. The remaining entries range over a Cartesian grid
in input order and row-major matrix order. The default values are
`(-1, 0, 1)` and the default limit is 256 attempted points, including
out-of-domain cases and undefined solves. Use exact Python integers or
SymPy rationals for matrix entries.

Axiom tests candidates with exact arithmetic. For the first admissible
violation it generates a Lean refutation of the quantified claim using the
concrete inputs. For inverse operations it supplies rational left inverses
and checks their products in Lean. A matrix inequality witness identifies
a differing entry. Only a successful Lean check returns `REFUTED`.
Inspect `report.source` and `report.diagnostics` for the certificate.

`UNKNOWN` can mean the budget ran out, no point violated the property, or
Lean could not check a candidate. An attached candidate in an `UNKNOWN`
report is unverified. Direct sums and empty matrices can be evaluated
exactly but lack a concrete Lean witness encoding. General positivity
and injectivity premises can also exceed the current witness tactics.
This search certifies failures of postconditions on defined inputs. It
skips undefined points even though `ax.verify` also asks for definedness.

## Discover properties and sufficient conditions

`ax.discover` proposes properties from a captured program's types. It returns
a dictionary of `Finding` objects. Each contains the exact `query`, its
`report` and a shortcut to the report's `status`. For example, the sequential
fit in the template experiment takes the second template as its data.
A zero result would mean the fit removes that template completely.

```python
import axiom as ax
from examples.template_removal import DIMS, FIXED, seq

grid = {"dimensions": DIMS, "fixed": FIXED, "values": (1, 0), "limit": 8}
finding = ax.discover(seq, properties="zero", **grid)["zero"]
assert finding.status == "REFUTED"
print(finding.report.counterexample["w"].T)  # [1, 1, 0]

repair = ax.sufficient_conditions(finding.query, **grid)
assert repair.status == "PROVED"
for condition in repair.conditions:
    print(condition.op, *condition.args)
print(repair.example["w"].T)  # [1, 1, 1]
```

Omit `properties` to try all applicable templates or select names with a
string or iterable. Integer and operator outputs support `zero`. Integers
also support `nonnegative` and square operators support `self_adjoint`.
For every input `x` matching the output sort and shape, `equals:x` asks
whether the output equals that input. `idempotent:x` feeds the result back
into the same argument, holds other inputs fixed and checks that the second
call is defined and leaves the result unchanged.

Both searches use the exact grid above. Supply dimensions for symbolic
spaces. Only Lean can return `PROVED` or `REFUTED`. A proof also needs at
least one exact passing example on the grid to screen out vacuous claims.
This example is checked by the exact evaluator. Fixed bindings and grid
sizes never become theorem assumptions. Use `ax.verify` directly to attempt
a proof without a grid.

`ax.sufficient_conditions` screens the original contract, then tries adding
its total definedness requirements and up to `max_terms` extra predicates
(default two). It considers zero equalities for total 1 × 1 products in the
expression and strict or weak order comparisons between integer inputs or
against zero. In this example it finds both fit invertibilities and
`u.T @ diagonal(w) @ v = 0`. It retains the original hypotheses and goals.
Inspect `repair.conditions` for just the added assumptions and `repair.query`
for the complete conditional theorem.

Search skips proposals that admit an observed failure or have no satisfying
example. After the first proof, Axiom tries dropping each added condition
in order. It keeps a deletion only if the weaker contract passes screening
and Lean proves it. Original assumptions and definedness obligations stay
intact. The search and this greedy pass share `max_attempts` verification
calls (default eight). Use `minimize=False` to stop at the first proof.
A failed deletion or exhausted budget preserves the last proved theorem.
Conditions may still be stronger than necessary. An `UNKNOWN` result leaves
the question open, including when the grid misses all valid inputs or Lean
cannot prove a candidate.

### Reuse property templates

Pass named postcondition functions in `templates`. They receive the program
inputs followed by the result, just like `program.property`. Templates can
call the captured program again. The second call contributes its domain
obligations. Use `properties=()` to skip the built-in queries.

```python
import axiom as ax

def periodicity(function, period):
    return lambda x, result: ax.equal(function(x + period), result)

program = ax.capture(lambda x: x % 7, ax.Int("x"))
findings = ax.discover(
    program, properties=(), templates={"periodic": periodicity(program, 7)}
)
assert findings["periodic"].status == "PROVED"
```

### Check model-generated conjectures

A trusted Python callback supplied as `proposer` receives a JSON-compatible
snapshot with the typed term table, output ID, allowed operations,
assumptions and definedness obligations. It can call a model or load a saved
response. Axiom makes no network calls to a model. The callback returns a
dictionary mapping unique names to predicates. For example, inspect the
context and check the [sample response](examples/conjectures.json) with

```sh
python -m examples.conjectures
python -m examples.conjectures examples/conjectures.json
```

Here term 0 is the input, term 1 the remainder and term 2 the modulus.
The proposal `{"op": "lt", "args": [1, 2]}` asks whether the remainder is
less than the modulus. Lean proves it. The second proposal claims the
remainder never exceeds the input. Lean checks the counterexample
`-1 % 7 = 6`. Term IDs are local to each snapshot.

```python
import json
from pathlib import Path

def propose(context):
    return json.loads(Path("examples/conjectures.json").read_text())

findings = ax.discover(program, properties=(), proposer=propose)
assert findings["never_increases"].status == "REFUTED"
```

Use the predicate operations and term IDs from the snapshot. It includes
zero for integer outputs and zero and transpose expressions for operator
outputs. Claims must mention the output. Invalid proposals, duplicate names
and names colliding with applicable built-ins raise an exception before
verification. The model response cannot add hypotheses or supply proof
code. Each conjecture undergoes the same exact screening and Lean checks as
the built-ins. To explore a refuted claim, pass its `finding.query` to
`ax.sufficient_conditions`.

### Build expressions and refine a conjecture

Conjecture arguments can also be nested objects using the operations in
`context["expressions"]`. Each has an `op` and a list of `args`. Leaves
are term IDs. For example, `{"op": "matmul", "args": [{"op": "transpose",
"args": [0]}, 1]}` computes the transpose of term 0 times term 1.
The other constructors are `add`, `sub`, `diagonal`, `zero_like` and
`solve`. Axiom checks types and dimensions and retains solve obligations.
Each predicate permits 32 new operations with nesting depth at most eight.
The intermediate proof API `ax.Proof` still accepts existing terms only.

Run `python -m examples.refinement` to investigate whether fitting a second
template preserves orthogonality to the first. The [example](examples/refinement.py)
constructs the new expression `u.T @ diagonal(w) @ result` and asks if it
vanishes. Use `ax.conjectures` to construct contracts without invoking Lean.

```python
import axiom as ax
from examples.refinement import residual_property
from examples.template_removal import DIMS, FIXED, seq

query = ax.conjectures(seq, residual_property)["orthogonal_to_first"]
history = ax.refine(query, dimensions=DIMS, fixed=FIXED, values=(1, 0), limit=8)
assert [step.status for step in history] == ["REFUTED", "PROVED"]
print(history[0].report.counterexample["w"].T)  # [1, 1, 0]
print(history[-1].conditions)
```

The weighted inner product is 1/2 at the checked witness. The next theorem
adds both fit invertibilities and weighted orthogonality of the templates.
Every step preserves the original goals. A proof under added assumptions
leaves the original refutation intact.

`ax.refine` returns a tuple of findings, starting with the original check.
After each Lean-checked refutation it considers scalar products, input
orthogonality, integer comparisons and bounds at the observed failing values.
It chooses a guard excluding that witness while retaining the most sampled
successes, with at least one required. It adds total domain requirements,
then checks the new contract. The search stops on proof, uncertainty, lack
of a usable guard or after `max_rounds` additions (default three). A final
`REFUTED` applies to the last attempted contract. This greedy search can
miss other repairs. Inspect the cumulative `conditions` at each step.

To guide the search, pass `suggest=callback` in place of the built-in guard
generator. The callback receives a fresh JSON-compatible snapshot including
`goals`, current `assumptions`, `definedness`, `dimensions` and the checked
`counterexample`. Integers are JSON numbers and matrices are row lists of
exact rational strings. Return one total predicate using the current term
IDs, or `None` to stop. A suggested condition can restrict the scientific
question substantially. Review the returned theorem and satisfying example.

## JAX execution

With the optional JAX extra, use `kernel = ax.jit(expanded, verify=True)`
on the example above. Call `kernel(1.5)` for execution or
`kernel.audit([(1.5,)])` for a compiled numerical check. Pass symbolic
inputs when compiling operator programs. See the [JAX guide](EXAMPLES.md#compile-verified-programs-with-jax)
for array reductions, mapmaking, precision and the limits of verification.

`kernel(*args)` returns the value and works with `jax.grad` and `jax.vmap`.
`kernel.checked(*args)` returns `(valid, value)`, with the validity flag
described in [Execute a scalar program with JAX](#execute-a-scalar-program-with-jax).
Both lower the program to the same [numerical instructions](docs/architecture.md#numerical-execution)
for the input shapes and dtype, so a kernel performs exactly the operations
that the flag and the rounding analysis describe.

For linear operators, `optimize=True` enables reassociation of vector
applications and row or column scaling for products with `ax.diagonal(w)`.
Use `ax.positive_entries(w)` to require strictly positive weights.
`verify=True` checks both the original contract and a separate rewrite proof.
Inspect `kernel.plan.rules` and `kernel.rewrite_proof` or see the
[diagonal example](examples/diagonal_mapmaker.py).

## Local rewrite rules

A theorem accepts symbolic inputs and returns a predicate. For example, this
identity factors a shared linear map out of a sum.

```python
import axiom as ax

@ax.theorem
def factor(A, B, C):
    return ax.equal(A @ B + A @ C, A @ (B + C))

U, V, W = map(ax.Space, ("U", "V", "W"))
A = ax.LinearOperator("A", V, W)
B = ax.LinearOperator("B", U, V)
C = ax.LinearOperator("C", U, V)
rule = ax.register_rewrite(factor, A, B, C, direction="both")

x, y = ax.vector("x", V), ax.vector("y", V)
choice = ax.plan((A, x, y), A @ x + A @ y, rules=(rule,))
assert choice.output == A @ (x + y)
assert choice.verify().status == "PROVED"
```

Use `ax.verify(factor, A, B, C)` to check the statement alone. Registration
checks one equality in Lean and returns a rule scoped to its callers. Each
matching side must bind all inputs. The default direction is `"forward"`.
Use `"backward"` to reverse it or `"both"` to explore both directions.
Repeated variables must match the same expression. Named spaces can specialize
consistently to other spaces, including a vector's singleton input space.

Declare conditions with `@ax.theorem(requires=...)`. Instantiated premises and
inverse obligations must occur in the available facts. These include
`ax.plan(..., requires=(... ,))` and definedness of the original expression.
The plan's certificate assumes those facts, checks definedness of its output
and proves equality to the original. Inspect `choice.applications` for the
selected steps. Each records its arguments, premises, direction, resulting
expression and a path of zero-based child indices. An empty path selects the
root. For example, the following search factors each half of a sum and then
factors the whole expression.

```python
total = A @ x + A @ y
choice = ax.plan((A, x, y), total + total, rules=(rule,))
assert [step.path for step in choice.applications] == [(0,), (1,), ()]
report = choice.verify()
assert report.status == "PROVED"
print(report.source)
```

Lean checks each distinct specialized lemma once per generated proof. It
applies that lemma to the recorded arguments and premises, lifts equalities
through their surrounding expressions with `congrArg`, and composes the steps
by transitivity. Built-in lowering and definedness still use automation.
The Python search supplies a proposed proof sequence. A wrong occurrence
can fail verification even if another proof of the final equality exists.

Search on integer and operator expressions visits at most `max_candidates=32`
distinct expressions by default, including the original. It uses breadth-first
order and minimizes tree size. Pass `cost=callable` to score each expression.
Ties favor the first candidate. This score does not predict device runtime.
Without custom rules, operator plans apply the built-in lowering pass. With
custom rules, pass `optimize=True` to run that pass after search.

Use `ax.jit(fn, *inputs, rules=(rule,), verify=True)` on an operator program
to require proofs of the original contract and final plan before execution.
JIT takes premises from the original contract. With verification disabled,
the final plan remains unchecked. Inspect `kernel.ir.expression` for the
original expression and `kernel.plan.output` for the selected one.

## Array rewrite rules

Register an array implementation to use the equality between its specification
and its implementation as a rewrite. The forward direction replaces the
specification expression with the implementation expression. For example,
this rule works inside a larger objective with a residual computed locally.

```python
import axiom as ax
from examples.array_rewrite import weighted_dot, residual_loss

rule = ax.register_rewrite(weighted_dot)
choice = ax.plan(residual_loss, rules=(rule,))
assert choice.rules == ("weighted_dot",)
assert choice.applications[0].path == (0,)
assert choice.verify().status == "PROVED"

kernel = ax.jit(residual_loss, rules=(rule,), verify=True)
```

The [complete example](examples/array_rewrite.py) replaces
`ax.sum(w * r**2)` with `(w * r) @ r` inside a sum that also contains
`t**2`. Here `r = y - t*x`. A symbolic vector rule can match a fixed-size
vector or a vector of arbitrary length. All occurrences of the same
symbolic length must agree and repeated arguments must match structurally.
Vector-valued identities are checked pointwise for every index.

An array rule can have a scalar comparison as its `requires` guard. The
planner substitutes the matched arguments into the guard and checks for a
structural match with the target guard. For example, a rule simplifying
`x / x` to `1` under `x != 0` can simplify `a + b / b` under `b != 0`.
It skips that match under `a != 0` or when the target has no guard.
Inspect `step.premises` for the instantiated condition. Logical implication
between different guards is outside this search.

Array rule expressions and guards must be free of helper calls. Symmetric
matrix assumptions are unsupported in array rules. Each input must appear
on the matching side.
Target programs can have guards, assignments and helper calls. Search
rewrites the return expression, retaining ordered assignments and their
definedness checks. It leaves separately captured helper bodies unchanged.

Array search defaults to counting operations in the return graph, counting
shared nodes once. Both `ax.plan` and `ax.jit` accept `max_candidates` and a
`cost` callback. For example, `max_candidates=1` keeps the original program.
Measure device performance separately.

The array plan proof compares the selected graph directly with the captured
implementation under the original guard. Lean checks both sides for
definedness. Array proofs currently use real arithmetic and finite-sum
expansion, while operator proofs replay each lemma application. With
`verify=True`, JIT also requires the original specification proof. The
numerical audit still compares the compiled result with the independent
specification. Run `python -m examples.array_rewrite` from a checkout with
JAX and Lean installed.

## Select a measured implementation

`ax.optimize` runs bounded search with Lean and JAX. For example, compare
two formulas for a squared difference using [this example](examples/optimize.py).

```python
import axiom as ax
from examples.optimize import baseline, residual

result = ax.optimize(
    baseline,
    rules=(ax.register_rewrite(residual),),
    cases=[(3.0, 1.0), (100003.0, 100002.0)],
    dtype="float32",
    rtol=0,
)
for trial in result.trials:
    print(trial.rules, trial.proof.status, trial.median_ns)
if result.kernel is not None:
    print(result.kernel(3.0, 1.0))
```

The original contract must verify before search. The baseline counts toward
`max_candidates` (default 8). Array search uses the supplied rules.
Operator search accepts symbolic inputs as in `ax.jit` and also tries
built-in lowering. Every alternative needs a separate proof. The optimizer
compares each verified kernel with the independent exact reference on the
supplied cases using `rtol=1e-6` and `atol=0` by default. Set these explicitly
for your application. A failed proof skips the audit. A failed audit or
out-of-domain input skips timing.

Each timing sample covers the full workload in order, synchronizing every
call and including dispatch and any input transfers. The optimizer warms
each eligible kernel before collecting `repeats` samples (default 7).
It chooses the lowest median, favoring the earlier candidate on a tie.
`result.selected` indexes `result.trials`. If none qualifies, both
`result.selected` and `result.kernel` are `None`. Inspect `trial.proof`,
`trial.audit` and `trial.samples_ns` for details. Measurements and numerical
checks are specific to these cases, precision and device.

## Interpret an expression graph

Array and operator kernels expose `kernel.ir.expression`, an `axiom.core`
expression whose nodes carry sorts such as `ax.Sort("array", (3,))`. Use
`ax.walk` to enumerate occurrences, or `ax.fold` to interpret each shared node
once. The callback receives a node and the tuple of results from its children.

```python
def depth(node, children):
    return 1 + max(children, default=0)

print(ax.fold(choice.output, depth))
```

Array compilation retains the ordered assignment expressions as well as the
return expression. The formal, exact and JAX interpreters visit assignments
in order, including discarded results. This preserves definedness obligations
for operations like division. Operator evaluation shares the same traversal
in the exact and JAX backends. Array shape inference, symbolic sum expansion
and the Lean translation of operators still use domain-specific logic.

## Inspect contract goals

```python
i = ax.Int("i")
report = ax.verify(lambda i: i, i, requires=lambda i: i >= 1,
                   ensures=lambda i, r: (r >= 0, ax.equal(r, i + 1)))
for goal in report.unsolved:
    print(goal.kind, goal.expression, goal.assumptions)
    print(goal.applicable_theorems((rule,)))
```

Direct predicate contracts, theorem checks, operator contracts with no helper
calls and plan proofs report definedness and postcondition goals. When Lean
returns `UNKNOWN` for a conjunction, Axiom checks each goal separately under
the same assumptions. Matching rules suggest possible steps. Check the
overall `report.status` for proof success.

Array reports distinguish `definedness`, helper `precondition`, `equivalence`
and `postcondition` goals. Their expressions and assumptions use generated
Lean names. For equivalence, `goal.terms` retains the two typed return graphs
and `goal.facts` contains the typed guard. Rule suggestions search both graphs
under those facts. An unproved helper gives the parent a `dependency` goal.
Inspect `report.steps` for the helper's own obligations. Unsupported programs
and linked operator proofs can still return empty obligation lists.

## Propose intermediate facts

A human, search algorithm or external model can suggest a fact for a
direct integer or operator predicate contract. The following example
uses positive definiteness of a square matrix to prove
`inv(A) @ (A @ b) = b` for every vector `b`.

```python
import json
import axiom as ax
from examples.proof_proposal import A, b, recover

report = ax.verify(recover, A, b)
proof = ax.Proof(report)
context = proof.context()
print(json.dumps(context, indent=2))

step = proof.propose(ax.invertible(A))
if step.status == "PROVED":
    result = proof.check()
    print(result.status, result.unsolved)
else:
    print(step.status, step.diagnostics)
```

The initial check proves the inverse is defined but leaves the cancellation
goal open. The proposal asks Lean to establish invertibility as a local fact
that the cancellation tactics can use. `proof.check()` generates one theorem
with the original assumptions and conclusions. Lean proves each local
`have` in order before checking the original goals. A proved step alone
does not establish the whole theorem.

For a JSON client, `proof.context()` contains terms, operations, assumptions,
accepted facts and goals with their most recent verification status. Term IDs
refer to this captured graph. In this example `A` has ID 0, so a client can
submit the following in place of the Python predicate above.

```python
step = proof.propose({"op": "invertible", "args": [0]})
```

The operations `invertible`, `positive_definite`, `positive_entries` and
`injective` take one term ID. The operations `equal`, `le` and `lt` take two.
Both interfaces use terms already in the contract. Axiom checks the operation,
indices and sorts before generating Lean. The interface accepts no raw Lean
or Python code. `UNSUPPORTED` indicates an invalid or duplicate proposal.
`UNKNOWN` means Lean did not establish it. Inspect `step.diagnostics` for
feedback. Only `PROVED` adds facts, including required definedness checks.
Call `proof.check()` to refresh the original goal statuses.

For a single equality, `rule = proof.register_rewrite("recover")` checks
the proof again and returns a local rule. When a plan applies that rule to
other symbolic dimensions, Lean replays the specialized intermediate facts
inside the lemma. Existing rule matching and premise requirements apply.

Run `python -m examples.proof_proposal` from a checkout with Lean installed.
This interface uses direct predicate reports. Array equivalence and linked
helper reports use separate proof formats. The example uses a deterministic
proposal and requires no model or network service.

## Operator contracts

For a symbolically sized real vector, use `ax.vector("x", space)`. The result
is a linear expression with a fixed one-dimensional domain. For a quadratic
form, `ax.scalar(x.T @ W @ x)` extracts a real value for comparison.
`ax.positive_definite(W)` includes symmetry. `ax.injective(P)` requires full
column rank. Both predicates support exact rational checks and Lean translation.

Use `ax.verify(fn, *inputs, forall=(competitor,))` with a decorated operator
contract or an explicit postcondition. The postcondition receives the inputs,
result and competitors in order. For a concrete check, build `ax.contract`
with explicit `requires` and `ensures`, then pass bindings for every variable
to its `check` method. The [mapmaker example](examples/mapmaker.py) demonstrates
the universal proof.

For nested `@ax.verified` operator calls, Lean checks the helper declarations
and their applications in separate modules. Use `forall` only at the entry
point. A session reuses the abstract caller proof across implementation edits
that preserve the helper contract. Lean rechecks the changed implementation
and its application. Inspect `report.steps` for reuse and diagnostics.
Use `with ax.Session() as session:` or call `session.close()` to release
temporary compiled modules. Successful reports include standalone Lean source.
See the [incremental mapmaker](examples/incremental_mapmaker.py).

You can also pass symbolic operators to `ax.verify(implementation, P, W)`
for a source-backed `@ax.implements` comparison. Use an unannotated reference
and source-backed named predicate functions. This path supports calls to
other specifications. Calls to decorated implementations inside an operator
source comparison are currently unsupported.

### External operator contracts

Use `@ax.primitive` for a symbolic model of an external operation with a
law you are willing to assume. Call it from a nested `@ax.verified`
operator pipeline. The [transform example](examples/transform_contracts.py)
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

## Use an external Lean library

Choose a **trusted** Lake project containing mathlib and your compiled
modules. Its configuration and imported Lean code can execute during a check.
Build and review dependencies yourself. Axiom does not download, rebuild
or translate third-party libraries. One verification uses one project,
including its dependency graph and compatible Lean toolchain.

### Try the bundled theorems

After the [Lean setup](#lean-setup), run these commands from the checkout
in the same shell. They compile the [example module](examples/lean/AxiomExamples/TransformLaws.lean)
into a separate directory and add it to Lean's module search path.

```sh
mkdir -p .lake/example-modules/AxiomExamples
lake env lean -R examples/lean \
  -o .lake/example-modules/AxiomExamples/TransformLaws.olean \
  examples/lean/AxiomExamples/TransformLaws.lean
export LEAN_PATH="$PWD/.lake/example-modules${LEAN_PATH:+:$LEAN_PATH}"
python -m examples.lean_binding
python -m examples.project_out
```

For your own library, run `lake build` on the relevant target in your
trusted project and supply its directory and module names to `LeanLibrary`.
A module name selects the file to import. A theorem name selects a Lean
declaration within the imported environment. Their namespaces may differ.

### Require a particular theorem

```python
import os
import axiom as ax
from examples.transform_contracts import S, B, c

library = ax.LeanLibrary(
    project=os.environ["AXIOM_LEAN_PROJECT"],
    imports=["AxiomExamples.TransformLaws"],
)

def orthonormal(S):
    return ax.equal(S.T @ S, ax.identity(S.domain))

@ax.primitive(
    requires=lambda S, c: orthonormal(S),
    ensures=lambda S, c, result: ax.equal(result, c),
    proof=library.theorem("TransformLaws.recover"),
)
def recover(S, c):
    return S.T @ (S @ c)

@ax.verified(
    requires=lambda S, B, c: orthonormal(S),
    ensures=lambda S, B, c, result: ax.equal(result, S @ (B @ c)),
)
def reconstruct(S, B, c):
    return S @ recover(S, B @ c)

report = ax.verify(reconstruct, S, B, c)
assert report.status == "PROVED"
assert not report.external_laws
print(report.environment)
```

Axiom generates a theorem for the full primitive contract. Lean applies
the named declaration and must close its remaining goals by assumption.
A missing theorem, incompatible conclusion or undischarged premise leaves
the proof `UNKNOWN`. There is no fallback to an assumed law. Omitting
`proof=` retains the [conditional behavior](#external-operator-contracts).
Other unbound primitives in a mixed pipeline still appear in
`report.external_laws`. For a library using different definitions, write
a Lean wrapper lemma matching the generated statement, including the
matrix spaces, transposes and hypotheses. The current binding language
accepts plain dotted ASCII identifiers.

### Suggest lemmas for a direct proof

```python
from examples.project_out import program, orthogonal, orthonormal_rows

report = ax.verify(
    program, requires=orthonormal_rows, ensures=orthogonal,
    libraries=[library], lemmas=["TransformLaws.project_out"],
)
assert report.status == "PROVED"
```

Direct predicate contracts, captured programs and `@ax.theorem` declarations
accept these keywords. Lean checks that each hint resolves and tries the
hints on individual goals before built-in automation. A proof can succeed
without using a hint. Use `proof=` on a primitive to require a particular
application. For nested operator calls, bindings determine the imports.
Source-backed array equivalence does not accept external hints.

In a Python environment with sotodlib and NumPy, you can also compare the
installed implementation with the exact real model. This optional check
uses two samples and one row with entries from `{-1, 0, 1}`. It compares
the output formula for every case, including nonorthonormal modes. The
orthogonality theorem separately requires orthonormal rows.

```python
from examples.project_out import compare_numpy
from sotodlib.mapmaking.utils import project_out

assert compare_numpy(project_out) == 81
```

### Inspect and replay the evidence

`report.environment` records the project path, declared toolchain pin, Lake
manifest hash when present, requested theorem names and SHA-256 hashes of
directly imported `.olean` files. Keep the project revision and the full
build environment with these details. The hashes alone do not identify all
transitive dependencies. Rebuild changed modules before verification.
Axiom uses the compiled files currently visible to Lake. It rechecks
externally bound pipelines on each call, including within a session.

For a successful report, write `report.source` to `Replay.lean` and run
`lake env lean Replay.lean` in the same project with the same imports
available. Inspect the final `#print axioms program`. Axiom accepts only
`propext`, `Classical.choice` and `Quot.sound` as foundational axioms.
A proof depending on `sorryAx` or another axiom fails this check.
A missing project or unbuilt import raises a setup error before verification.

## Develop and build

From the repository root, `uv sync` installs the editable core alone.
To include numerical checks, run the following commands.

```sh
uv sync --extra numerics
uv run --extra numerics python -m unittest discover -s tests
uv build
```

The build writes a source archive and wheel under `dist/`. To include
Lean and JAX checks after the [Lean setup](#lean-setup), run

```sh
AXIOM_LEAN=1 JAX_PLATFORMS=cpu uv run --extra jax python -m unittest discover -s tests
```

Without `AXIOM_LEAN`, the test runner skips the optional Lean checks.
For a focused check of external contracts, append `-p 'test_primitives.py'`
to the discovery command.
