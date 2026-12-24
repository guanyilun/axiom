# Work with captured programs and theorems

`ax.verify` on an `@ax.implements` function covers most checks. This page has the
other ways to state a claim.

| You want to | Section |
|---|---|
| Prove a property of a formula, such as a sign or a bound | [Prove a property](#prove-a-property-before-choosing-an-implementation) |
| Keep the Lean file of a proof | [Replay a scalar proof](#replay-a-scalar-proof) |
| Check a function that Axiom cannot read as source, by tracing it | [Check a captured program](#check-a-captured-program-against-a-source-reference) |
| Prove a helper once and reuse it | [Compose captured programs](#compose-captured-programs) |
| Bound the rounding error of one calculation | [Derive a rounding bound](#derive-a-conditional-rounding-bound) |

## Prove a property before choosing an implementation

State a claim about the reference alone, then ask for it of an implementation.

```python
import axiom as ax


@ax.spec
def objective(x: ax.Real):
    return (x - 1) ** 2


@ax.implements(objective)
def expanded(x):
    return x * x - 2 * x + 1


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

## Check a captured program against a source reference

`axiom.frontends.tracing.capture` runs a Python function once on typed variables
and records what it computes. Ordinary Python helpers, `if` on constants and `for`
over a fixed range are fine, because only the recorded operations matter. Inputs are reals
and arrays with named sizes. For arrays of fixed size use the decorators.

This is a different function from `ax.capture`, which traces
[linear operators and integers](operators.md).

The program and its reference share the same input variables in the same order. The
optional guard is a program that returns a condition. Save this example in a file,
because `from_source` reads the source of the reference.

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

The claim covers every length `n`, including zero. Here the reference sums squared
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

A vector result means equality at every index. Matrices, conditions, loops and the
[functions Axiom knows](functions.md) work as in decorated programs. Python helpers
that run during tracing have no separate proof.

### Shift every entry of a vector

Adding a constant leaves a variance unchanged. The guard says that the vector
is not empty, so the division by its length is defined.

```python
import axiom.numpy as anp
from axiom.core import Vector

inputs = (Var("x", Vector("n")), Var("c", REAL))


def variance(x, c):
    return anp.var(x)


shifted = capture(lambda x, c: anp.var(x + c), inputs)
nonempty = capture(lambda x, c: anp.size(x) > 0, inputs)
report = ax.verify(
    shifted, against=from_source(variance, inputs), requires=nonempty
)
print(report.status)  # PROVED
```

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
[local rounding assumptions](architecture.md#from-local-rounding-to-an-absolute-error-bound).
The Lean replay currently specializes to the weighted fit. A Python analysis
alone does not produce a proof.
