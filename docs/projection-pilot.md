# Worked pilot: does subtracting modes actually remove them?

A scientific routine can implement its formula perfectly while the formula
fails to achieve the intended goal. This pilot separates those questions
using the real column-vector case of `sotodlib.mapmaking.utils.project_out`.
The [example module](../examples/project_out.py) contains the Axiom model.
You can run the mathematical checks without installing sotodlib.

Follow [setup](setup.md) first. Run the Python blocks in order in one
session from the Axiom root. If you want to run through the final proof,
[build the example Lean module](lean-libraries.md#build-the-example-module)
in the shell before starting Python.

## 1. Translate a single routine

Let `d` be an n-by-1 data column. Each row of an m-by-n real matrix `V` is
a pattern to remove. The routine computes a coefficient for each pattern
and subtracts their weighted sum.

```python
import axiom as ax
import sympy as sp

samples = ax.Space("Samples")
modes = ax.Space("Modes")
d = ax.vector("d", samples)
V = ax.LinearOperator("V", samples, modes)

def project_out(d, V):
    return d - V.T @ (V @ d)

program = ax.capture(project_out, d, V)
print(program.expression)
```

Check that the model follows the original routine's order of operations.
Here matrix multiplication replaces two NumPy `.dot` calls on 2-D arrays.
This translation excludes complex conjugation, broadcasting, in-place
updates, batching and any normalization performed by a caller.

## 2. Ask an independent question

A residual has no component along the rows of V when every row has zero
inner product with it. This gives a test independent of how the residual
was computed.

```python
def orthogonal(d, V, result):
    return ax.equal(V @ result, ax.zero(result.domain, V.codomain))

original = program.property(orthogonal)
print(original.requires, original.defined)
```

Both tuples should be empty. No assumption about mode normalization has
entered the statement. Returning the formula itself as the expected answer
would miss the scientific question.

## 3. Check two tiny cases

```python
dims = {"Samples": 2, "Modes": 1}
bad = {"d": sp.Matrix([1, 0]), "V": sp.Matrix([[1, 1]])}
good = {"d": sp.Matrix([1, 2]), "V": sp.Matrix([[1, 0]])}

for inputs in (bad, good):
    residual = program.evaluate(inputs, dims)
    print(original.check(inputs, dims), list(residual), list(inputs["V"] * residual))
```

The exact Python evaluator should print these two lines.

```text
REFUTED [0, -1] [-1]
CHECKED [0, 2] [0]
```

For the first row, the coefficient is 1. Subtracting the pattern
`[1, 1]` from `[1, 0]` leaves `[0, -1]`. The inner product is −1.
These are exact evaluations of individual inputs. They are useful even
when Lean is unavailable.

## 4. Check the counterexample in Lean

```python
witness = ax.find_counterexample(original, dimensions=dims, fixed=bad)
print(witness.status)
if witness.status != "REFUTED":
    raise RuntimeError(witness.diagnostics)
print(witness.counterexample)
```

This call pins the candidate to one known failure. Lean checks a refutation
of the original universal statement. Without a known case you can specify
`values=(-1, 0, 1)` and `limit=81` instead of `fixed=bad` to search this
small space. An exhausted search returns `UNKNOWN`. Witness search skips
undefined inputs. Check domain failures separately.

## 5. Prove a more precise claim

Multiplying the residual by V gives `Vd − (V Vᵀ)(Vd)`. If the rows are
orthonormal, then `V Vᵀ = I`, and the two terms cancel. This is a
sufficient condition. Merely rescaling every row to length one does not
make different rows orthogonal.

```python
def orthonormal_rows(d, V):
    return ax.equal(V @ V.T, ax.identity(V.codomain))

restricted = program.property(orthogonal, requires=orthonormal_rows)
assert original.requires == ()
assert restricted.check(bad, dims) == "OUTSIDE_PRECONDITION"
assert restricted.check(good, dims) == "CHECKED"

attempt = ax.verify(restricted)
print(attempt.status)
for goal in attempt.unsolved:
    print(goal.kind, goal.expression)
```

A successful proof here would be sufficient. If automation returns
`UNKNOWN`, inspect `attempt.source` and `attempt.diagnostics`. The next
check uses the [project-specific theorem](../examples/lean/AxiomExamples/TransformLaws.lean)
without changing the Python claim.

```python
from examples.lean_binding import example_library

proof = ax.verify(
    restricted,
    libraries=[example_library()],
    lemmas=["TransformLaws.project_out"],
)
if proof.status != "PROVED":
    raise RuntimeError(proof.diagnostics)
print(proof.status, proof.environment.theorems)
```

The resulting statement is for arbitrary finite dimensions. The two-sample
size restricted the search and evaluations only. Save `witness.source` and
`proof.source` separately. The [replay guide](lean-libraries.md#replay-a-proof)
explains how to check the generated files.

## 6. Compare with the actual implementation

This optional block requires the target package and its dependencies.
Run it in an environment in which the intended checkout is importable.
Record the printed path and its Git revision.

<!-- not run: needs sotodlib -->
```python
import inspect
from examples.project_out import compare_numpy
from sotodlib.mapmaking.utils import project_out as actual_project_out

print(inspect.getsourcefile(actual_project_out))
print(compare_numpy(actual_project_out))
```

The expected count is 81, covering every assignment of −1, 0 or 1 to four
entries. The comparison checks the subtraction formula even when the rows
are unnormalized. It cannot establish the orthogonality claim on that larger
domain. If sotodlib is missing, report this step as skipped. Passing the
Axiom model itself as the production routine would make the comparison
circular.

## 7. Review the caller before drawing a conclusion

Find where the real `V` comes from. Is it orthonormal by construction?
Does the caller remove dependent rows? If a mask changes the inner product,
is the intended condition actually weighted orthogonality? Revisit the
specification when the answer changes.

For floating-point inputs, a measured `V @ V.T` close to the identity
does not establish the exact hypothesis. Report the deviation and the
remaining component on representative inputs. The identity above suggests
what to measure. Use the [audit guide](numerical-audits.md) and preserve
both the unrestricted failure and the restricted theorem in the
[report](report-template.md).
