# Test code that Axiom cannot read

Axiom proves claims about formulas. The code you run may be a compiled library, or
use operations that Axiom does not know. You can still test it: against a formula
that Axiom has proved, and for properties such as symmetry. A test covers the inputs
it ran on. It is no proof.

The [complete example](../examples/outside_code.py) tests a solver that uses Fourier
transforms. Run it with `python -m examples.outside_code`.

## Compare with a formula

Suppose that `fast` solves `N @ x = d` for a matrix that couples neighbors around a
circle. State what it should compute, and prove what you need to know about that.

```python
import axiom as ax
import numpy as np

X = ax.Space("X")
N = ax.LinearOperator("N", X, X)
d = ax.vector("d", X)

solution = ax.capture(
    lambda N, d: ax.solve(N, d),
    N,
    d,
    requires=lambda N, d: ax.positive_definite(N),
)
proof = ax.verify(solution, ensures=lambda N, d, x: ax.equal(N @ x, d))
print(proof.status)  # PROVED
```

Then run the code on a few inputs.

```python
def matrix(n):
    first = np.zeros(n)
    first[[0, 1, -1]] = 4.0, -1.0, -1.0
    return np.stack([np.roll(first, k) for k in range(n)], axis=1)


def fast(N, d):
    spectrum = np.fft.rfft(N[:, 0]).real
    return np.fft.irfft(np.fft.rfft(d) / spectrum, len(d))


rng = np.random.default_rng(1)
cases = [(matrix(n), rng.integers(-5, 6, n).astype(float)) for n in (4, 7, 8)]
report = ax.check_against(fast, solution, cases, rtol=1e-13, scale="array")
print(report)  # PASSED
```

Each case holds the arguments for the code and the formula. If your code takes other
arguments, wrap it in a function that takes those of the formula. A vector can be a
plain array or a column.

**The reference** can be

- a program from `ax.capture`, or an `@ax.spec` function. Axiom computes the exact
  result for the numbers in the case, so every difference is an error of the code.
  This takes exact arithmetic with full matrices. Use small sizes.
- any other function, such as an older version of the code, or `solution.to_jax()`.
  Use this for large arrays. The reference then has rounding errors of its own, and
  `report.exact` is false.

**The tolerance** for an entry is `atol + rtol * size`. By default the size is the
expected value of that entry. A Fourier transform spreads rounding errors over the
whole array, so small entries have large relative errors. `scale="array"` takes the
largest expected entry as the size for all of them. Decide what error your analysis
can accept before you look at the result.

| Status | Meaning |
|---|---|
| `PASSED` | Every entry of every case is within the tolerance. |
| `FAILED` | `report.failure` has the inputs and the worst entry of the first case that is not. |
| `OUT_OF_DOMAIN` | A condition of the formula is false for a case, so there is nothing to compare. |

Conditions are checked exactly too. `V @ V.T == I` is almost never true for rounded
numbers. Leave such a condition out of the captured program and put it in the claim.

## Test an operator at full size

Large solvers get a function that applies a matrix, not the matrix. `ax.check_operator`
tests such a function on random inputs. It needs no formula and no matrix.

```python
n = 100_000
first = np.zeros(n)
first[[0, 1, -1]] = 4.0, -1.0, -1.0
spectrum = np.fft.rfft(first).real


def weight(d):
    return np.fft.irfft(np.fft.rfft(d) / spectrum, n)


def late(d):
    return np.roll(weight(d), 1)


for code in (weight, late):
    report = ax.check_operator(
        code, np.zeros(n), symmetric=True, semidefinite=True
    )
    print(report)
```

The second argument is an array with the shape and dtype of an input. Any shape
with at least one entry works. The second function moves the result by one entry. It is
still linear, and the test of the symmetry fails.

| Property | Test | Asked for with |
|---|---|---|
| Linear | `A(x + c y) = A(x) + c A(y)` and `A(0) = 0`, for small and large `c` | always |
| Transpose | `<A(x), y> = <x, B(y)>` | `adjoint=B` |
| Symmetric | `<A(x), y> = <x, A(y)>` | `symmetric=True` |
| Semidefinite | `<x, A(x)> >= 0` | `semidefinite=True` |

`report.properties` has the largest error of each. The default tolerance `rtol=1e-9`
suits `float64`. For `float32` use about `1e-5`.

What random inputs can miss:

- A mistake in a few entries of a large array changes the products very little. Add
  comparisons on small sizes, where every entry counts.
- An operator with a few negative directions among many positive ones can pass the
  semidefinite test. A failure means that `<x, A(x)>` was negative by more than the
  tolerance for one of the inputs.

These are the properties that the [operator proofs](operators.md) assume. Conjugate
gradients, for example, needs a symmetric positive definite operator.

## Keep the result

`ax.write_evidence(report, "evidence")` saves either report as JSON, with the
tolerances and the errors. A comparison includes the failing input. An operator check
includes the seed of its random inputs. See [evidence](evidence.md).
