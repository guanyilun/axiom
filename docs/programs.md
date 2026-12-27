# Write programs Axiom can read

This page is about functions with `@ax.spec` and `@ax.implements`. Axiom reads
their source; it does not run them to prove a claim.

- [Functions Axiom knows](functions.md) lists what you can call.
- [Prove loops](loops.md) covers `fori_loop`, `scan` and `while_loop`.
- [When a check does not pass](troubleshooting.md) explains the messages.

## The rules

```python
import axiom as ax
import axiom.numpy as anp


@ax.spec
def chi_square(r: ax.Vector["n"], sigma: ax.Real):
    return anp.sum((r / sigma) ** 2)


def positive(r, sigma):
    return sigma > 0


@ax.implements(chi_square, requires=positive)
def scaled(r, sigma):
    total = r @ r
    return total / sigma**2


print(ax.verify(scaled).status)  # PROVED
```

- **Annotate the inputs of the specification.** The implementation takes the same
  inputs in the same order.

  | Annotation | Input |
  |---|---|
  | `ax.Real` | One real number |
  | `ax.Vector["n"]`, `ax.Matrix["m", "n"]` | Any size, including 0. Equal names mean equal sizes. |
  | `ax.Vector["n // 2 + 1"]` | [A size computed from another](#use-a-size-computed-from-another) |
  | `ax.Matrix["f", "m", "n"]` | A matrix for each of `f` rows. See [below](#use-a-different-matrix-for-every-row). |
  | `ax.Vector[3]`, `ax.Matrix[2, 3]` | A fixed size |
  | `ax.SymmetricMatrix[3]` | A fixed size, equal to its transpose |
  | `ax.Complex`, `ax.ComplexVector["n"]`, `ax.ComplexMatrix["m", "n"]` | [Complex numbers](#use-complex-numbers), any size |

- **Write a body as assignments and one final `return`.** Python's `if`, `for`,
  `while`, `+=` and changes in place are not read. Use `anp.where`, `lax.cond`, the
  `lax` loops and `x.at[i].set(v)`.
- **Call functions from Axiom,** such as `anp.sqrt`, not `np.sqrt`. Your own
  functions need `@ax.spec` or `@ax.implements`, or must be
  [defined inside the program](#define-a-function-inside-a-program). Programs with
  `@ax.verified` can [call others too](#share-a-function-with-the-claim).
- **Put conditions on the inputs in `requires=`.** It takes a function of the first
  inputs, or of all of them, that returns comparisons. A guard must be defined
  everywhere, so it cannot divide by an input.
- **Keep the functions in a file.** Axiom cannot read the source of a function typed
  in a Python prompt.
- **Remember that a decimal is exact.** `0.1` means the number Python stores, which
  is not one tenth. Write `1 / 10` for one tenth.
- **Numbers can have a name outside the function,** such as `STEPS = 50` at the top of the
  file, `math.pi` or `settings.STEPS` from an imported module. Axiom reads the value when it
  reads the program, so a proof holds for that value only. Make it an input to prove a claim
  for every value. `math.pi` is the number Python stores, not π. The name must stand for a
  Python `int`, `float` or `complex`, so convert a NumPy number with `float(...)`.

To check a function that breaks these rules, trace it instead. See
[captured programs](captured-programs.md).

## Prove a claim about the result

Some functions have no simpler formula to compare with, such as a solver. State what
must hold for the result with `@ax.verified`, and annotate the inputs as for
`@ax.spec`:

```python
import axiom as ax
import axiom.numpy as anp


def some(x):
    return anp.size(x) > 0


def centered(x, result):
    residual, center = result
    return anp.sum(residual) == 0, residual + center == x


@ax.verified(requires=some, ensures=centered)
def remove_mean(x: ax.Vector["n"]):
    center = anp.mean(x)
    return x - center, center


report = ax.verify(remove_mean)
print(report.status)  # PROVED
for goal in report.obligations:
    print(goal.status, goal.expression)
```

- The function returns a number, an array with named sizes or a tuple of them.
- `ensures` takes the inputs, then the result. It returns one condition or a tuple. A
  comparison of arrays holds if it holds for every entry. `requires` takes the inputs.
- Axiom proves that every result is defined, and one theorem per condition. The report
  is `PROVED` if all of them are. `report.steps` has their proofs if there are several.
- Axiom runs `requires` and `ensures` once on symbolic values, so they can be lambdas.
  It reads the function itself from its source, with the rules above.
- [Loops](loops.md) take `invariant=` and `decreases=` as usual, and `ax.jit` compiles
  the function. An audit needs a reference, so compare the kernel with other code by
  [`ax.check_against`](outside-code.md).
- A weak claim is easy to prove. `residual + center == x` also holds for a center of 0.
  Ask what a wrong function could still satisfy.
- Another function that is read from its source cannot call such a function yet.

## Define a function inside a program

Write a step that a program needs more than once as a local function:

```python
import axiom as ax
import axiom.numpy as anp
from axiom import lax


def solved(A, d, tol, limit, result):
    x, steps = result
    rest = A.T @ d - A.T @ (A @ x)
    return (steps >= limit) | (anp.sum(rest**2) <= tol)


@ax.verified(ensures=solved)
def least_squares(
    A: ax.Matrix["m", "n"], d: ax.Vector["m"], tol: ax.Real, limit: ax.Real
):
    def normal(v):
        return A.T @ (A @ v)

    def step(state):
        i, x, r = state
        q = normal(r)
        curvature = r @ q
        safe = anp.where(curvature > 0, curvature, 1)
        a = anp.where(curvature > 0, r @ r / safe, 0)
        return i + 1, x + a * r, r - a * q

    x = A.T @ d
    start = 0, x, A.T @ d - normal(x)
    i, x, r = lax.while_loop(lambda s: (s[0] < limit) & (s[2] @ s[2] > tol), step, start)
    return x, i


def residual(state, A, d, tol, limit):
    i, x, r = state
    return r == A.T @ d - A.T @ (A @ x)


print(ax.verify(least_squares, invariant=residual).status)  # PROVED
```

- Axiom reads a call as the body of the function, with the arguments computed first. An
  argument that the body does not use must still be defined.
- The function is a `def` or a lambda. Assign the names it uses before you define it. It can use names from the program around it,
  return a tuple, call other local functions and take one as an argument.
- It takes positional inputs without defaults, and it cannot call itself.
- `requires`, `ensures` and invariants cannot call a function that is local to the program.

### Share a function with the claim

A program with `@ax.verified` can also call an ordinary function outside it. The claim can
then use the same function:

```python
import axiom as ax
import axiom.numpy as anp


def low_modes(U, x):
    """Keep the part of x that the columns of U span at each frequency."""
    y = ax.vmap(lambda M, r: M @ (M.T.conj() @ r))(U, anp.fft.rfft(x).T)
    return anp.fft.irfft(y.T, x.shape[-1])


def symmetric(U, x, y, out):
    return out[0] == anp.sum(low_modes(U, x) * y), out[1] >= 0


@ax.verified(ensures=symmetric)
def products(
    U: ax.ComplexMatrix["n // 2 + 1", "d", "m"],
    x: ax.Matrix["d", "n"],
    y: ax.Matrix["d", "n"],
):
    return anp.sum(x * low_modes(U, y)), anp.sum(x * low_modes(U, x))


print(ax.verify(products).status)  # PROVED
```

- Axiom reads the source of the function, so it follows the same rules as the program. It
  can be in an imported module, as in `filters.low_modes(U, x)`. It cannot have a decorator.
- A claim is only as good as the functions it uses. The one above would also hold if
  `low_modes` returned 0. If a mistake in a shared function matters, state what the function
  should do in a claim of its own.
- Programs with `@ax.spec` and `@ax.implements` cannot do this. Give the function `@ax.spec`
  there.

## Use complex numbers

```python
import axiom as ax
import axiom.numpy as anp


@ax.verified(ensures=lambda x, w, tau, out: out == x)
def undo(x: ax.Vector["n"], w: ax.Vector["n"], tau: ax.Real):
    """Apply a filter with a time constant to each entry, then divide it out."""
    response = 1 / (1 + 1j * w * tau)
    y = response * x
    return (y / response).real


@ax.verified(ensures=lambda A, x, y, out: out == anp.vdot(A.T.conj() @ y, x))
def adjoint(
    A: ax.ComplexMatrix["m", "n"], x: ax.ComplexVector["n"], y: ax.ComplexVector["m"]
):
    return anp.vdot(y, A @ x)


print(ax.verify(undo).status, ax.verify(adjoint).status)  # PROVED PROVED
```

- A real operand becomes complex next to a complex one, as in NumPy. The way back is
  `.real`, `.imag` or `anp.abs`. An array of real numbers cannot hold a complex one.
- `x @ y` does not conjugate. `anp.vdot(x, y)` conjugates `x`, so `anp.vdot(z, z).real`
  is the sum of `abs(z) ** 2`.
- Complex numbers have no order: compare them with `==` and `!=`, and compare their
  parts with `<`. A loop carries them if its first state is complex, such as `0j`.
- [These functions](functions.md#complex-numbers) take complex numbers. Others, such as
  `anp.exp`, do not yet. Neither do operators, rounding bounds, audits and
  `ax.optimize`.
- A function can replace a real matrix, also in products with complex arrays. It cannot
  replace a complex matrix.
- `ax.jit` runs `complex64` with `float32` inputs and `complex128` with `float64`.
  `jax.grad` of a real result with respect to a complex input is the conjugate of the
  direction of steepest ascent. Axiom proves values, not gradients.

## Use elementwise functions

`axiom.numpy` has real functions that work in every layer: specifications,
captured programs, Lean proofs, exact evaluation, JAX kernels and numerical
audits. A function such as `sqrt` that is not defined everywhere adds its condition
as a goal, as division adds a nonzero denominator.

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

[Functions Axiom knows](functions.md) lists them all with their conditions. On
arrays they apply to each entry, and a scalar combines with every entry.

As in NumPy, `where(c, a, b)` evaluates both branches, so both must be defined: a
condition `c` does not excuse `sqrt(x)` in the branch it does not select. Use
[`lax.cond`](#evaluate-one-branch) when only the selected branch is defined.

Each function is one module in `src/axiom/ops/` that gives its Lean name, its
condition, its exact value and its NumPy and JAX names. To add one, start from a
similar module and from `tests/test_ops.py`, which holds its reference values and
Lean claims. [The core](core.md) and [the architecture](architecture.md) explain
the layers.

## Use reductions

`anp.mean`, `anp.var`, `anp.std` and `anp.dot` are defined from Axiom's
primitives: `mean(x)` is `sum(x) / size(x)`, `var(x)` is the mean squared
deviation (NumPy's default, dividing by the length), `std(x)` is
`sqrt(var(x))` and `dot(x, y)` is `sum(x * y)`. `anp.size(x)` and, in source,
`len(x)` give a vector's length as a real. On ordinary arrays these functions
run NumPy's functions of the same name.

Dividing by the length adds the goal `len(x) ≠ 0`, so claims about a mean
need a nonempty vector:

```python
import axiom as ax
import axiom.numpy as anp


def nonempty(x, c):
    return anp.size(x) > 0


@ax.spec
def scaled(x: ax.Vector["n"], c: ax.Real):
    return c**2 * anp.var(x)


@ax.implements(scaled, requires=nonempty)
def scaled_first(x, c):
    return anp.var(c * x)


print(ax.verify(scaled_first).status)  # PROVED
```

Without `requires`, the same claim is not proved: for the empty vector both
sides are undefined. Axiom proves by itself that `std` is defined for a
nonempty vector, since a variance is never negative.

With the decorators, adding a constant to every entry, as in
`var(x + c) = var(x)` or `mean(x + c) = mean(x) + c`, currently gives
`UNKNOWN`. [Trace the function](captured-programs.md#shift-every-entry-of-a-vector)
to prove such a claim.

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

These programs take reals and arrays with named sizes, such as `Vector["n"]`:
arrays of fixed size have no conditions per entry. A program with conditions per
entry or with `lax.cond` cannot yet call other `@ax.spec` or `@ax.implements`
functions, take `ensures=` or be used in an `ax.Theorem`.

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

## Use a size computed from another

A size can be written `n // k + c`, with whole numbers `k` from 1 and `c`
from 0, such as `n // 2 + 1`, `n // 4` or `n + 1`:

```python
import axiom as ax
import axiom.numpy as anp
from axiom import lax


@ax.verified(ensures=lambda x, w, out: (out[0] == anp.sum(w), out[1] == w[0]))
def total(x: ax.Vector["n"], w: ax.Vector["n // 2 + 1"]):
    return lax.fori_loop(0, w.shape[-1], lambda i, s: s + w[i], 0.0), w[0]


print(ax.verify(total).status)  # PROVED
```

- The proof covers every `n`. Division rounds down, as in Python.
- Two sizes are equal only if they have the same name and numbers. `n // 2 + 1` and
  `m` are different even if you know that `m` is `n // 2 + 1`.
- Axiom does not work out `n` from such an axis: 3 entries fit both `n = 4` and `n = 5`.
  To run, the function also needs an axis of size `n` in its inputs. A wrong length is
  an error.
- An array of size `n // 2 + 1` is never empty, so `w[0]` needs no condition.

## Apply a function to every row

`ax.vmap(f)(X)` applies `f` to each row of `X` and stacks the results, as
`jax.vmap` does. Use it for a function that takes one vector, such as `anp.var`,
or for one you wrote for a single example:

```python
import axiom as ax
import axiom.numpy as anp


@ax.spec
def predictions(X: ax.Matrix["m", "n"], w: ax.Vector["n"], b: ax.Real):
    return X @ w + b


@ax.spec
def predict(x: ax.Vector["n"], w: ax.Vector["n"], b: ax.Real):
    return x @ w + b


@ax.implements(predictions)
def one_at_a_time(X, w, b):
    return ax.vmap(predict, in_axes=(0, None, None))(X, w, b)


print(ax.verify(one_at_a_time).status)  # PROVED
```

The proof is for one arbitrary row, so it covers any number of rows. The function
must be defined on every row: a mean of each row needs `anp.size(X, axis=1) > 0`.

- `in_axes` is 0 for rows, or the entries of a vector; 1 for columns; `None` for an
  argument that every call takes whole; or a tuple with one of these per argument.
- The function is a lambda, a local function, an Axiom function such as `anp.var`,
  another `ax.vmap(...)`, or a function with `@ax.spec` or `@ax.implements`. Axiom
  reads the body of a decorated function again and does not use its proof.
- It returns a real, a vector, a condition on either, or a tuple of them. Results are stacked as rows;
  take `.T` of numbers for columns.
- Call the result at once, as in `ax.vmap(f)(X)`.
- A loop inside the function is proved when each step adds a term or multiplies by
  a factor. A loop that needs an invariant is `UNKNOWN` here.

`ax.jit` runs it with `jax.vmap`. The function also works without Axiom's kernel, on
NumPy arrays and under `jax.jit` and `jax.grad`. To run a proved function on a batch without
proving anything about the batch, [apply `jax.vmap` to the kernel](jax.md#jax-execution).

### Use a different matrix for every row

`ax.Matrix["f", "m", "n"]` is a stack of `f` matrices, and `ax.ComplexMatrix` takes three
sizes too. The first axis counts the matrices, as in NumPy. `ax.vmap` gives the function
one of them for every row:

```python
import axiom as ax
import axiom.numpy as anp


@ax.verified(
    requires=lambda U, w, x, y: anp.all(w >= 0),
    ensures=lambda U, w, x, y, out: (out[0] == out[1], out[2] >= 0),
)
def coupled(
    U: ax.Matrix["f", "d", "m"],
    w: ax.Matrix["f", "d"],
    x: ax.Matrix["f", "d"],
    y: ax.Matrix["f", "d"],
):
    of_x = ax.vmap(lambda M, v, r: v * r + M @ (M.T @ r))(U, w, x)
    of_y = ax.vmap(lambda M, v, r: v * r + M @ (M.T @ r))(U, w, y)
    return anp.sum(y * of_x), anp.sum(of_y * x), anp.sum(x * of_x)


print(ax.verify(coupled).status)  # PROVED
```

- Axiom proves that such products are linear, how they combine, and that they are
  symmetric or positive semidefinite if the form of each matrix shows it, as
  `M @ M.T` and `M + M.T` do.
- A condition on every matrix can also show this. See
  [below](#put-conditions-on-matrices).
- In a [loop](loops.md), `B[k]` is the matrix at the loop's index.
- A stack is an input. Arithmetic on whole stacks and comparisons of them, stacks as states
  of a loop, functions under `ax.vmap` that return a matrix, and stacks of fixed size are
  not supported.
- For one matrix per frequency, see [transforms of real data](functions.md#one-matrix-per-frequency).

### Put conditions on matrices

`anp.all(M == M.T)` says that a matrix is symmetric, and `anp.eye(n)` is the identity
matrix. A function under `ax.vmap` can return such a condition, which then holds for every
matrix of a stack:

```python
import axiom as ax
import axiom.numpy as anp


def inverses(M, N):
    return anp.all(M @ N == anp.eye(M.shape[0]))


@ax.verified(
    requires=lambda M, N, x, y: (
        ax.vmap(inverses)(M, N),
        ax.vmap(lambda A: anp.all(A == A.T))(M),
    ),
    ensures=lambda M, N, x, y, out: (out[0] == x, out[1] == out[2]),
)
def solve_rows(
    M: ax.Matrix["f", "d", "d"],
    N: ax.Matrix["f", "d", "d"],
    x: ax.Matrix["f", "d"],
    y: ax.Matrix["f", "d"],
):
    back = ax.vmap(lambda A, B, r: B @ (A @ r))(M, N, x)
    of_x = ax.vmap(lambda B, r: B @ r)(N, x)
    of_y = ax.vmap(lambda B, r: B @ r)(N, y)
    return back, anp.sum(y * of_x), anp.sum(of_y * x)


print(ax.verify(solve_rows).status)  # PROVED
```

- Axiom rewrites with equations between matrices, such as `A.T == A`,
  `A == A.T.conj()`, `A @ B == anp.eye(n)` and `A @ A == A`. This also works for one matrix.
- From `A @ B == anp.eye(n)` for square matrices, it uses that `B @ A` is the identity too,
  and that `B` is symmetric or Hermitian if `A` is.
- `anp.eye` takes the length of an array, such as `x.shape[0]`.
- A condition holds for real numbers. The rounded inverse of a matrix satisfies
  `A @ B == anp.eye(n)` only approximately, so the claim is about the exact inverse.
- That every matrix is positive semidefinite cannot be written as a condition. Build the
  matrices from factors, such as `M @ M.T`.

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
  [Fill an array in a loop](loops.md#fill-an-array-in-a-loop).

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
Python function. A branch can call [local functions](#define-a-function-inside-a-program),
but not other decorated programs. Under
`ax.jit` this is `jax.lax.cond`, so the validity flag and the gradient come
from the selected branch alone.
