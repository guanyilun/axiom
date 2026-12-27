# Functions Axiom knows

These functions work in specifications, implementations, captured programs,
proofs, exact evaluation, `ax.jit` and audits. They have the names and meaning
of NumPy, JAX and SciPy. Import them from Axiom:

```python
import axiom.numpy as anp
from axiom import lax, nn
from axiom.scipy import special, stats
```

A function with an entry under **Defined for** adds that condition to what must
be proved. State it with `requires=` unless it follows from the program. All
other functions accept every real number. On arrays, a function of real numbers
applies to each entry, and its condition must hold for every entry.

## Functions of real numbers

### Arithmetic and rounding

| Function in `axiom.numpy` | Defined for |
|---|---|
| `abs`, `sign`, `negative`, `positive`, `square`, `copysign(x, y)` | |
| `maximum`, `minimum`, `fmax`, `fmin`, `clip(x, lo, hi)`, `heaviside(x, h)` | |
| `floor`, `ceil`, `trunc` | |
| `reciprocal(x)` | `x != 0` |
| `mod(x, y)`, `remainder` (sign of `y`), `fmod` (sign of `x`) | `y != 0` |
| `where(c, a, b)` | both `a` and `b` defined, whichever is selected |

### Powers, exponentials and logarithms

| Function in `axiom.numpy` | Defined for |
|---|---|
| `exp`, `exp2`, `expm1`, `cbrt`, `hypot(x, y)` | |
| `logaddexp(x, y)`, `logaddexp2(x, y)`, `sigmoid`, `softplus` | |
| `sqrt(x)` | `x >= 0` |
| `log`, `log2`, `log10` | `x > 0` |
| `log1p(x)` | `x > -1` |
| `power(x, y)` | `x > 0` |

`x ** 2` with a literal whole exponent of 0 or more accepts every real `x`.

### Trigonometric and hyperbolic functions

| Function in `axiom.numpy` | Defined for |
|---|---|
| `sin`, `cos`, `sinc`, `arctan`, `deg2rad`, `rad2deg` | |
| `sinh`, `cosh`, `tanh`, `arcsinh` | |
| `tan(x)` | `cos(x) != 0` |
| `arcsin`, `arccos` | `-1 <= x <= 1` |
| `arccosh(x)` | `x >= 1` |
| `arctanh(x)` | `-1 < x < 1` |

### `axiom.scipy.special`

| Function | Defined for |
|---|---|
| `expit`, `cosm1` | |
| `logit(x)` | `0 < x < 1` |
| `entr(x)` | `x >= 0` |
| `xlogy(x, y)` | `x == 0` or `y > 0` |
| `xlog1py(x, y)` | `x == 0` or `y > -1` |
| `rel_entr(x, y)`, `kl_div(x, y)` | `x > 0` and `y > 0`, or `x == 0` and `y >= 0` |
| `boxcox(x, lmbda)` | `x > 0` |
| `boxcox1p(x, lmbda)` | `x > -1` |
| `logsumexp` | see [reductions](#reductions) |

### `axiom.scipy.stats`

`norm`, `cauchy`, `laplace`, `logistic`, `gumbel_l` and `gumbel_r` each have
`pdf(x, loc=0, scale=1)` and `logpdf`, defined for `scale > 0`.

### `axiom.nn`

| Function | Defined for |
|---|---|
| `relu`, `relu6`, `leaky_relu`, `elu`, `silu`, `swish`, `mish`, `identity` | |
| `sigmoid`, `log_sigmoid`, `softplus`, `soft_sign` | |
| `hard_sigmoid`, `hard_silu`, `hard_swish`, `hard_tanh` | |
| `gelu` (JAX's default, the `tanh` approximation) | |
| `celu(x, alpha)` | `alpha != 0` |
| `squareplus(x, b)` | `x * x + b >= 0` |
| `log1mexp(x)` | `x > 0` |
| `softmax`, `log_softmax`, `standardize`, `logsumexp`, `logmeanexp` | see [reductions](#reductions) |

### `axiom.lax`

These are the functions above under the names of `jax.lax`: `abs`, `acos`,
`acosh`, `asin`, `asinh`, `atan`, `atanh`, `cbrt`, `ceil`, `cos`, `cosh`, `exp`,
`exp2`, `expm1`, `floor`, `log`, `log1p`, `logistic`, `max`, `min`, `neg`, `pow`,
`rem`, `sign`, `sin`, `sinh`, `sqrt`, `square`, `tan` and `tanh`. It also has:

| Function | Defined for |
|---|---|
| `clamp(lo, x, hi)`, `round(x)` (halves away from zero) | |
| `rsqrt(x)` | `x > 0` |
| `integer_pow(x, n)` with a literal `n` | `x != 0` if `n < 0` |
| `cond`, `fori_loop`, `scan`, `while_loop` | see [one branch](programs.md#evaluate-one-branch) and [loops](loops.md) |

## Reductions

| Function | Arguments | Defined for |
|---|---|---|
| `anp.sum`, `size`, `prod`, `cumsum`, `cumprod`, `count_nonzero` | an array, `axis` | |
| `anp.max`, `min`, `amax`, `amin`, `ptp`, `mean` | an array, `axis` | at least one entry |
| `special.logsumexp`, `nn.logsumexp` | an array, `axis` | at least one entry |
| `anp.dot(x, y)`, `norm(x)` | vectors | |
| `anp.var`, `std` | a vector | at least one entry |
| `nn.softmax`, `log_softmax`, `standardize`, `logmeanexp` | a vector | at least one entry |

For a vector of any length, `anp.size(x) > 0` says that there is at least one entry.

## Complex numbers

| Function | Arguments |
|---|---|
| `anp.conj`, `real`, `imag`, also `z.conj()`, `z.real`, `z.imag` | a number or an array |
| `anp.vdot(x, y)` | vectors; conjugates `x`, while `x @ y` and `dot` do not |

`abs`, `where`, `sum`, `prod`, `mean`, `cumsum`, `cumprod` and `square` also take
complex numbers. Other functions take real ones. See
[use complex numbers](programs.md#use-complex-numbers).

## Rows

`ax.vmap(f, in_axes=0)` applies a function of one row to
[every row](programs.md#apply-a-function-to-every-row).

## Conditions

`anp.all`, `any`, `logical_and`, `logical_or`, `logical_not`, `logical_xor`,
`isclose` and `allclose`. See [conditions on every entry](programs.md#put-conditions-on-every-entry).

## Arrays

- **Identity matrix:** `anp.eye(n)`, where `n` is the length of an array.
- **Any size:** `anp.zeros_like`, `ones_like`, `full_like`. Entries are read and
  replaced as [`x[i]` and `x.at[i].set(v)`](programs.md#read-and-replace-entries).
- **[Fixed size only](programs.md#rearrange-fixed-size-arrays):** `anp.reshape`,
  `ravel`, `concatenate`, `stack`, `hstack`, `vstack`, `flip`, `fliplr`, `flipud`,
  `roll`, `rot90`, `swapaxes`, `moveaxis`, `expand_dims`, `squeeze`, `repeat`,
  `tile`, `pad`, `diag`, `diagonal`, `tril`, `triu`, `trace`, `outer`, `kron`,
  `diff`, `ediff1d`, `trapezoid`, `convolve`, `correlate`.

## Fourier transforms

`anp.fft.fft(x)` and `anp.fft.ifft(y)` transform a vector or each row of a matrix, with
named sizes. `axis=0` transforms each column. The result is
[complex](programs.md#use-complex-numbers) and has the same shape.

```text
fft:   y[k] = sum over j of x[j] * exp(-2 pi i j k / n)
ifft:  x[j] = sum over k of y[k] * exp(+2 pi i j k / n) / n
```

Lean proves claims from these sums, for every length:

- `fft` and `ifft` undo each other and are linear, so claims about
  [solvers](loops.md#prove-a-loop-that-stops-on-a-condition) can contain them.
- The filter `ifft(w * fft(x))` can be undone if no weight is zero.
- The filter `ifft(w * fft(x)).real` of real data is symmetric for real `w` and positive
  semidefinite for `w >= 0`. Its transpose has the weights `conj(w)`.
- `sum(abs(fft(x)) ** 2) == n * sum(abs(x) ** 2)`, and `fft(x)[0] == sum(x)` if `n > 0`.

```python
import axiom as ax
import axiom.numpy as anp


@ax.verified(
    requires=lambda x, y, w, tau, rate: anp.all(w >= 0),
    ensures=lambda x, y, w, tau, rate, out: (
        out[0] == x,
        out[1] == out[2],
        out[3] >= 0,
    ),
)
def filters(
    x: ax.Vector["n"],
    y: ax.Vector["n"],
    w: ax.Vector["n"],
    tau: ax.Real,
    rate: ax.Vector["n"],
):
    response = 1 / (1 + 1j * rate * tau)
    slow = anp.fft.ifft(response * anp.fft.fft(x))
    undone = anp.fft.ifft(anp.fft.fft(slow) / response).real
    of_x = anp.fft.ifft(w * anp.fft.fft(x)).real
    of_y = anp.fft.ifft(w * anp.fft.fft(y)).real
    return undone, y @ of_x, of_y @ x, x @ of_x


print(ax.verify(filters).status)  # PROVED
```

- Entries `k` and `n - k` of the transform of real data are conjugates. A filter keeps
  real data real if entries `k` and `n - k` of its weights are conjugates as well.
  Otherwise `.real` changes the result, and dividing by the weights no longer undoes the
  filter: take the real part last, as above.
- That the FFT of JAX computes these sums is assumed, as for `sin` and `@`. In `float32`
  it spreads rounding errors over all entries.
- `fft` and `ifft` of an empty array are empty; NumPy raises an error.
- The argument `n` of `fft`, `ifft` and `rfft`, other values of `norm` than the default, other
  transforms such as `fft2`, and arrays of fixed size are not supported.

### Transforms of real data

`anp.fft.rfft(x)` has the entries `k = 0` to `n // 2` of `fft(x)`, for a real `x`. The
others are their conjugates. `anp.fft.irfft(y, n)` goes back to `n` real numbers.

Weights per frequency have the size [`n // 2 + 1`](programs.md#use-a-size-computed-from-another):

```python
import axiom as ax
import axiom.numpy as anp


@ax.verified(
    requires=lambda x, w: anp.all(w > 0),
    ensures=lambda x, w, out: (out[0] == x, out[1] >= 0),
)
def real_filter(x: ax.Vector["n"], w: ax.Vector["n // 2 + 1"]):
    n = x.shape[-1]
    y = anp.fft.irfft(w * anp.fft.rfft(x), n)
    return anp.fft.irfft(anp.fft.rfft(y) / w, n), x @ y


print(ax.verify(real_filter).status)  # PROVED
```

- `irfft` needs `n`, because arrays of 4 and of 5 entries both have 3 frequencies. Write
  the length of an array, such as `x.shape[-1]`.
- `irfft(rfft(x), n) == x` for every length.
- The filter `irfft(w * rfft(x), n)` is symmetric for real `w` and positive semidefinite
  for `w >= 0`. Its transpose has the weights `conj(w)`.
- `irfft` ignores the imaginary part of `y[0]` and, for an even `n`, of `y[-1]`. So
  `rfft(irfft(y, n)) == y` needs `n > 0` and real numbers there.
- For the same reason, dividing by complex weights undoes a filter only if `w[0]` and, for
  an even `n`, `w[-1]` are real. For every `n`, require that no weight is zero and that
  both are real: `anp.all(w != 0) & (w[0].imag == 0) & (w[-1].imag == 0)`. A time constant
  `w = 1 / (1 + 1j * rate * tau)` is in general not real at the last frequency. Use `fft`
  for it, and take the real part last.
- For an empty `x`, `rfft(x)` is one zero. NumPy raises an error.

### One matrix per frequency

A filter can also mix several series, with
[a different matrix](programs.md#use-a-different-matrix-for-every-row) for each frequency.
`rfft(x)` has a row per series, and `.T` makes it a row per frequency:

```python
import axiom as ax
import axiom.numpy as anp


@ax.verified(ensures=lambda U, x, out: out >= 0)
def power(U: ax.ComplexMatrix["n // 2 + 1", "d", "m"], x: ax.Matrix["d", "n"]):
    y = anp.fft.rfft(x).T
    y = ax.vmap(lambda M, r: M @ (M.T.conj() @ r))(U, y)
    return anp.sum(x * anp.fft.irfft(y.T, x.shape[-1]))


print(ax.verify(power).status)  # PROVED
```

- The transpose of a filter applies the conjugate transpose of each matrix. The filter above
  applies `M @ M.T.conj()`, which is its own conjugate transpose.
- The same holds for `fft` and `ifft(...).real`, and for a real matrix in place of the
  transform.
- A filter with the inverse of every matrix undoes a filter, given
  [that condition](programs.md#put-conditions-on-matrices). With `rfft` and `irfft` Axiom
  proves this for real matrices, not for complex ones: it is false in general, since `irfft`
  ignores imaginary parts at the first and, for an even `n`, the last frequency. With `fft`
  and `ifft` of complex data it holds for all matrices, and Axiom proves it.

## Linear algebra

`@` and `.T` work on all matrices. Inverses and solves are available for
[symbolic linear operators](operators.md) only, as `ax.inv` and `ax.solve`.
Eigenvalues, decompositions and random numbers are not available.
