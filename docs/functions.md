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

## Rows

`ax.vmap(f, in_axes=0)` applies a function of one row to
[every row](programs.md#apply-a-function-to-every-row).

## Conditions

`anp.all`, `any`, `logical_and`, `logical_or`, `logical_not`, `logical_xor`,
`isclose` and `allclose`. See [conditions on every entry](programs.md#put-conditions-on-every-entry).

## Arrays

- **Any size:** `anp.zeros_like`, `ones_like`, `full_like`. Entries are read and
  replaced as [`x[i]` and `x.at[i].set(v)`](programs.md#read-and-replace-entries).
- **[Fixed size only](programs.md#rearrange-fixed-size-arrays):** `anp.reshape`,
  `ravel`, `concatenate`, `stack`, `hstack`, `vstack`, `flip`, `fliplr`, `flipud`,
  `roll`, `rot90`, `swapaxes`, `moveaxis`, `expand_dims`, `squeeze`, `repeat`,
  `tile`, `pad`, `diag`, `diagonal`, `tril`, `triu`, `trace`, `outer`, `kron`,
  `diff`, `ediff1d`, `trapezoid`, `convolve`, `correlate`.

## Fourier transforms

`ax.hartley(x)` is the discrete Hartley transform of a vector, or of each row of a
matrix, for named sizes:

```text
y[k] = sum over j of x[j] * (cos(2 pi j k / n) + sin(2 pi j k / n)) / sqrt(n)
```

It is the real part of `fft(x)` minus the imaginary part, over `sqrt(n)`, so it holds what
the Fourier transform of real data holds, without complex numbers. It runs as an FFT.

Lean proves that it is linear, symmetric and its own inverse, for every length. A filter
multiplies by weights between two transforms:

```python
import axiom as ax
import axiom.numpy as anp


@ax.verified(
    requires=lambda x, y, w: anp.all(w > 0),
    ensures=lambda x, y, w, out: (out[0] == out[1], out[2] >= 0, out[3] == x),
)
def filters(x: ax.Vector["n"], y: ax.Vector["n"], w: ax.Vector["n"]):
    smooth = ax.hartley(w * ax.hartley(x))
    other = ax.hartley(w * ax.hartley(y))
    undone = ax.hartley(ax.hartley(smooth) / w)
    return y @ smooth, other @ x, x @ smooth, undone


print(ax.verify(filters).status)  # PROVED
```

Entries `k` and `n - k` belong to the same frequency. Give them the same weight if the
filter should treat all positions alike.

The proof is about the formula. That the FFT of JAX computes it is assumed, as for `sin`
and `@`. In float32 it differs from the formula by rounding errors that are spread over all
entries.

## Linear algebra

`@` and `.T` work on all matrices. Inverses and solves are available for
[symbolic linear operators](operators.md) only, as `ax.inv` and `ax.solve`.
Eigenvalues, decompositions, complex numbers and random numbers are not available.
