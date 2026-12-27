# Prove loops

Python's `for` and `while` are not read. Use the loops of `jax.lax`, which also run
under `ax.jit`.

| You want to | Use | Axiom proves it by itself when |
|---|---|---|
| Update a value for each entry | [`lax.fori_loop`, `lax.scan`](#prove-a-loop) | each step adds a term or multiplies by a factor |
| Build an array | [`s.at[i].set(v)` in a loop](#fill-an-array-in-a-loop) | each step replaces entry, row or column `i`, or adds an array |
| Stop on a condition | [`lax.while_loop`](#prove-a-loop-that-stops-on-a-condition) | rarely: state an invariant |

For other loops, say with `invariant=` what holds before each step. Lean proves the
invariant too, so a wrong one never makes a false claim pass.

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
- In source programs a body is a lambda or a function defined inside the program. It can
  [call other local functions](programs.md#define-a-function-inside-a-program).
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

A loop can also pass its state through a matrix. The next one has a
[claim about its results](programs.md#prove-a-claim-about-the-result) instead of a
reference. It is gradient descent for
`A @ x = b` with a step size per iteration. The invariant says that `r`, which is
updated in place, is still the residual:

```python
def true_residual(A, b, steps, result):
    x, r = result
    return r == b - A @ x


@ax.verified(ensures=true_residual)
def descend(A: ax.Matrix["n", "n"], b: ax.Vector["n"], steps: ax.Vector["k"]):
    def body(i, state):
        x, r = state
        return x + steps[i] * r, r - steps[i] * (A @ r)

    x, r = lax.fori_loop(0, steps.shape[0], body, (anp.zeros_like(b), b))
    return x, r


def before_each_step(i, state, A, b, steps):
    x, r = state
    return r == b - A @ x


print(ax.verify(descend, invariant=before_each_step).status)  # PROVED
```

This says nothing about convergence. In floating point the two drift apart, and `r` can
be much smaller than `b - A @ x`. Compute `b - A @ x` at the end if you report it. To run
it, `A` can also be [a function](jax.md#run-with-a-function-in-place-of-a-matrix) that
applies the matrix.

- Computed indices such as `s[i - 1]` are rejected. Carry the previous value as a
  scalar, as `total` above.
- Updates at two loop indices, `A.at[i, j]`, run but have no proof yet. Fill whole rows
  instead.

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


print(ax.verify(halve, decreases=lambda s, c: 2 * s).status)  # PROVED
```

Returning 1 where a condition holds, as here, proves a property of the result
instead of its value. Newton's method for a square root can be proved to end
within a tolerance this way.

### Stop at a tolerance

A solver repeats until its residual is small or the steps run out. `ensures` can say
exactly that about the [result](programs.md#prove-a-claim-about-the-result):

```python
import axiom.numpy as anp


def solved(A, b, tol, limit, result):
    x, steps = result
    return (steps >= limit) | (anp.sum((b - A @ x) ** 2) <= tol)


@ax.verified(ensures=solved)
def solve(A: ax.Matrix["n", "n"], b: ax.Vector["n"], tol: ax.Real, limit: ax.Real):
    def running(state):
        i, x, r = state
        return (i < limit) & (r @ r > tol)

    def step(state):
        i, x, r = state
        return i + 1, x + 0.1 * r, r - 0.1 * (A @ r)

    i, x, r = lax.while_loop(running, step, (0, anp.zeros_like(b), b))
    return x, i


def residual(state, A, b, tol, limit):
    i, x, r = state
    return r == b - A @ x


print(ax.verify(solve, invariant=residual).status)  # PROVED
```

The loop only tests `r`, which it updates in place. The invariant is what makes the
claim about `b - A @ x`. In real numbers the step limit makes the loop
stop for every matrix.

The claim does not say that the solver converges: it can run out of steps, so look at
`steps`. In floating point `r` drifts from `b - A @ x`, so compute that at the end if the
tolerance matters. The [conjugate gradient example](../examples/matrix_free.py) works the
same way.

### Solve many systems at once

The state can be a matrix with one system in each row. Here each row of `B` has its own
weights in `W`, applied after a transform `F`:

```python
def fitted(F, W, B, tol, limit, result):
    X, steps = result
    return (steps >= limit) | (anp.sum((B - ((X @ F.T) * W) @ F) ** 2) <= tol)


@ax.verified(ensures=fitted)
def fit(
    F: ax.Matrix["f", "t"],
    W: ax.Matrix["d", "f"],
    B: ax.Matrix["d", "t"],
    tol: ax.Real,
    limit: ax.Real,
):
    def running(state):
        i, X, R = state
        return (i < limit) & (anp.sum(R**2) > tol)

    def step(state):
        i, X, R = state
        return i + 1, X + 0.1 * R, R - 0.1 * (((R @ F.T) * W) @ F)

    i, X, R = lax.while_loop(running, step, (0, anp.zeros_like(B), B))
    return X, i


def remaining(state, F, W, B, tol, limit):
    i, X, R = state
    return R == B - ((X @ F.T) * W) @ F


print(ax.verify(fit, invariant=remaining).status)  # PROVED
```

The loop stops when the squared residuals of all rows together are small.

### Rules for these loops

- With several loops, `invariant=` takes a tuple with one entry per loop of either
  kind and `decreases=` one entry per `while_loop`, in order.
- Lean proves both hints. A wrong one makes the result `UNKNOWN`. If the condition
  suggests no quantity and you state none, verification asks for `decreases=`.
- The state is a real scalar, an array with named sizes or a tuple of them. Entries
  such as `x[s]` cannot be read, since a state is not an index known to be in range.
- A `while_loop` inside another loop is read and run, but Axiom has no way yet to
  prove that it stops.
- The proof is about real numbers. In floating point a loop can take more steps,
  or never stop, for example when `s + d` rounds back to `s`. A count in float32 stops
  growing at 2**24, so keep step limits below that.
