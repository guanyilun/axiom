# Run verified programs with JAX

`ax.jit` compiles the program that was proved. The proof is about exact real
numbers. JAX's arithmetic and compiler are trusted, not proved, so
[audit the kernel](numerical-audits.md) on your data as well.

## JAX execution

```python
import axiom as ax


@ax.spec
def objective(x: ax.Real):
    return (x - 1) ** 2


@ax.implements(objective)
def expanded(x):
    return x * x - 2 * x + 1


kernel = ax.jit(expanded, verify=True)
print(kernel.proof.status)  # PROVED
print(float(kernel(1.5)))  # 0.25
print(kernel.audit([(1.5,)]).numerical.status)  # PASSED
```

This needs the `jax` extra. Without `verify=True` the kernel runs unproved. Pass
symbolic inputs when compiling operator programs. See the [JAX guide](../EXAMPLES.md#compile-verified-programs-with-jax)
for array reductions, mapmaking, precision and the limits of verification.

`kernel(*args)` returns the value and works with `jax.grad` and `jax.vmap`. Those
results are not proved. To prove a claim about a whole batch, use
[`ax.vmap`](programs.md#apply-a-function-to-every-row) in the function.
`kernel.checked(*args)` returns `(valid, value)`, with the validity flag
described in [Execute a scalar program with JAX](#execute-a-scalar-program-with-jax).
Both lower the program to the same [numerical instructions](architecture.md#numerical-execution)
for the input shapes and dtype, so a kernel performs exactly the operations
that the flag and the rounding analysis describe.

For linear operators, `optimize=True` enables reassociation of vector
applications and row or column scaling for products with `ax.diagonal(w)`.
Use `ax.positive_entries(w)` to require strictly positive weights.
`verify=True` checks both the original contract and a separate rewrite proof.
Inspect `kernel.plan.rules` and `kernel.rewrite_proof` or see the
[diagonal example](../examples/diagonal_mapmaker.py).

## Run with a function in place of a matrix

A program can use a matrix that is too large to store. Write it for a matrix and
prove it. Then call the kernel with a function that applies the matrix to a vector.
Nothing in the program changes:

```python
import axiom as ax
import axiom.numpy as anp
import jax.numpy as jnp
import numpy as np
from axiom import lax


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


def neighbors(v):
    return 4 * v - jnp.roll(v, 1) - jnp.roll(v, -1)


kernel = ax.jit(descend, verify=True, invariant=before_each_step)
b = np.ones(100_000, dtype=np.float32)
steps = np.full(20, 0.2, dtype=np.float32)
print(ax.check_operator(neighbors, b, symmetric=True, rtol=1e-5).status)  # PASSED
x, r = kernel(neighbors, b, steps)
print(float(jnp.max(jnp.abs(r - (b - neighbors(x))))) < 1e-5)  # True
```

The proof is about a matrix `A`, so it covers the function only if the function is
linear, and has whatever else `requires=` says about `A`. Axiom does not prove that.
[Test it](outside-code.md#test-an-operator-at-full-size) with `ax.check_operator`.

- The function takes and returns one vector. This works for a matrix that the program
  uses only in products, such as `A @ x`, `x @ A` or `A.T @ x`.
- JAX derives products with `A.T` from the function.
- Wrap code that JAX cannot trace, such as a compiled library, in
  `jax.pure_callback`. JAX cannot derive `A.T` or a gradient from such code. For a
  product with another matrix, `A @ B`, or `jax.vmap`, give `pure_callback` a
  `vmap_method`.
- JAX compiles the kernel again for a new function, as it does for new shapes. Define
  the function once, not in each call. If it uses arrays that change, or large ones,
  pass `jax.tree_util.Partial(function, arrays)`, where `function` takes the arrays
  first.
- The number of entries that the function takes must follow from the other inputs.

The [conjugate gradient example](../examples/matrix_free.py) runs this way with
1,000,000 unknowns. It stops when the residual is small or the steps run out.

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

The [weighted least-squares example](architecture.md#weighted-least-squares)
uses the same interfaces for vectors with shared symbolic length. Supply
`n` to `lower` to specialize the program for JAX.

## Select a measured implementation

`ax.optimize` runs bounded search with Lean and JAX. For example, compare
two formulas for a squared difference using [this example](../examples/optimize.py).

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
