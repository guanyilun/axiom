# Audit the code that will run

An exact proof and a numerical audit answer different questions. A proof
about real numbers can pass while a floating-point kernel loses the entire
signal. Test the implementation, precision, and device that matter to the
project. Use a separate reference whenever possible.

## 1. Choose the reference and inputs

Write down the quantity being checked, its units, the expected scale, and
how much error the downstream analysis can tolerate. Decide on tolerances
before comparing candidate implementations. If no tolerance has been
established, report measured errors and leave acceptance open.

| Path | What the audit compares |
|---|---|
| `ax.check_numerics(fn, *args)` | One Python execution of a supported `@ax.implements` function against its exact reference. No Lean required. |
| `ax.audit(fn, cases)` | A formal check and concrete Python comparisons against the specification. |
| `kernel.audit(cases)` on a source-backed implementation | Synchronized JAX results against the exact reference for the supplied values. |
| `kernel.audit(cases)` on a symbolic operator implementation | Compiled output against the exact operator expression. This comparison alone cannot detect a shared modeling mistake. |
| A third-party routine outside Axiom | Call that routine explicitly and compare with a separate model. The [projection pilot](projection-pilot.md#6-compare-with-the-actual-implementation) demonstrates this. |

Select small deterministic inputs for exact calculations. Include a
hand-computed case, typical scales, cancellation, zeros, extreme but valid
weights, and near-singular systems if allowed. Include a deliberately
invalid case in a separate domain check. A singular solve outside the
domain should not count as a passing accuracy test.

For maps and time streams, keep a larger independent validation set with
representative masks, coverage gaps and noise levels. Exact checks may
materialize dense matrices. Avoid treating a tiny exact grid as evidence
about memory use or runtime at full scale.

## 2. See how a proof and an audit can disagree

After the [Python setup](setup.md), run the following in a Python session
from the Axiom root. Importing the definitions from an actual source file
lets Axiom inspect them.

```python
import axiom as ax
from examples.first_check import expanded, subtract_first

cases = [(4.0, 3.0), (100_000_001.0, 100_000_000.0)]
failure = ax.check_numerics(expanded, *cases[1], rtol=0, atol=0)
print(failure.status, failure.expected, failure.computed)
```

Expect `FAILED 1 0.0`. Both input differences are exactly one. The expanded
formula loses that difference when it combines rounded products. The example
uses zero tolerances because the expected answer is exactly representable
and the goal is to expose any loss. Real analyses need their own limits.

Continue in the same Python session with Lean configured.

```python
for implementation in (expanded, subtract_first):
    audit = ax.audit(implementation, cases, rtol=0, atol=0)
    print(implementation.__name__, audit.formal.status,
          audit.numerical.status, audit.checked)
```

The Python audit should produce these results.

```text
expanded PROVED FAILED 2
subtract_first PROVED PASSED 2
```

`audit.checked` includes the first failing case. Audits stop at the first
non-passing result. Run further cases individually if you need a complete
failure inventory. Preserve the inputs, index, expected value, computed
value and error when available.

## 3. Check a compiled kernel

Install the JAX extra. For this example set the precision and device before
starting Python. Select the actual target device for a deployment evaluation.

```sh
export JAX_ENABLE_X64=1
export JAX_PLATFORMS=cpu
```

Run the check in a fresh Python session.

```python
import axiom as ax
from examples.first_check import subtract_first

cases = [(4.0, 3.0), (100_000_001.0, 100_000_000.0)]
kernel = ax.jit(subtract_first, verify=True, dtype="float64")
audit = kernel.audit(cases, rtol=0, atol=0)
print(audit.formal.status, audit.numerical.status, audit.checked)
print(audit.executions)
if audit.rewrite is not None:
    print(audit.rewrite.status)
```

Expect `PROVED PASSED 2` for this example. Inspect the recorded device,
version, shapes, dtype and x64 setting. `verify=True` requires a successful
proof before constructing the kernel. Ordinary kernel calls do not prove
the input assumptions at runtime. Validate them at the application boundary.

Axiom compares against exact arithmetic on the supplied numbers. If the
source data has already been rounded to float32, converting it to float64
cannot recover the lost information. To study conversion error, supply
the original higher-precision inputs to the audit.

## 4. Decide whether results are usable

Axiom accepts an element when the absolute error is at most
`atol + rtol * abs(expected)`. Near zero, choose an absolute tolerance
in the quantity's units. Near a large background, check the scientifically
relevant residual as well. For example, a small relative map error might
hide a missing low-amplitude mode.

- **`PASSED`** covers the reported cases and execution settings. Check the
  case count, formal status, and any rewrite proof independently.
- **`FAILED`** calls for replay on the same inputs and a comparison across
  Python, the compiled kernel, and the exact reference. Preserve the failing
  case before experimenting with formulas or precision.
- **`OUT_OF_DOMAIN`** means the audit did not establish accuracy on that
  input. Investigate whether the production caller can produce it.
- **An exception** can indicate invalid shape, nonfinite input, an unsupported
  dtype or a setup problem. Record it separately from mathematical failure.

For optimization, keep the original implementation in the comparison.
Use [`ax.optimize`](../LIBRARY.md#select-a-measured-implementation) for
supported candidates. A missing selected kernel means no candidate was
selected. Report the workload and synchronized timing method. Validate
the winner on held-out inputs. Further transformations such as
`jax.grad` or `jax.vmap` need their own checks. See the
[kernel guarantees](../EXAMPLES.md#what-a-kernel-guarantees).
