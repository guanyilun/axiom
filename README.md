# Axiom

Axiom helps you check the math in your Python code. You can test a calculation
on specific numbers, prove that two formulas agree for every allowed input,
or look for an example that breaks a claim.

**What could go wrong with squaring the difference between two numbers?**

Take `x = 100_000_001.0` and `y = 100_000_000.0`. Their difference is 1,
so the square should also be 1. Here’s what Python gives you when it
stores these numbers as floats.

| Formula | Result |
|---|---:|
| `(x - y) ** 2` | `1.0` |
| `x * x - 2 * x * y + y * y` | `0.0` |

Both formulas are correct on paper. With floating-point numbers, the large
products in the second formula get rounded before they cancel out. That
rounding wipes out the answer.

## Try it in Python

You’ll need Git and Python 3.11 or later. Run these commands in a terminal
on macOS or Linux. This installs Axiom and NumPy in a virtual environment.
You can leave Lean and JAX for later.

```sh
git clone https://github.com/guanyilun/axiom.git
cd axiom
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[numerics]'
python -m examples.first_check
```

On Windows, create the environment with `py -m venv .venv` and activate it in
PowerShell with `.venv\Scripts\Activate.ps1`. If you already use uv, run
`uv run --extra numerics python -m examples.first_check` from the checkout.

You should see the failure and the fix side by side.

```text
expanded 0.0 FAILED
subtract_first 1.0 PASSED
```

## How does Axiom know the right answer?

Open [the example](examples/first_check.py). First, write down what you
want to calculate. `@ax.spec` marks this function as the reference.

```python
import axiom as ax

@ax.spec
def squared_difference(x: ax.Real, y: ax.Real):
    return (x - y) ** 2
```

Then use `@ax.implements` to tell Axiom which code to compare with that
reference. Axiom evaluates the reference using exact arithmetic and runs
your implementation with the numbers you supplied.

```python
@ax.implements(squared_difference)
def expanded(x, y):
    return x * x - 2 * x * y + y * y
```

Try changing the inputs in the example file to `4.0` and `3.0`, then run it
again. Both formulas pass. That’s why the choice of test cases matters.

## What can a proof tell me?

[Lean](LIBRARY.md#lean-setup) is a tool that checks mathematical proofs.
Once you’ve installed it and prepared the project, run this from the
repository root in your Python environment.

```sh
python -c "import axiom as ax; from examples.first_check import expanded; print(ax.verify(expanded).status)"
```

You should see **`PROVED`**. Lean checked that the formulas agree for all
real numbers in exact arithmetic. The earlier **`FAILED`** tells you that
rounding changed the answer on a particular input. For this calculation,
subtract first.

## Where to go next

- **Checking your own code?** Start with the [Python guide](LIBRARY.md#compare-an-implementation-with-its-specification).
- **Inventing a new algorithm?** See how Axiom [finds a counterexample](EXAMPLES.md#investigate-a-new-algorithm) when two steps interfere with each other.
- **Working with scientific data?** Explore [least squares](EXAMPLES.md#verify-a-generalized-least-squares-mapmaker) or [faster calculations with JAX](EXAMPLES.md#compile-verified-programs-with-jax).
- **Already using Lean?** [Bring your own theorems](LIBRARY.md#use-an-external-lean-library).

Axiom is a **research prototype**. It supports a [subset of Python](LIBRARY.md#capture-a-program).
Use it alongside your existing tests and review the assumptions behind each
proof. See the [examples guide](EXAMPLES.md), [API reference](LIBRARY.md#public-api)
and [roadmap](MEMORY.md) for more.

## Scientific verification

[Verify the first moment of a captured estimator](LIBRARY.md#transfer-a-first-moment-to-a-captured-estimator) and [export its proof evidence](LIBRARY.md#inspect-and-export-verification-evidence). The [unbiasedness example](examples/unbiased.py) checks weighted least squares with correlated, mean-zero noise.
