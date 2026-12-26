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

## What can Axiom check?

Axiom also proves claims about arrays of every length and about loops. This loop
updates a mean one entry at a time:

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


print(ax.verify(running_mean).status)  # PROVED
```

Without `requires=nonempty` the answer is `UNKNOWN`, because the mean of an empty
array does not exist.

| Axiom can | Axiom cannot |
|---|---|
| Prove that two formulas agree for all real inputs and all array sizes | Prove that rounding errors are small. It measures them on your inputs. |
| Read arithmetic, about 100 [functions of NumPy, JAX and SciPy](docs/functions.md), array updates and the loops of `jax.lax` | Read any Python: no `if`, `for`, classes or calls to other libraries |
| Prove claims about [matrices, inverses and solves](docs/operators.md) of any dimension | Compute eigenvalues or random numbers, or use complex numbers |
| Compile the proved program [with JAX](docs/jax.md) | Prove that JAX or your hardware runs it correctly |

A proof covers the program as Axiom read it. That reading is trusted, not proved.

## Where to go next

- **Checking your own code?** Follow the [guide](LIBRARY.md), then see [what Axiom can read](docs/programs.md).
- **Stuck on `UNKNOWN` or `UNSUPPORTED`?** See [when a check does not pass](docs/troubleshooting.md).
- **Inventing a new algorithm?** See how Axiom [finds a counterexample](EXAMPLES.md#investigate-a-new-algorithm) when two steps interfere with each other.
- **Working with scientific data?** Explore [least squares](EXAMPLES.md#verify-a-generalized-least-squares-mapmaker) or [plan a pilot](docs/index.md#test-axiom-on-a-research-project).
- **Already using Lean?** [Bring your own theorems](docs/lean-libraries.md).

Everything else is in the [documentation index](docs/index.md).

Axiom is a **research prototype**. Use it alongside your existing tests and review
the assumptions behind each proof.
