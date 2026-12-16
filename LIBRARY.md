# Axiom for Python

Axiom checks mathematical Python programs against separately written specifications.
It supports exact rational certificates, numerical comparisons and formal checks
with Lean. Python 3.11 or later is required.

## Install from a checkout

From the repository root, choose one command in your target environment.

```sh
python -m pip install .                # Core with SymPy
python -m pip install '.[numerics]'    # Core with SymPy and NumPy
```

For use in another project with uv, run `uv add /path/to/axiom` there.
The distribution is named `axiom-prototype` and the import is `axiom`.
The companion package, examples and demo CLI are separate. The core has no
dependency on them. Nothing is downloaded by Axiom at import time.

## Try the core

```python
import axiom as ax
import sympy as sp

A = sp.Matrix([[1, 0], [0, 1], [1, 1]])
certificate = ax.certify_injectivity(A)
assert certificate["kind"] == "left_inverse"
assert ax.check_certificate(A, certificate)
```

## Compare an implementation with its specification

Save this example as a Python file so Axiom can inspect the source.

```python
import axiom as ax

@ax.spec
def objective(x: ax.Real):
    return (x - 1)**2

@ax.implements(objective)
def expanded(x):
    return x*x - 2*x + 1

print(ax.check_numerics(expanded, 1.5).status)  # PASSED, requires NumPy
print(ax.verify(expanded).status)               # PROVED, requires Lean
```

The formal check covers every real input under the specified assumptions.
The numerical check compares one concrete execution with an exact rational
evaluation of the reference. A mathematical proof gives no floating-point
error guarantee. The source translator and Python dependency tracking are trusted.

## Lean setup

Formal verification uses a trusted Lake project with mathlib. To use the pinned
project shipped in the source repository, install elan, then run these commands
in the repository root. The wheel itself contains Python code only.

```sh
export PATH="$HOME/.elan/bin:$PATH"
MATHLIB_NO_CACHE_ON_UPDATE=1 lake update
lake exe cache get Mathlib.LinearAlgebra.Matrix.PosDef Mathlib.Data.Matrix.ColumnRowPartitioned
export AXIOM_LEAN_PROJECT="$PWD"
```

Keep `AXIOM_LEAN_PROJECT` set to that absolute directory in the process running
the installed library. Editable installations default to their own checkout.
Only select a trusted project, since Lake can execute its configuration.

## Public API

| Task | Names under `axiom` |
|---|---|
| Specify real programs | `spec`, `implements`, `Real`, `Vector`, `Matrix`, `SymmetricMatrix`, `sum` |
| Verify and reuse proofs | `verify`, `Session`, `Report`, `PipelineReport` |
| Write predicate contracts | `Int`, `contract`, `verified`, `Component`, `equal`, `invertible` |
| Build linear expressions | `Space`, `LinearOperator`, `trace`, `identity`, `zero`, `columns`, `inv`, `solve` |
| Evaluate and check exact certificates | `evaluate`, `certify_injectivity`, `check_certificate` |
| Check numerical behavior | `check_numerics`, `audit`, `NumericalReport`, `Audit` |

## Develop and build

From the repository root, `uv sync` installs the editable core alone.
To include numerical checks, run the following commands.

```sh
uv sync --extra numerics
uv run --extra numerics python -m unittest discover -s tests
uv build
```

The build writes a source archive and wheel under `dist/`. Set
`AXIOM_LEAN=1` when running the tests to include optional Lean checks.
