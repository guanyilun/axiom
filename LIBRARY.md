# Axiom guide

Axiom compares a Python function with the formula it should compute. It can prove
that they agree for all real inputs, find an input where they differ, and measure
the rounding error on inputs you choose. It needs Python 3.11 or later.

1. [Install](#install-from-a-checkout) Axiom and [set up Lean](#lean-setup).
2. [Compare an implementation](#compare-an-implementation-with-its-specification) with its reference.
3. [Read the result](#read-a-result).

Then go to the page for your task:

| Task | Page |
|---|---|
| Write functions Axiom can read | [Programs](docs/programs.md), [functions](docs/functions.md), [loops](docs/loops.md) |
| Find out why a check did not pass | [Troubleshooting](docs/troubleshooting.md) |
| Measure rounding errors | [Numerical audits](docs/numerical-audits.md) |
| Test code that Axiom cannot read | [Outside code](docs/outside-code.md) |
| Run a proved program fast | [JAX](docs/jax.md) |
| Prove a property, or trace a function | [Captured programs](docs/captured-programs.md) |
| Reason about matrices of any dimension, inverses and solves | [Linear operators](docs/operators.md) |
| Search for counterexamples and conditions | [Discovery](docs/discovery.md) |
| Rewrite programs with proved equalities | [Rewrites](docs/rewrites.md) |
| Add lemmas for your field | [Packages](docs/packages.md) |
| Use theorems from mathlib or your own library | [Lean libraries](docs/lean-libraries.md) |
| Save a proof so that others can check it | [Evidence](docs/evidence.md) |

## Install from a checkout

From the repository root, choose one command in your target environment.

```sh
python -m pip install .                # Core with SymPy
python -m pip install '.[numerics]'    # Core with SymPy and NumPy
python -m pip install '.[jax]'         # Optional JAX execution and audits
```

For use in another project with uv, run `uv add /path/to/axiom` there.
The distribution is named `axiom-prototype` and the import is `axiom`.
The examples live in the source checkout. Run `python -m examples.NAME`
from its root with the installed environment active. Axiom downloads nothing at
import time.

## Lean setup

Formal verification uses a trusted Lake project with mathlib. To use the pinned
project shipped in the source repository, install elan, then run these commands
in the repository root, in an environment where `axiom` is installed (the last
line asks it which modules its `axiom.numpy` functions import). The wheel
includes the Lean matrix lemmas. The Lean toolchain and mathlib are installed
separately.

```sh
export PATH="$HOME/.elan/bin:$PATH"
MATHLIB_NO_CACHE_ON_UPDATE=1 lake update
lake exe cache get Mathlib.LinearAlgebra.Matrix.PosDef Mathlib.Data.Matrix.ColumnRowPartitioned \
  Mathlib.Tactic.FinCases Mathlib.Tactic.NormNum Mathlib.Tactic.Ring \
  Mathlib.Tactic.FieldSimp Mathlib.Tactic.Linarith \
  Mathlib.Data.Fintype.Basic Mathlib.Data.Fintype.Card \
  Mathlib.Algebra.BigOperators.Group.Finset.Basic Mathlib.Algebra.BigOperators.Ring.Finset \
  Mathlib.Algebra.BigOperators.Fin Mathlib.Algebra.BigOperators.Field \
  Mathlib.Algebra.Order.Archimedean.Real.Basic Mathlib.Tactic.CasesM \
  Mathlib.Tactic.Positivity.Finset Mathlib.Algebra.Order.BigOperators.Group.Finset \
  Mathlib.Order.ConditionallyCompleteLattice.Finset Mathlib.Order.Interval.Finset.Fin \
  Mathlib.Algebra.Order.Star.Real Mathlib.Tactic.LinearCombination Mathlib.Tactic.Module \
  Mathlib.Basic.Complex.BigOperators \
  Mathlib.RingTheory.RootsOfUnity.Complex \
  $(python -c 'from axiom import ops; print(*ops.all_imports())')
export AXIOM_LEAN_PROJECT="$PWD"
```

Keep `AXIOM_LEAN_PROJECT` set to that absolute directory in the process running
the installed library. Editable installations default to their own checkout.
Only select a trusted project, since Lake can execute its configuration.
The repository pins Lean and mathlib to v4.34.0. With the Python package
installed, run `python -m examples.template_removal` from the checkout
to exercise both theorem and witness checking. The `AXIOM_LEAN=1` flag
enables optional tests. Normal verification calls do not need that flag.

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

## Read a result

Start with `report.status`. For a discovery or refinement step, inspect
`finding.query` for the statement and `finding.report` for the evidence.

| Result | Meaning and next check |
|---|---|
| `PROVED` | Lean accepted the generated theorem. Read its preconditions and any added `finding.conditions` before applying it. |
| `REFUTED` from witness search | Lean checked a counterexample. Inspect `report.counterexample` and reproduce it with the exact evaluator. |
| `ASSUMED` | A pipeline step relies on a supplied contract. Inspect the corresponding assumption. |
| `CONDITIONAL` | The composition passed with outstanding dependencies. Check `report.steps` and, for operator pipelines, `report.external_laws`. |
| `UNKNOWN` | No conclusive result. Read `report.unsolved` and [find the goal that failed](docs/troubleshooting.md#unknown-find-the-goal-that-failed). A candidate counterexample here is unverified. |
| `UNSUPPORTED` | A translator or proposal checker rejected the input. Its diagnostic names the cause. See [what to write instead](docs/troubleshooting.md#unsupported-rewrite-the-line). |

`Contract.check` evaluates **one binding** in Python. Its `CHECKED` and
`REFUTED` results describe that instance. `OUTSIDE_PRECONDITION` means a
hypothesis failed and `UNDEFINED` indicates an unmet domain obligation.
Use `find_counterexample` to request a Lean certificate of a violation.

A proof can hold vacuously under inconsistent hypotheses. Discovery and
condition search require a concrete satisfying example before reporting a
proof. Direct `verify` calls do not establish satisfiability. The Python
translation and linkage remain trusted. Read [what a kernel guarantees](EXAMPLES.md#what-a-kernel-guarantees)
before applying a mathematical result to compiled code.

## Public API

| Task | Names under `axiom` |
|---|---|
| Identify the installed package | `__version__` |
| [Specify real programs](docs/programs.md) | `spec`, `implements`, `Real`, `Vector`, `Matrix`, `SymmetricMatrix`, `Complex`, `ComplexVector`, `ComplexMatrix`, `sum`, `vmap` |
| [Prove a claim about a result](docs/programs.md#prove-a-claim-about-the-result) | `verified` |
| [Capture and query a program](docs/operators.md#capture-a-program) | `capture`, `Program`, `Contract`, `Predicate`, `find_counterexample` |
| [Discover and refine properties](docs/discovery.md) | `discover`, `conjectures`, `refine`, `sufficient_conditions`, `Finding` |
| [Add lemmas for your field](docs/packages.md) | `Package`, `Lemma`, `Report.lemmas` |
| [Import and bind Lean theorems](docs/lean-libraries.md) | `LeanLibrary`, `LeanTheorem`, `LeanEnvironment`, `Report.environment` |
| [Declare external operator contracts](docs/operators.md#external-operator-contracts) | `primitive`, `ExternalLaw`, `Report.external_laws` |
| [Inspect expressions](docs/rewrites.md#interpret-an-expression-graph) | `Term`, `Sort`, `sort_of`, `walk`, `fold`, `substitute` |
| [Declare and apply local rules](docs/rewrites.md) | `theorem`, `register_rewrite`, `plan` |
| [Propose and check intermediate facts](docs/discovery.md#propose-intermediate-facts) | `Proof` |
| [Inspect contract goals](docs/operators.md#inspect-contract-goals) | `Obligation`, `Report.obligations`, `Report.unsolved` |
| [Verify and reuse proofs](docs/captured-programs.md) | `verify`, `Session`, `Report`, `PipelineReport` |
| [Write predicate contracts](EXAMPLES.md#predicate-contracts) | `Int`, `contract`, `verified`, `Component`, `equal`, `invertible`, `positive_definite`, `positive_semidefinite`, `positive_entries`, `injective` |
| [Build linear expressions](docs/operators.md) | `Expr`, `Space`, `LinearOperator`, `vector`, `scalar`, `trace`, `identity`, `zero`, `diagonal`, `columns`, `inv`, `solve` |
| [Evaluate and check exact certificates](docs/operators.md#certify-that-a-matrix-is-injective) | `evaluate`, `certify_injectivity`, `check_certificate` |
| [Select a measured implementation](docs/jax.md#select-a-measured-implementation) | `optimize`, `Optimization`, `Trial` |
| [Compile a mathematical program](docs/jax.md) | `jit`, `Kernel` |
| [State a theorem about a specification](docs/captured-programs.md#prove-a-property-before-choosing-an-implementation) | `Theorem` |
| [Prove and call helpers of captured programs](docs/captured-programs.md#compose-captured-programs) | `helper` |
| [Export evidence](docs/evidence.md) | `evidence`, `write_evidence` |
| [Check numerical behavior](docs/numerical-audits.md) | `check_numerics`, `audit`, `NumericalReport`, `Audit` |
| [Test code that Axiom cannot read](docs/outside-code.md) | `check_against`, `check_operator`, `Comparison`, `OperatorCheck` |

[Functions Axiom knows](docs/functions.md) lists `axiom.numpy`, `axiom.lax`, `axiom.nn`
and `axiom.scipy`. Other modules, such as `axiom.core` and `axiom.frontends`, are
internal and can change. [Architecture](docs/architecture.md) describes them.

## Develop and build

From the repository root, `uv sync` installs the editable core alone.
To include numerical checks, run the following commands.

```sh
uv sync --extra numerics
uv run --extra numerics python -m unittest discover -s tests
uv build
```

The build writes a source archive and wheel under `dist/`. To include
Lean and JAX checks after the [Lean setup](#lean-setup), run

```sh
AXIOM_LEAN=1 JAX_PLATFORMS=cpu uv run --extra jax python -m unittest discover -s tests
```

Without `AXIOM_LEAN`, the test runner skips the optional Lean checks.
For a focused check of external contracts, append `-p 'test_primitives.py'`
to the discovery command.
