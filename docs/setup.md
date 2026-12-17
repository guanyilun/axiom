# Prepare an isolated pilot

Use two paths. `AXIOM_SRC` is the Axiom checkout containing the guide and
examples. The project under test has its own repository, dependencies and
test commands. Axiom supports Python 3.11 and newer. These shell examples
use a POSIX shell and assume you start at the root of the Axiom checkout.

## Record the versions

```sh
export AXIOM_SRC="$(pwd -P)"
git rev-parse HEAD
git status --short
cat lean-toolchain
```

Record the same Git information in the target checkout. If reproducing
an older experiment, use a separate checkout at the recorded commit.
A package version can span several commits.

## Choose a Python environment

For a standalone smoke test, create a fresh virtual environment. Choose an
unused path for it. A project-specific pilot can instead use a disposable
copy of that project's environment so its actual routine is importable.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "${AXIOM_SRC}[numerics]"
python -m pip check
python -c "import axiom, sys; print(sys.executable, axiom.__version__, axiom.__file__)"
python -m examples.first_check
```

The numerical example intentionally prints `expanded 0.0 FAILED` and
`subtract_first 1.0 PASSED`. That pair is the expected result. An import
error or traceback needs investigation. The distribution is called
`axiom-prototype` and imports as `axiom`. Check the printed location
before debugging an apparent API mismatch.

| Need | Install or prepare |
|---|---|
| Exact evaluation, symbolic capture, Lean source export | `python -m pip install "$AXIOM_SRC"` |
| Python and NumPy comparisons | `python -m pip install "${AXIOM_SRC}[numerics]"` |
| JAX compilation and compiled audits | `python -m pip install "${AXIOM_SRC}[jax]"` |
| Proofs, checked witnesses or formal audits | A compatible Lean and mathlib project in addition to Python |

The examples are checkout files. Run `python -m examples.…` from
`$AXIOM_SRC`. In the target project import the installed package and your
own verification files. Reinstall after source changes if the installation
is non-editable. Keep the target project's pinned dependencies intact while
testing compatibility.

## Check Lean separately

Follow the [pinned Lean setup](../LIBRARY.md#lean-setup) once. Use a
trusted Lake project. From the Axiom root with the environment active,
check the selected project and the Python-to-Lean path.

```sh
export AXIOM_LEAN_PROJECT="$AXIOM_SRC"
(cd "$AXIOM_LEAN_PROJECT" && lake env lean --version)
python -c "import axiom as ax; from examples.first_check import expanded; print(ax.verify(expanded).status)"
```

The proof should print `PROVED`. Set the absolute project path again in
each new shell or worker. When using another Lake project, run the version
check there and ensure it resolves the imported modules. Follow the
[external library guide](lean-libraries.md) for bindings and build steps.

`AXIOM_LEAN=1` enables optional repository tests. It does not configure
the Lake project. A successful test run with skipped Lean tests does not
establish that verification works.

## Reproduce local checks

From the Axiom root, run a focused test or the full suite. Use the JAX
extra for compiled checks. The CPU setting below makes the selected device
explicit. Run the target hardware tests separately.

```sh
AXIOM_LEAN=1 python -m unittest discover -s tests -p 'test_libraries.py'
AXIOM_LEAN=1 JAX_PLATFORMS=cpu python -m unittest discover -s tests
```

Read the final counts and skipped tests. For CI, check both the Python
jobs and the Lean job on the exact commit. A green Python job alone
does not cover external proofs. Record pending, skipped and failed checks
separately in the [pilot report](report-template.md).
