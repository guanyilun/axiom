# When a check does not pass

Start with `report.status`.

| Status | Meaning | Look at |
|---|---|---|
| `UNSUPPORTED` | Axiom could not read the program. Lean did not run. | `report.diagnostics` |
| `UNKNOWN` | Lean found no proof. The claim can still be true. | `report.unsolved` |
| `REFUTED` | The claim is false, and Lean checked an input that shows it. | `report.counterexample` |

[Read a result](../LIBRARY.md#read-a-result) lists the other statuses.

## `UNKNOWN`: find the goal that failed

`report.unsolved` lists what is left to prove. Read it before
`report.diagnostics`, which holds Lean's full output.

```python
import axiom as ax
import axiom.numpy as anp


@ax.spec
def same(x: ax.Real):
    return x


@ax.implements(same)
def root_squared(x):
    return anp.sqrt(x) * anp.sqrt(x)


report = ax.verify(root_squared)
print(report.status)  # UNKNOWN
for goal in report.unsolved:
    print(goal.kind, goal.expression)
```

```text
definedness (0 : ℝ) ≤ x0
equivalence x0 = ((Real.sqrt x0) * (Real.sqrt x0))
```

Inputs are named `x0`, `x1` and so on, in order. The first goal is the cause:
nothing says that `x` is at least 0.

### A `definedness` goal: add the missing guard

Every operation must be defined for every input the claim covers. Say which
inputs you mean with `requires=`:

```python
def nonnegative(x):
    return x >= 0


@ax.implements(same, requires=nonnegative)
def guarded(x):
    return anp.sqrt(x) * anp.sqrt(x)


print(ax.verify(guarded).status)  # PROVED
```

| The goal says | A guard that gives it |
|---|---|
| `x0 ≠ 0` | `x != 0`, or `x > 0` |
| `(n : ℝ) ≠ 0`, from a mean or a division by the length | `anp.size(x) > 0` |
| Entries positive or nonzero, from `log(x)` or `c / x` | `anp.all(x > 0)` or `anp.all(x != 0)` |
| An index in range, from `x[2]` | `anp.size(x) > 2` |

Two cases surprise people:

- **A named size can be 0.** `ax.Vector["n"]` includes the empty vector.
- **Cancelling does not help.** `x * x / x` still needs `x != 0`.

If only one branch needs the condition, use
[`lax.cond`](programs.md#evaluate-one-branch) instead of `anp.where`, which
evaluates both.

### An `equivalence` goal with a long fraction: check your decimals

A decimal in a program is the exact number Python stores, and `0.1` is not stored
as one tenth. So `0.1 * x` and `x / 10` differ:

```python
@ax.spec
def tenth(x: ax.Real):
    return x / 10


@ax.implements(tenth)
def rounded(x):
    return 0.1 * x


@ax.implements(tenth)
def exact(x):
    return x * 1 / 10


print(ax.verify(rounded).status)  # UNKNOWN
print(ax.verify(exact).status)  # PROVED
```

The failed goal shows `3602879701896397 / 36028797018963968`. Write `1 / 10`, or
use the same decimal in both functions. Numbers such as `0.5` and `0.25` are
stored exactly.

### A loop: state what holds before each step

Axiom proves loops that add or multiply one term per step by itself, and some
others. For the rest, pass `invariant=`. Here the loop carries two running sums:

```python
from axiom import lax


@ax.spec
def total(x: ax.Vector["n"]):
    return anp.sum(x)


@ax.implements(total)
def two_sums(x):
    def body(i, s):
        return s[0] + x[i], s[1] + 2 * x[i]

    once, twice = lax.fori_loop(0, x.shape[0], body, (0, 0))
    return twice - once


def so_far(i, s, x):
    return s[0] == anp.sum(x[:i]), s[1] == 2 * anp.sum(x[:i])


print(ax.verify(two_sums).status)  # UNKNOWN
print(ax.verify(two_sums, invariant=so_far).status)  # PROVED
```

To find an invariant, write down what each carried value equals after `i` steps.
[Prove loops](loops.md) has more, including `while_loop`.

### The goal looks true

1. **Test it.** `ax.check_numerics(implementation, *inputs)` compares one input
   with the exact reference. A false claim often fails right away.
2. **Make the step smaller.** Prove a helper with its own `@ax.spec`, or compare
   with a form closer to your implementation.
3. **Trace the function.** A traced program goes to a different prover, which
   handles more sums and means. For example, it proves that
   [adding a constant leaves a variance unchanged](captured-programs.md#shift-every-entry-of-a-vector).
4. **Give Lean a fact.** For operator claims, use
   [intermediate facts](discovery.md#propose-intermediate-facts) or
   [a theorem from a Lean library](lean-libraries.md).

Then report it. A true claim about supported functions that Axiom cannot prove
is worth an [issue](https://github.com/guanyilun/axiom/issues).

## `UNSUPPORTED`: rewrite the line

`report.diagnostics` can have two lines because Axiom has two ways to read a
function. The second, "As a captured program", usually names the line.

| Message | Cause | Write instead |
|---|---|---|
| `expected a local assignment at line …` | `if`, `for`, `while`, `+=` or another statement | `anp.where` or `lax.cond`, `lax.fori_loop` or `lax.scan`, `y = y + 1` |
| `expected a direct call to an Axiom function` | `np.sqrt(x)` or a method such as `x.sum()` | `anp.sqrt(x)`, `anp.sum(x)` |
| `call needs @ax.spec or @ax.implements` | A call to your own undecorated function | Decorate the function, or write it inline |
| `part of an array with a named size has no name for its size` | A slice such as `x[1:]` | A fixed size such as `ax.Vector[4]`, or a loop |
| `unsupported index …: s[i - 1]` | A computed index | Carry the previous value in the loop's state |
| `could not get source code` | The function was typed in a prompt or made by `exec` | Save it in a file |
| `a named size is an identifier or such as 'n // 2 + 1'` | A size such as `n - 1` or `2 * n` | [Name the larger size](programs.md#use-a-size-computed-from-another), or use a name of its own |
| `annotate the input … too` | An `@ax.verified` function with some inputs annotated | Annotate all of them |
| `annotate spec inputs with …` | A missing annotation on the `@ax.spec` | `x: ax.Real`, `x: ax.Vector["n"]` |

[Write programs Axiom can read](programs.md) has the rules.

## `REFUTED`: read the input

```python
@ax.implements(same)
def shifted(x):
    return x + 1


report = ax.verify(shifted)
print(report.status)  # REFUTED
print(report.counterexample)  # {'x': 1}
```

Axiom tries one simple input here, so many false claims end as `UNKNOWN` instead.

## Lean does not run

- **`RuntimeError` naming `AXIOM_LEAN_PROJECT`:** set it to the directory of a
  prepared Lean project, in the shell that runs Python. See
  [Lean setup](../LIBRARY.md#lean-setup).
- **Unknown module `Mathlib…`:** run the `lake exe cache get` command from the setup again.
  New Axiom versions can need more of mathlib.
- **The first proof is slow:** Lean loads mathlib for each check. `ax.Session` reuses
  proofs that have not changed.

## The proof passed but the numbers are wrong

A proof is about exact real numbers. Rounding, overflow and `nan` are outside it.
Compare the code that runs with the exact reference as in
[Audit the code that will run](numerical-audits.md).
