# Rewrite programs with proved equalities

A rewrite rule is an equality that Lean has proved. Axiom searches for places where
your rules apply, and Lean checks the result against the original.

## Local rewrite rules

A theorem accepts symbolic inputs and returns a predicate. For example, this
identity factors a shared linear map out of a sum.

```python
import axiom as ax

@ax.theorem
def factor(A, B, C):
    return ax.equal(A @ B + A @ C, A @ (B + C))

U, V, W = map(ax.Space, ("U", "V", "W"))
A = ax.LinearOperator("A", V, W)
B = ax.LinearOperator("B", U, V)
C = ax.LinearOperator("C", U, V)
rule = ax.register_rewrite(factor, A, B, C, direction="both")

x, y = ax.vector("x", V), ax.vector("y", V)
choice = ax.plan((A, x, y), A @ x + A @ y, rules=(rule,))
assert choice.output == A @ (x + y)
assert choice.verify().status == "PROVED"
```

Use `ax.verify(factor, A, B, C)` to check the statement alone. Registration
checks one equality in Lean and returns a rule scoped to its callers. Each
matching side must bind all inputs. The default direction is `"forward"`.
Use `"backward"` to reverse it or `"both"` to explore both directions.
Repeated variables must match the same expression. Named spaces can specialize
consistently to other spaces, including a vector's singleton input space.

Declare conditions with `@ax.theorem(requires=...)`. Instantiated premises and
inverse obligations must occur in the available facts. These include
`ax.plan(..., requires=(... ,))` and definedness of the original expression.
The plan's certificate assumes those facts, checks definedness of its output
and proves equality to the original. Inspect `choice.applications` for the
selected steps. Each records its arguments, premises, direction, resulting
expression and a path of zero-based child indices. An empty path selects the
root. For example, the following search factors each half of a sum and then
factors the whole expression.

```python
total = A @ x + A @ y
choice = ax.plan((A, x, y), total + total, rules=(rule,))
assert [step.path for step in choice.applications] == [(0,), (1,), ()]
report = choice.verify()
assert report.status == "PROVED"
print(report.source)
```

Lean checks each distinct specialized lemma once per generated proof. It
applies that lemma to the recorded arguments and premises, lifts equalities
through their surrounding expressions with `congrArg`, and composes the steps
by transitivity. Built-in lowering and definedness still use automation.
The Python search supplies a proposed proof sequence. A wrong occurrence
can fail verification even if another proof of the final equality exists.

Search on integer and operator expressions visits at most `max_candidates=32`
distinct expressions by default, including the original. It uses breadth-first
order and minimizes tree size. Pass `cost=callable` to score each expression.
Ties favor the first candidate. This score does not predict device runtime.
Without custom rules, operator plans apply the built-in lowering pass. With
custom rules, pass `optimize=True` to run that pass after search.

Use `ax.jit(fn, *inputs, rules=(rule,), verify=True)` on an operator program
to require proofs of the original contract and final plan before execution.
JIT takes premises from the original contract. With verification disabled,
the final plan remains unchecked. Inspect `kernel.ir.expression` for the
original expression and `kernel.plan.output` for the selected one.

## Array rewrite rules

Register an array implementation to use the equality between its specification
and its implementation as a rewrite. The forward direction replaces the
specification expression with the implementation expression. For example,
this rule works inside a larger objective with a residual computed locally.

```python
import axiom as ax
from examples.array_rewrite import weighted_dot, residual_loss

rule = ax.register_rewrite(weighted_dot)
choice = ax.plan(residual_loss, rules=(rule,))
assert choice.rules == ("weighted_dot",)
assert choice.applications[0].path == (0,)
assert choice.verify().status == "PROVED"

kernel = ax.jit(residual_loss, rules=(rule,), verify=True)
```

The [complete example](../examples/array_rewrite.py) replaces
`ax.sum(w * r**2)` with `(w * r) @ r` inside a sum that also contains
`t**2`. Here `r = y - t*x`. A symbolic vector rule can match a fixed-size
vector or a vector of arbitrary length. All occurrences of the same
symbolic length must agree and repeated arguments must match structurally.
Vector-valued identities are checked pointwise for every index.

An array rule can have a scalar comparison as its `requires` guard. The
planner substitutes the matched arguments into the guard and checks for a
structural match with the target guard. For example, a rule simplifying
`x / x` to `1` under `x != 0` can simplify `a + b / b` under `b != 0`.
It skips that match under `a != 0` or when the target has no guard.
Inspect `step.premises` for the instantiated condition. Logical implication
between different guards is outside this search.

Array rule expressions and guards must be free of helper calls. Symmetric
matrix assumptions are unsupported in array rules. Each input must appear
on the matching side.
Target programs can have guards, assignments and helper calls. Search
rewrites the return expression, retaining ordered assignments and their
definedness checks. It leaves separately captured helper bodies unchanged.

Array search defaults to counting operations in the return graph, counting
shared nodes once. Both `ax.plan` and `ax.jit` accept `max_candidates` and a
`cost` callback. For example, `max_candidates=1` keeps the original program.
Measure device performance separately.

The array plan proof compares the selected graph directly with the captured
implementation under the original guard. Lean checks both sides for
definedness. Array proofs currently use real arithmetic and finite-sum
expansion, while operator proofs replay each lemma application. With
`verify=True`, JIT also requires the original specification proof. The
numerical audit still compares the compiled result with the independent
specification. Run `python -m examples.array_rewrite` from a checkout with
JAX and Lean installed.

## Interpret an expression graph

Array and operator kernels expose `kernel.ir.expression`, an `axiom.core`
expression whose nodes carry sorts such as `ax.Sort("array", (3,))`. Use
`ax.walk` to enumerate occurrences, or `ax.fold` to interpret each shared node
once. The callback receives a node and the tuple of results from its children.

```python
def depth(node, children):
    return 1 + max(children, default=0)

print(ax.fold(choice.output, depth))
```

Array compilation retains the ordered assignment expressions as well as the
return expression. The formal, exact and JAX interpreters visit assignments
in order, including discarded results. This preserves definedness obligations
for operations like division. Operator evaluation shares the same traversal
in the exact and JAX backends. Array shape inference, symbolic sum expansion
and the Lean translation of operators still use domain-specific logic.
