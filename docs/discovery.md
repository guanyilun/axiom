# Search for properties and counterexamples

These tools propose claims, conditions and counterexamples about
[operator and integer programs](operators.md). Lean checks every result reported as
`PROVED` or `REFUTED`.

## Search for a checked counterexample

The [template experiment](../examples/template_removal.py) uses the same
mathematical program for a property query and two concrete evaluations.

```python
import axiom as ax
from examples.template_removal import DIMS, FIXED, query, seq, simultaneous

report = ax.find_counterexample(
    query, dimensions=DIMS, fixed=FIXED, values=(1, 0), limit=8,
)
if report.status == "REFUTED":
    print(seq.evaluate(report.counterexample, DIMS))
    print(simultaneous.evaluate(report.counterexample, DIMS))
```

Supply a predicate contract, fixed symbolic dimensions and optional
`fixed` input bindings. The remaining entries range over a Cartesian grid
in input order and row-major matrix order. The default values are
`(-1, 0, 1)` and the default limit is 256 attempted points, including
out-of-domain cases and undefined solves. Use exact Python integers or
SymPy rationals for matrix entries.

Axiom tests candidates with exact arithmetic. For the first admissible
violation it generates a Lean refutation of the quantified claim using the
concrete inputs. For inverse operations it supplies rational left inverses
and checks their products in Lean. A matrix inequality witness identifies
a differing entry. Only a successful Lean check returns `REFUTED`.
Inspect `report.source` and `report.diagnostics` for the certificate.

`UNKNOWN` can mean the budget ran out, no point violated the property, or
Lean could not check a candidate. An attached candidate in an `UNKNOWN`
report is unverified. Direct sums and empty matrices can be evaluated
exactly but lack a concrete Lean witness encoding. General positivity
and injectivity premises can also exceed the current witness tactics.
This search certifies failures of postconditions on defined inputs. It
skips undefined points even though `ax.verify` also asks for definedness.

## Discover properties and sufficient conditions

`ax.discover` proposes properties from a captured program's types. It returns
a dictionary of `Finding` objects. Each contains the exact `query`, its
`report` and a shortcut to the report's `status`. For example, the sequential
fit in the template experiment takes the second template as its data.
A zero result would mean the fit removes that template completely.

```python
import axiom as ax
from examples.template_removal import DIMS, FIXED, seq

grid = {"dimensions": DIMS, "fixed": FIXED, "values": (1, 0), "limit": 8}
finding = ax.discover(seq, properties="zero", **grid)["zero"]
assert finding.status == "REFUTED"
print(finding.report.counterexample["w"].T)  # [1, 1, 0]

repair = ax.sufficient_conditions(finding.query, **grid)
assert repair.status == "PROVED"
for condition in repair.conditions:
    print(condition.op, *condition.args)
print(repair.example["w"].T)  # [1, 1, 1]
```

Omit `properties` to try all applicable templates or select names with a
string or iterable. Integer and operator outputs support `zero`. Integers
also support `nonnegative` and square operators support `self_adjoint`.
For every input `x` matching the output sort and shape, `equals:x` asks
whether the output equals that input. `idempotent:x` feeds the result back
into the same argument, holds other inputs fixed and checks that the second
call is defined and leaves the result unchanged.

Both searches use the exact grid above. Supply dimensions for symbolic
spaces. Only Lean can return `PROVED` or `REFUTED`. A proof also needs at
least one exact passing example on the grid to screen out vacuous claims.
This example is checked by the exact evaluator. Fixed bindings and grid
sizes never become theorem assumptions. Use `ax.verify` directly to attempt
a proof without a grid.

`ax.sufficient_conditions` screens the original contract, then tries adding
its total definedness requirements and up to `max_terms` extra predicates
(default two). It considers zero equalities for total 1 × 1 products in the
expression and strict or weak order comparisons between integer inputs or
against zero. In this example it finds both fit invertibilities and
`u.T @ diagonal(w) @ v = 0`. It retains the original hypotheses and goals.
Inspect `repair.conditions` for just the added assumptions and `repair.query`
for the complete conditional theorem.

Search skips proposals that admit an observed failure or have no satisfying
example. After the first proof, Axiom tries dropping each added condition
in order. It keeps a deletion only if the weaker contract passes screening
and Lean proves it. Original assumptions and definedness obligations stay
intact. The search and this greedy pass share `max_attempts` verification
calls (default eight). Use `minimize=False` to stop at the first proof.
A failed deletion or exhausted budget preserves the last proved theorem.
Conditions may still be stronger than necessary. An `UNKNOWN` result leaves
the question open, including when the grid misses all valid inputs or Lean
cannot prove a candidate.

### Reuse property templates

Pass named postcondition functions in `templates`. They receive the program
inputs followed by the result, just like `program.property`. Templates can
call the captured program again. The second call contributes its domain
obligations. Use `properties=()` to skip the built-in queries.

```python
import axiom as ax

def periodicity(function, period):
    return lambda x, result: ax.equal(function(x + period), result)

program = ax.capture(lambda x: x % 7, ax.Int("x"))
findings = ax.discover(
    program, properties=(), templates={"periodic": periodicity(program, 7)}
)
assert findings["periodic"].status == "PROVED"
```

### Check model-generated conjectures

A trusted Python callback supplied as `proposer` receives a JSON-compatible
snapshot with the typed term table, output ID, allowed operations,
assumptions and definedness obligations. It can call a model or load a saved
response. Axiom makes no network calls to a model. The callback returns a
dictionary mapping unique names to predicates. For example, inspect the
context and check the [sample response](../examples/conjectures.json) with

```sh
python -m examples.conjectures
python -m examples.conjectures examples/conjectures.json
```

Here term 0 is the input, term 1 the remainder and term 2 the modulus.
The proposal `{"op": "lt", "args": [1, 2]}` asks whether the remainder is
less than the modulus. Lean proves it. The second proposal claims the
remainder never exceeds the input. Lean checks the counterexample
`-1 % 7 = 6`. Term IDs are local to each snapshot.

```python
import json
from pathlib import Path

def propose(context):
    return json.loads(Path("examples/conjectures.json").read_text())

findings = ax.discover(program, properties=(), proposer=propose)
assert findings["never_increases"].status == "REFUTED"
```

Use the predicate operations and term IDs from the snapshot. It includes
zero for integer outputs and zero and transpose expressions for operator
outputs. Claims must mention the output. Invalid proposals, duplicate names
and names colliding with applicable built-ins raise an exception before
verification. The model response cannot add hypotheses or supply proof
code. Each conjecture undergoes the same exact screening and Lean checks as
the built-ins. To explore a refuted claim, pass its `finding.query` to
`ax.sufficient_conditions`.

### Build expressions and refine a conjecture

Conjecture arguments can also be nested objects using the operations in
`context["expressions"]`. Each has an `op` and a list of `args`. Leaves
are term IDs. For example, `{"op": "matmul", "args": [{"op": "transpose",
"args": [0]}, 1]}` computes the transpose of term 0 times term 1.
The other constructors are `add`, `sub`, `diagonal`, `zero_like` and
`solve`. Axiom checks types and dimensions and retains solve obligations.
Each predicate permits 32 new operations with nesting depth at most eight.
The intermediate proof API `ax.Proof` still accepts existing terms only.

Run `python -m examples.refinement` to investigate whether fitting a second
template preserves orthogonality to the first. The [example](../examples/refinement.py)
constructs the new expression `u.T @ diagonal(w) @ result` and asks if it
vanishes. Use `ax.conjectures` to construct contracts without invoking Lean.

```python
import axiom as ax
from examples.refinement import residual_property
from examples.template_removal import DIMS, FIXED, seq

query = ax.conjectures(seq, residual_property)["orthogonal_to_first"]
history = ax.refine(query, dimensions=DIMS, fixed=FIXED, values=(1, 0), limit=8)
assert [step.status for step in history] == ["REFUTED", "PROVED"]
print(history[0].report.counterexample["w"].T)  # [1, 1, 0]
print(history[-1].conditions)
```

The weighted inner product is 1/2 at the checked witness. The next theorem
adds both fit invertibilities and weighted orthogonality of the templates.
Every step preserves the original goals. A proof under added assumptions
leaves the original refutation intact.

`ax.refine` returns a tuple of findings, starting with the original check.
After each Lean-checked refutation it considers scalar products, input
orthogonality, integer comparisons and bounds at the observed failing values.
It chooses a guard excluding that witness while retaining the most sampled
successes, with at least one required. It adds total domain requirements,
then checks the new contract. The search stops on proof, uncertainty, lack
of a usable guard or after `max_rounds` additions (default three). A final
`REFUTED` applies to the last attempted contract. This greedy search can
miss other repairs. Inspect the cumulative `conditions` at each step.

To guide the search, pass `suggest=callback` in place of the built-in guard
generator. The callback receives a fresh JSON-compatible snapshot including
`goals`, current `assumptions`, `definedness`, `dimensions` and the checked
`counterexample`. Integers are JSON numbers and matrices are row lists of
exact rational strings. Return one total predicate using the current term
IDs, or `None` to stop. A suggested condition can restrict the scientific
question substantially. Review the returned theorem and satisfying example.

## Propose intermediate facts

A human, search algorithm or external model can suggest a fact for a
direct integer or operator predicate contract. The following example
uses positive definiteness of a square matrix to prove
`inv(A) @ (A @ b) = b` for every vector `b`.

```python
import json
import axiom as ax
from examples.proof_proposal import M, N, inverse

report = ax.verify(inverse)
proof = ax.Proof(report)
context = proof.context()
print(json.dumps(context, indent=2))

step = proof.propose(ax.equal(N, ax.inv(M)))
if step.status == "PROVED":
    result = proof.check()
    print(result.status, result.unsolved)
else:
    print(step.status, step.diagnostics)
```

Here `M` is positive definite and `M @ N` is the identity. The initial check does
not see that `N` is positive definite. The proposal asks Lean to prove first that
`N` is the inverse of `M`, a local fact that the search can then use. `proof.check()` generates one theorem
with the original assumptions and conclusions. Lean proves each local
`have` in order before checking the original goals. A proved step alone
does not establish the whole theorem.

For a JSON client, `proof.context()` contains terms, operations, assumptions,
accepted facts and goals with their most recent verification status. Term IDs
refer to this captured graph. In this example `M`, `N` and `inv(M)` have IDs 0, 1 and 2, so a client can
submit the following in place of the Python predicate above.

```python
step = proof.propose({"op": "equal", "args": [1, 2]})
```

The operations `invertible`, `positive_definite`, `positive_semidefinite`, `positive_entries` and
`injective` take one term ID. The operations `equal`, `le` and `lt` take two.
Both interfaces use terms already in the contract. Axiom checks the operation,
indices and sorts before generating Lean. The interface accepts no raw Lean
or Python code. `UNSUPPORTED` indicates an invalid or duplicate proposal.
`UNKNOWN` means Lean did not establish it. Inspect `step.diagnostics` for
feedback. Only `PROVED` adds facts, including required definedness checks.
Call `proof.check()` to refresh the original goal statuses.

For a single equality, `rule = proof.register_rewrite("recover")` checks
the proof again and returns a local rule. When a plan applies that rule to
other symbolic dimensions, Lean replays the specialized intermediate facts
inside the lemma. Existing rule matching and premise requirements apply.

Run `python -m examples.proof_proposal` from a checkout with Lean installed.
This interface uses direct predicate reports. Array equivalence and linked
helper reports use separate proof formats. The example uses a deterministic
proposal and requires no model or network service.
