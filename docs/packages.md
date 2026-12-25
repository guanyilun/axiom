# Add lemmas for your field

Axiom itself knows general mathematics: matrix algebra, inverses, signs, sums and
loops. Facts about one method or one use belong in a package, which is a Python
file in your own project. Lean proves each lemma that a proof uses, so a package
cannot make a false claim pass.

## Write a package

This lemma compares the variance of a combination `b` of unknowns before and after
adding data. `L` is the precision before, and `H` is what the data add.

```python
import axiom as ax

X, D = ax.Space("X"), ax.Space("D")
H, L = ax.LinearOperator("H", X, X), ax.LinearOperator("L", X, X)
P, W = ax.LinearOperator("P", X, D), ax.LinearOperator("W", D, D)
b = ax.vector("b", X)

fitting = ax.Package("fitting")


@fitting.lemma(H, L, b)
def smaller_variance(H, L, b):
    before, after = ax.solve(L, b), ax.solve(H + L, b)
    gap = (before - after).T @ L @ (before - after) + after.T @ H @ after
    return ax.Lemma(
        requires=(ax.positive_semidefinite(H), ax.positive_definite(L)),
        steps=ax.equal(b.T @ before, b.T @ after + gap),
        ensures=ax.scalar(b.T @ after) <= ax.scalar(b.T @ before),
    )


for name, report in fitting.verify().items():
    print(name, report.status)  # PROVED
```

- `requires` and `ensures` are the conditions and the conclusion. Each is a
  predicate or a tuple of them.
- `steps` are facts on the way, proved in this order. Many lemmas need none. Here
  the step says by how much the variance drops, and Axiom sees that this is not
  negative.

`fitting.verify()` proves every lemma for spaces of any size. A claim needs a lemma
only for its own spaces, and Lean proves it for those.

`print(fitting)` lists what the lemmas say. Read it: Lean checks that a lemma is
true, not that it says what you meant.

## Use it

```python
def variance(P, W, L, b):
    return ax.scalar(b.T @ ax.solve(P.T @ W @ P + L, b))


report = ax.verify(
    variance,
    P,
    W,
    L,
    b,
    requires=lambda P, W, L, b: (
        ax.positive_semidefinite(W),
        ax.positive_definite(L),
    ),
    ensures=lambda P, W, L, b, result: result <= ax.scalar(b.T @ ax.solve(L, b)),
    using=[fitting],
)
print(report.status)  # PROVED
print(report.lemmas)  # ('fitting.smaller_variance',)
```

The claim never mentions `H`. Axiom compares the lemma with the claim, takes
`P.T @ W @ P` for `H`, and proves that it is semidefinite.

You can pass `using=` to

- `ax.verify`, for one claim,
- `ax.Session`, for every claim about operators in the session,
- `@ax.verified`, for a function, wherever it is checked or compiled.

There is no global list of packages, so a proof does not depend on what else was
imported.

## How lemmas are found

If the proof search fails without a lemma, Axiom

1. compares the conclusion of each lemma with the claim and with the terms in it,
   and fills in what is still open from the known facts,
2. proves the conditions of the lemma for these operators,
3. adds the conclusion to the known facts and searches again.

So lemmas combine with each other and with the assumptions. Spaces are matched too:
one lemma serves operators of all sizes.

The comparison looks at the form of an expression. It ignores how a product is
grouped, but `L + H` does not match `H + L`. If a lemma is not found, `report.lemmas`
is empty. Write the claim in the form of the lemma, or state the lemma in both forms.
The number of comparisons is limited, and the diagnostics say when a failed proof
reached the limit.

If a proof fails, `report.lemmas` names the lemmas in the attempt, and the
diagnostics name those that Lean could not prove.

## When a lemma needs a Lean proof

Prove it in a [Lean library](lean-libraries.md), and state it in Python as well. The
Python statement is what Axiom compares with your claims. Lean checks that the
theorem gives it.

<!-- not run: needs your own library -->
```python
@fitting.lemma(A, proof=library.theorem("MyLemmas.vanishes"))
def vanishes(A):
    return ax.Lemma(
        requires=ax.equal(A.T @ A, ax.zero(A.domain, A.domain)),
        ensures=ax.equal(A, ax.zero(A.domain, A.codomain)),
    )
```

## Limits

Packages work for claims about [operators](operators.md). Array programs and loops
do not use them yet.

The [least-squares package](../examples/normal_equations.py) is a template to copy.
