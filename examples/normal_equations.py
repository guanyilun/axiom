"""A package of lemmas about least squares. Copy it to start a package of your own."""

import axiom as ax

X, D = ax.Space("X"), ax.Space("D")
P = ax.LinearOperator("P", X, D)
W = ax.LinearOperator("W", D, D)
H, L = ax.LinearOperator("H", X, X), ax.LinearOperator("L", X, X)
d, b = ax.vector("d", D), ax.vector("b", X)
x, y = ax.vector("x", X), ax.vector("y", X)

least_squares = ax.Package("least_squares")


@least_squares.lemma(P, W, d, x, y)
def minimum(P, W, d, x, y):
    """A solution of the normal equations has the smallest weighted residual."""

    def misfit(x):
        return (d - P @ x).T @ W @ (d - P @ x)

    change = P @ (x - y)
    return ax.Lemma(
        requires=(
            ax.positive_semidefinite(W),
            ax.equal((P.T @ W @ P) @ x, P.T @ W @ d),
        ),
        steps=ax.equal(misfit(y), misfit(x) + change.T @ W @ change),
        ensures=ax.scalar(misfit(x)) <= ax.scalar(misfit(y)),
    )


@least_squares.lemma(H, L, b)
def smaller_variance(H, L, b):
    """Adding data to the prior L never makes the variance of b.T @ x larger."""
    before, after = ax.solve(L, b), ax.solve(H + L, b)
    gap = (before - after).T @ L @ (before - after) + after.T @ H @ after
    return ax.Lemma(
        requires=(ax.positive_semidefinite(H), ax.positive_definite(L)),
        steps=ax.equal(b.T @ before, b.T @ after + gap),
        ensures=ax.scalar(b.T @ after) <= ax.scalar(b.T @ before),
    )


# The data enter as P.T @ W @ P. Axiom shows that this is a valid H.
variance = ax.contract(
    lambda P, W, L, b: ax.scalar(b.T @ ax.solve(P.T @ W @ P + L, b)),
    P,
    W,
    L,
    b,
    requires=lambda P, W, L, b: (
        ax.positive_semidefinite(W),
        ax.positive_definite(L),
    ),
    ensures=lambda P, W, L, b, result: result <= ax.scalar(b.T @ ax.solve(L, b)),
)


if __name__ == "__main__":
    for name, report in least_squares.verify().items():
        print(name, report.status)
        if report.status != "PROVED":
            raise RuntimeError(report.diagnostics)
    print("Without the package", ax.verify(variance).status)
    report = ax.verify(variance, using=[least_squares])
    print("With the package", report.status, report.lemmas)
    if report.status != "PROVED":
        raise RuntimeError(report.diagnostics)
