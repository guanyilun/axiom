"""Use an intermediate equation to show that an operator is positive definite."""

import axiom as ax

X = ax.Space("X")
M = ax.LinearOperator("M", X, X)
N = ax.LinearOperator("N", X, X)


# N undoes M, so it is the inverse of M and as positive as M.
inverse = ax.contract(
    lambda M, N: ax.inv(M),
    M,
    N,
    requires=lambda M, N: (
        ax.positive_definite(M),
        ax.equal(M @ N, ax.identity(X)),
    ),
    ensures=lambda M, N, result: ax.positive_definite(N),
)


if __name__ == "__main__":
    report = ax.verify(inverse)
    print("Initial check", report.status)
    proof = ax.Proof(report)
    step = proof.propose(ax.equal(N, ax.inv(M)))
    print("Intermediate fact", step.status)
    result = proof.check()
    print("Complete theorem", result.status)
    if result.status != "PROVED":
        raise RuntimeError(result.diagnostics)
