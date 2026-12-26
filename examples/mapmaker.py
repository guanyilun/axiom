"""Weighted least squares map maker with an exact optimality contract."""

import axiom as ax
from examples.normal_equations import least_squares

M = ax.Space("Map")
D = ax.Space("Data")
P = ax.LinearOperator("P", M, D)
W = ax.LinearOperator("W", D, D)
d = ax.vector("d", D)
m = ax.vector("m", M)


@ax.spec
def objective(x, d, P, W):
    r = d - P @ x
    return ax.scalar(r.T @ W @ r)


def admissible(d, P, W):
    return ax.positive_definite(W), ax.injective(P)


def optimal(d, P, W, result, m):
    return objective(result, d, P, W) <= objective(m, d, P, W)


@ax.verified(requires=admissible, ensures=optimal, using=[least_squares])
def mapmaker(d, P, W):
    return ax.solve(P.T @ W @ P, P.T @ W @ d)


if __name__ == "__main__":
    report = ax.verify(mapmaker, d, P, W, forall=(m,))
    print(report.status)
    if report.status != "PROVED":
        raise RuntimeError(report.diagnostics)
