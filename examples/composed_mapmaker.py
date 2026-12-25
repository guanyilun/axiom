"""Verify a mapmaker through a reusable solver contract."""

import axiom as ax
from examples.mapmaker import P, W, admissible, d, m, optimal
from examples.normal_equations import least_squares


@ax.verified(
    requires=lambda A, b: ax.invertible(A),
    ensures=lambda A, b, result: ax.equal(A @ result, b),
)
def solve_system(A, b):
    return ax.solve(A, b)


@ax.verified(requires=admissible, ensures=optimal, using=[least_squares])
def composed_mapmaker(d, P, W):
    return solve_system(P.T @ W @ P, P.T @ W @ d)


if __name__ == "__main__":
    report = ax.verify(composed_mapmaker, d, P, W, forall=(m,))
    print(report.status, report.dependencies)
    if report.status != "PROVED":
        raise RuntimeError(report.diagnostics)
