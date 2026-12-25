"""Show which Lean modules change when the solver implementation changes."""

import axiom as ax
from examples.composed_mapmaker import solve_system
from examples.mapmaker import P, W, admissible, d, m, optimal
from examples.normal_equations import least_squares


@ax.verified(
    requires=lambda A, b: ax.invertible(A),
    ensures=lambda A, b, result: ax.equal(A @ result, b),
)
def rewritten(A, b):
    # A deliberately redundant edit with the same mathematical contract.
    return ax.solve(A, b).T.T


def demonstrate():
    @ax.verified(requires=admissible, ensures=optimal, using=[least_squares])
    def mapmaker(d, P, W):
        return solver(P.T @ W @ P, P.T @ W @ d)

    with ax.Session() as session:
        for solver in (solve_system, solve_system, rewritten):
            report = session.verify(mapmaker, d, P, W, forall=(m,))
            print(report.status)
            for step in report.steps:
                print("  ", step.name, "reused" if step.reused else step.proof.status)
            if report.status != "PROVED":
                raise RuntimeError(report.diagnostics)


if __name__ == "__main__":
    demonstrate()
