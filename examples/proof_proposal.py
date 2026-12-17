"""Use an intermediate invertibility fact to justify cancellation."""

import axiom as ax

X = ax.Space("X")
A = ax.LinearOperator("A", X, X)
b = ax.vector("b", X)


@ax.theorem(requires=lambda A, b: ax.positive_definite(A))
def recover(A, b):
    return ax.equal(ax.inv(A) @ (A @ b), b)


if __name__ == "__main__":
    report = ax.verify(recover, A, b)
    print("Initial check", report.status)
    proof = ax.Proof(report)
    for goal in proof.context()["goals"]:
        if goal["kind"] == "definedness" and goal["status"] == "PROVED":
            step = proof.propose(goal["claim"])
            print("Intermediate fact", goal["claim"], step.status)
    result = proof.check()
    print("Complete theorem", result.status)
    if result.status != "PROVED":
        raise RuntimeError(result.diagnostics)
