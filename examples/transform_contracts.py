"""Filter band-limited coefficients through an external transform pair."""

import axiom as ax

sky, modes = ax.Space("Sky"), ax.Space("Modes")
A = ax.LinearOperator("analysis", sky, modes)
S = ax.LinearOperator("synthesis", modes, sky)
B = ax.LinearOperator("beam", modes, modes)
c = ax.vector("c", modes)


@ax.primitive(ensures=lambda A, S, c, result: ax.equal(result, c))
def roundtrip(A, S, c):
    return A @ (S @ c)


@ax.verified(ensures=lambda A, S, B, c, result: ax.equal(result, B @ c))
def filtered(A, S, B, c):
    return roundtrip(A, S, B @ c)


@ax.verified(ensures=lambda A, S, B, c, result: ax.equal(result, S @ (B @ c)))
def pipeline(A, S, B, c):
    return S @ filtered(A, S, B, c)


if __name__ == "__main__":
    report = ax.verify(pipeline, A, S, B, c)
    for step in report.steps:
        print(step.name, step.proof.status)
    for law in report.external_laws:
        for p in law.ensures:
            print("Assumed", law.name, p.op, *p.args)
    if report.status != "CONDITIONAL":
        raise RuntimeError(report.diagnostics)
