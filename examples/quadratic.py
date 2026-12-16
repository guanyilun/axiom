"""Compare a quadratic form with its expansion under symmetry."""


import axiom as ax


@ax.spec
def power(b: ax.Vector[3], D: ax.SymmetricMatrix[3]):
    return b.T @ D @ b


@ax.implements(power)
def expanded(b, D):
    i = b[0]
    q = b[1]
    u = b[2]
    return (
        D[0, 0] * i * i
        + 2 * D[0, 1] * i * q
        + 2 * D[0, 2] * i * u
        + D[1, 1] * q * q
        + 2 * D[1, 2] * q * u
        + D[2, 2] * u * u
    )


@ax.implements(power)
def missing_factor(b, D):
    i = b[0]
    q = b[1]
    u = b[2]
    return (
        D[0, 0] * i * i
        + D[0, 1] * i * q
        + 2 * D[0, 2] * i * u
        + D[1, 1] * q * q
        + 2 * D[1, 2] * q * u
        + D[2, 2] * u * u
    )


@ax.spec
def general_power(b: ax.Vector[3], D: ax.Matrix[3, 3]):
    return b.T @ D @ b


if __name__ == "__main__":
    plain = ax.verify(expanded, against=general_power)
    print("without symmetry", plain.status, plain.counterexample, flush=True)
    if plain.status != "REFUTED":
        raise RuntimeError(plain.diagnostics)
    for fn, expected in [(expanded, "PROVED"), (missing_factor, "REFUTED")]:
        report = ax.verify(fn)
        print(fn.__name__, report.status, report.counterexample or "", flush=True)
        if report.status != expected:
            raise RuntimeError(report.diagnostics)
