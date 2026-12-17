"""Real column-vector model of sotodlib.mapmaking.utils.project_out."""

import sympy as sp

import axiom as ax
from examples.lean_binding import example_library

samples, modes = ax.Space("Samples"), ax.Space("Modes")
d = ax.vector("d", samples)
V = ax.LinearOperator("V", samples, modes)


def project_out(d, V):
    return d - V.T @ (V @ d)


def orthogonal(d, V, r):
    return ax.equal(V @ r, ax.zero(r.domain, V.codomain))


def orthonormal_rows(d, V):
    return ax.equal(V @ V.T, ax.identity(V.codomain))


program = ax.capture(project_out, d, V)


def compare_numpy(implementation):
    """Compare a project-supplied routine with the exact real model on 81 inputs."""
    from itertools import product

    import numpy as np

    dimensions = {"Samples": 2, "Modes": 1}
    count = 0
    for a, b, x, y in product((-1, 0, 1), repeat=4):
        data = np.array([[x], [y]], dtype=float)
        modes = np.array([[a, b]], dtype=float)
        exact = program.evaluate(
            {"d": sp.Matrix([x, y]), "V": sp.Matrix([[a, b]])}, dimensions
        )
        np.testing.assert_array_equal(
            implementation(data, modes), np.asarray(exact, dtype=float)
        )
        count += 1
    return count


if __name__ == "__main__":
    bad = ax.find_counterexample(
        program.property(orthogonal),
        dimensions={"Samples": 2, "Modes": 1},
        fixed={"d": sp.Matrix([1, 0]), "V": sp.Matrix([[1, 1]])},
    )
    print("Unrestricted claim", bad.status)
    if bad.status != "REFUTED":
        raise RuntimeError(bad.diagnostics)
    report = ax.verify(
        program,
        requires=orthonormal_rows,
        ensures=orthogonal,
        libraries=[example_library()],
        lemmas=["TransformLaws.project_out"],
    )
    print("Under orthonormal rows", report.status)
    if report.status != "PROVED":
        raise RuntimeError(report.diagnostics)
