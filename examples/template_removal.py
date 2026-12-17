"""Compare sequential and joint removal on a masked three-pixel sky."""

import sympy as sp

import axiom as ax

R3 = ax.Space("R3")
u = ax.vector("u", R3)
v = ax.vector("v", R3)
w = ax.vector("w", R3)


def remove(T, W, data):
    return data - T @ ax.solve(T.T @ W @ T, T.T @ W @ data)


def sequential(u, v, w):
    W = ax.diagonal(w)
    return remove(v, W, remove(u, W, v))


def joint(u, v, w):
    return remove(ax.columns(u, v), ax.diagonal(w), v)


def joint_property():
    sky, modes = ax.Space("Sky"), ax.Space("Modes")
    T = ax.LinearOperator("T", modes, sky)
    W = ax.LinearOperator("W", sky, sky)
    c = ax.vector("c", modes)
    program = ax.capture(
        lambda T, W, c: remove(T, W, T @ c),
        T,
        W,
        c,
        requires=lambda T, W, c: ax.invertible(T.T @ W @ T),
    )
    return program.property(
        lambda T, W, c, r: ax.equal(r, ax.zero(c.domain, T.codomain))
    )


seq = ax.capture(sequential, u, v, w)
simultaneous = ax.capture(joint, u, v, w)


def annihilates_v(u, v, w, result):
    return ax.equal(result, ax.zero(v.domain, v.codomain))


def orthogonal(u, v, w):
    W = ax.diagonal(w)
    return (
        ax.invertible(u.T @ W @ u),
        ax.invertible(v.T @ W @ v),
        ax.equal(u.T @ W @ v, ax.zero(v.domain, u.domain)),
    )


query = seq.property(annihilates_v)
restricted = seq.property(annihilates_v, requires=orthogonal)

DIMS = {"R3": 3}
FIXED = {
    "u": sp.Matrix([1, 1, 1]),
    "v": sp.Matrix([-1, 0, 1]),
}
if __name__ == "__main__":
    grid = {"dimensions": DIMS, "fixed": FIXED, "values": (1, 0), "limit": 8}
    finding = ax.discover(seq, properties="zero", **grid)["zero"]
    report = finding.report
    print("Sequential removal annihilates v", report.status)
    if report.status != "REFUTED":
        raise RuntimeError(report.diagnostics)
    bindings = report.counterexample
    print("Mask", bindings["w"].T)
    seq_out = seq.evaluate(bindings, DIMS)
    joint_out = simultaneous.evaluate(bindings, DIMS)
    print("Sequential residual", seq_out.T)
    print("Joint residual", joint_out.T)
    assert bindings["w"] == sp.Matrix([1, 1, 0])
    assert seq_out == sp.Matrix([0, sp.Rational(1, 2), 1])
    assert joint_out == sp.zeros(3, 1)

    conditional = ax.sufficient_conditions(finding.query, **grid)
    if conditional.status != "PROVED":
        raise RuntimeError(conditional.report.diagnostics)
    print("Sequential removal under inferred conditions", conditional.status)
    for condition in conditional.conditions:
        print(" ", condition.op, *condition.args)
    print("Satisfying mask", conditional.example["w"].T)

    theorem = ax.verify(joint_property())
    print("Joint removal annihilates T @ c under Gram invertibility", theorem.status)
    if theorem.status != "PROVED":
        raise RuntimeError(theorem.diagnostics)
