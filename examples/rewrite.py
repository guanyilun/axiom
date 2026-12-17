"""Factor a shared linear map using a locally registered equality."""

import axiom as ax


@ax.theorem
def factor(A, B, C):
    return ax.equal(A @ B + A @ C, A @ (B + C))


@ax.verified(ensures=lambda P, x, y, result: ax.equal(result, P @ x + P @ y))
def apply_twice(P, x, y):
    return P @ x + P @ y


def factor_rule():
    U, V, W = map(ax.Space, ("U", "V", "W"))
    A = ax.LinearOperator("A", V, W)
    B = ax.LinearOperator("B", U, V)
    C = ax.LinearOperator("C", U, V)
    return ax.register_rewrite(factor, A, B, C, direction="both")


if __name__ == "__main__":
    X, Y = ax.Space("X"), ax.Space("Y")
    P = ax.LinearOperator("P", X, Y)
    x, y = ax.vector("x", X), ax.vector("y", X)
    kernel = ax.jit(apply_twice, P, x, y, rules=(factor_rule(),), verify=True)
    print(kernel.plan.output, kernel.rewrite_proof.status)
