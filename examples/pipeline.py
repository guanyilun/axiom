"""Repeatedly verify a zero-based to one-based index conversion and back."""

import axiom as ax


def valid(i, n):
    return 0 <= i, i < n


def one_based(i, n):
    return 1 <= i, i <= n


def check(session, encoder):
    return session.verify(
        [
            ax.Component(
                "encode",
                encoder,
                requires=valid,
                ensures=lambda i, n, j: ax.equal(j, i + 1),
            ),
            ax.Component(
                "decode",
                lambda j, n: j - 1,
                requires=one_based,
                ensures=lambda j, n, i: ax.equal(i + 1, j),
            ),
        ],
        ax.Int("i"),
        ax.Int("n"),
        requires=valid,
        ensures=lambda i, n, result: ax.equal(i, result),
    )


if __name__ == "__main__":
    session = ax.Session()
    for label, encode in [
        ("Initial", lambda i, n: i + 1),
        ("Rewrite", lambda i, n: i + 2 - 1),
        ("Bug", lambda i, n: i + 2),
        ("Restore", lambda i, n: i + 1),
    ]:
        report = check(session, encode)
        print(label, report.status)
        for step in report.steps:
            print(
                " ", step.name, step.proof.status, "cached" if step.reused else "fresh"
            )
