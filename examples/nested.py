"""Prove a round trip using ordinary calls, then change the encoder."""

import axiom as ax


def encoder(offset, guarantee):
    @ax.verified(ensures=guarantee)
    def encode(x):
        return x + offset

    return encode


def shifted(x, y):
    return ax.equal(y, x + 1)


encode = encoder(1, shifted)


@ax.verified(requires=lambda y: y > 0, ensures=lambda y, x: ax.equal(x + 1, y))
def decode(y):
    return y - 1


@ax.verified(requires=lambda x: x >= 0, ensures=ax.equal)
def pipeline(x):
    return decode(encode(x))


if __name__ == "__main__":
    session = ax.Session()
    for label, candidate in [
        ("Original", encode),
        ("Broken body", encoder(2, shifted)),
        ("Weaker contract", encoder(1, lambda x, y: y > x)),
        ("Restored", encoder(1, shifted)),
    ]:
        encode = candidate
        report = session.verify(pipeline)
        print(label, report.status)
        for step in report.steps:
            print(
                " ",
                step.name,
                step.proof.status,
                "cached" if step.reused else "fresh",
                step.dependencies,
            )
