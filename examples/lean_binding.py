"""Use a compiled Lean theorem to discharge a transform contract."""

import axiom as ax
from examples.transform_contracts import B, S, c


def orthonormal(S):
    return ax.equal(S.T @ S, ax.identity(S.domain))


def pipeline(library, name="TransformLaws.recover"):
    @ax.primitive(
        requires=lambda S, c: orthonormal(S),
        ensures=lambda S, c, r: ax.equal(r, c),
        proof=library.theorem(name),
    )
    def recover(S, c):
        return S.T @ (S @ c)

    @ax.verified(
        requires=lambda S, B, c: orthonormal(S),
        ensures=lambda S, B, c, r: ax.equal(r, S @ (B @ c)),
    )
    def reconstruct(S, B, c):
        return S @ recover(S, B @ c)

    return reconstruct


def example_library():
    import os
    from pathlib import Path

    return ax.LeanLibrary(
        project=os.environ.get("AXIOM_LEAN_PROJECT", Path.cwd()),
        imports=["AxiomExamples.TransformLaws"],
    )


if __name__ == "__main__":
    library = example_library()
    report = ax.verify(pipeline(library), S, B, c)
    for step in report.steps:
        print(step.name, step.proof.status)
    print(report.environment)
    if report.status != "PROVED" or report.external_laws:
        raise RuntimeError(report.diagnostics)
