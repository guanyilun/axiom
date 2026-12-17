"""Exchange a captured program and conjectures with a model using JSON."""

import argparse
import json
from pathlib import Path

import axiom as ax


def periodicity(function, period):
    return lambda x, result: ax.equal(function(x + period), result)


def remainder(x):
    return x % 7


program = ax.capture(remainder, ax.Int("x"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposals", nargs="?", type=Path)
    args = parser.parse_args()

    def propose(context):
        if args.proposals is None:
            print(json.dumps(context, indent=2))
            return {}
        return json.loads(args.proposals.read_text())

    findings = ax.discover(
        program,
        properties=(),
        templates={"periodic": periodicity(program, 7)} if args.proposals else {},
        proposer=propose,
    )
    for name, finding in findings.items():
        print(name, finding.status)
        if finding.status == "REFUTED":
            print("  Witness", finding.report.counterexample)
        elif finding.status == "UNKNOWN":
            print(finding.report.diagnostics)


if __name__ == "__main__":
    main()
