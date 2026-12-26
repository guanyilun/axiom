"""JSON evidence for formal and numerical reports. Export never reruns a check."""

import json
import math
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from ..lean import Report
from ..modular import PipelineReport, Step
from .numerics import Audit, NumericalReport
from .outside import Comparison, OperatorCheck


def _value(x):
    """Keep rationals exact and represent nonfinite results in strict JSON."""
    if isinstance(x, Fraction):
        return str(x)
    if isinstance(x, dict):
        return {k: _value(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_value(v) for v in x]
    if type(x) is float and not math.isfinite(x):
        return str(x)
    if type(x) in (str, int, float, bool) or x is None:
        return x
    if hasattr(x, "tolist"):
        plain = x.tolist()
        if type(plain) is not type(x):
            return _value(plain)
    return str(x)


def _step(step, sources):
    if not isinstance(step, Step):
        return _formal(step, sources)
    return {
        "name": step.name,
        "reused": step.reused,
        "dependencies": step.dependencies,
        "proof": _formal(step.proof, sources),
    }


def _formal(report, sources):
    replay = None
    if report.source:
        data = report.source.encode()
        digest = sha256(data).hexdigest()
        name = f"Proof{digest}.lean"
        sources[name] = data
        replay = {
            "file": name,
            "sha256": digest,
            "command": ["lake", "env", "lean", name],
        }
    guards = dict(report.dependency_guards)
    dependencies = [
        {"name": name, "status": status, "assumptions": guards.get(name)}
        for name, status in report.dependencies
    ]
    trusted = []
    if report.theorem:
        trusted = ["Lean kernel and imports", "Axiom translation to Lean"]
    if report.scope == "program_correctness":
        trusted.append("The frozen program represents the intended computation")
    if any(a.reused for a in report.artifacts):
        trusted.append("Local compiled helper cache")
    if report.external_laws:
        trusted.append("External operator contracts")
    if report.composition_checked:
        composition = "lean"
    elif dependencies and report.scope in (
        "program_correctness",
        "implementation_property",
    ):
        composition = "unproved"
    elif dependencies:
        composition = "separate"
        trusted.append("Python dependency matching")
    else:
        composition = None
    return {
        "kind": "formal",
        "status": report.status,
        "scope": report.scope,
        "assumptions": report.assumptions,
        "theorem": report.theorem,
        "axioms": report.axioms,
        "context_sha256": report.context_sha256,
        "checked_source_sha256": report.checked_source_sha256,
        "replay": replay,
        "reused": report.reused,
        "artifacts": [asdict(a) for a in report.artifacts],
        "composition": composition,
        "dependencies": dependencies,
        "steps": [_step(child, sources) for child in report.steps],
        "external_laws": [law.name for law in report.external_laws],
        "environment": asdict(report.environment) if report.environment else None,
        "obligations": [
            {"kind": goal.kind, "status": goal.status} for goal in report.obligations
        ],
        "counterexample": report.counterexample,
        "diagnostics": report.diagnostics
        if report.status not in ("PROVED", "REFUTED")
        else "",
        "trusted": trusted,
        "unchecked": [
            "Python runtime behavior",
            "Floating-point execution",
            "Compiler and hardware",
        ],
    }


def _numerical(report):
    return {
        "kind": "numerical",
        "status": report.status,
        "scope": "single_input",
        "implementation": report.implementation,
        "rtol": report.rtol,
        "atol": report.atol,
        "inputs": report.inputs,
        "input_types": [
            str(getattr(x, "dtype", type(x).__name__)) for x in report.inputs
        ],
        "input_shapes": [getattr(x, "shape", ()) for x in report.inputs],
        "index": report.index,
        "expected": report.expected,
        "computed": report.computed,
        "absolute_error": report.absolute_error,
        "relative_error": report.relative_error,
        "detail": report.detail,
        "trusted": ["Reference interpreter", "Concrete Python and NumPy execution"],
        "unchecked": ["Other inputs", "Universal error bounds"],
    }


def _collect(report, sources):
    if isinstance(report, Report):
        return _formal(report, sources)
    if isinstance(report, NumericalReport):
        return _numerical(report)
    if isinstance(report, Audit):
        return {
            "kind": "audit",
            "formal": _formal(report.formal, sources),
            "checked": report.checked,
            "executions": [asdict(x) for x in report.executions],
            "rewrite": _formal(report.rewrite, sources) if report.rewrite else None,
            "last_case": _numerical(report.numerical),
        }
    if isinstance(report, (Comparison, OperatorCheck)):
        compared = isinstance(report, Comparison)
        record = dict(vars(report))
        if compared:
            record["failure"] = _numerical(report.failure) if report.failure else None
        else:
            record["properties"] = [asdict(p) for p in report.properties]
        return {
            "kind": "comparison" if compared else "operator_check",
            **record,
            "trusted": ["Reference", "Concrete Python and NumPy execution"],
            "unchecked": ["Other inputs"],
        }
    if isinstance(report, PipelineReport):
        return {
            "kind": "pipeline",
            "status": report.status,
            "composition": "separate",
            "trusted": ["Python contract matching"],
            "steps": [_step(step, sources) for step in report.steps],
        }
    raise TypeError("expected an Axiom verification report or audit")


def _snapshot(report):
    sources = {}
    record = _collect(report, sources)
    return _value({"schema": "axiom.evidence.v1", **record}), sources


def evidence(report) -> dict:
    """Describe a result with JSON-compatible values without accessing Lean."""
    return _snapshot(report)[0]


def write_evidence(report, directory) -> Path:
    """Save a manifest and deduplicated replay files in a trusted directory."""
    record, sources = _snapshot(report)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(
            record, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        ).encode()
        + b"\n"
    )
    manifest = f"evidence-{sha256(data).hexdigest()}.json"
    sources[manifest] = data
    for name, content in sources.items():
        path = root / name
        try:
            with path.open("xb") as handle:
                handle.write(content)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"existing evidence file differs: {path}") from None
    return root / manifest
