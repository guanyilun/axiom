"""Reusable Lean modules in a caller-owned, trusted local directory."""

import subprocess
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ..lean import ProofArtifact, _lean_project, _proof_context, run_lean
from ..libraries import lake_executable
from .calls import callees, composed, split_imports


def _context():
    version = subprocess.check_output(
        [lake_executable(), "env", "lean", "--version"], cwd=_lean_project()
    )
    return repr(("axiom-helper-v1", _proof_context(), version)).encode()


def _unit(step, modules, standalone, context=None):
    """Use direct dependency identities, independent of caller traversal order."""
    children = callees(step)
    source = composed(step, modules) if children else standalone(step)
    imports, body = split_imports(source)
    imports.extend(f"import {modules[c]}" for c in children)
    header = "\n".join(dict.fromkeys(imports)) + "\n"
    if context is None:
        return header + body
    key = sha256(context + b"\0" + (header + body).encode()).hexdigest()
    name = f"AxiomHelper{key}"
    return name, f"{header}namespace {name}\n{body}\nend {name}\n"


def _digest(module, data):
    # Detect accidental corruption and swaps. This is not authentication.
    return sha256(module.encode() + data).hexdigest().encode()


def _restore(cache, work, name):
    try:
        data = (cache / f"{name}.olean").read_bytes()
        digest = (cache / f"{name}.sha256").read_bytes()
    except FileNotFoundError:
        return False
    if not data or digest != _digest(name, data):
        return False
    # Never put the persistent directory on the Lean search path.
    (work / f"{name}.olean").write_bytes(data)
    return True


def _publish(cache, work, name):
    data = (work / f"{name}.olean").read_bytes()
    with TemporaryDirectory(dir=cache) as tmp:
        for suffix, content in [("olean", data), ("sha256", _digest(name, data))]:
            path = Path(tmp) / f"{name}.{suffix}"
            path.write_bytes(content)
            path.replace(cache / path.name)


def check_with_artifacts(step, dependencies, standalone, source, directory):
    cache = Path(directory).expanduser().resolve()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    context = _context()
    modules, artifacts = {}, []
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for dep, label in dependencies.items():
            name, unit = _unit(dep, modules, standalone, context)
            hit = _restore(cache, work, name)
            if not hit:
                proof = run_lean(
                    unit,
                    f"{name}.programCorrect",
                    folder=work,
                    module=name,
                    imports=True,
                )
                if proof.status != "PROVED":
                    return replace(proof, source=source, artifacts=tuple(artifacts))
                _publish(cache, work, name)
            modules[dep] = name
            artifacts.append(ProofArtifact(label, name, hit))
        caller = _unit(step, modules, standalone)
        proof = run_lean(caller, "programCorrect", folder=work, imports=True)
    return replace(proof, source=source, artifacts=tuple(artifacts))
