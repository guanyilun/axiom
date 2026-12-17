"""Bindings to prebuilt modules in one trusted Lake workspace."""

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


def lean_name(name):
    if type(name) is not str or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*", name
    ):
        raise ValueError("expected a dotted Lean identifier")
    return name


def lake_executable():
    lake = shutil.which("lake") or Path.home() / ".elan/bin/lake"
    if not Path(lake).is_file():
        raise RuntimeError("Install elan and prepare the Lean dependencies")
    return lake


@dataclass(frozen=True)
class LeanLibrary:
    project: Path
    imports: tuple[str, ...]

    def __post_init__(self):
        project = Path(self.project).expanduser().resolve()
        if not any(
            (project / name).is_file() for name in ("lakefile.toml", "lakefile.lean")
        ):
            raise ValueError("expected a trusted Lake project")
        if isinstance(self.imports, str):
            raise TypeError("pass a sequence of module names")
        imports = tuple(dict.fromkeys(lean_name(m) for m in self.imports))
        if not imports:
            raise ValueError("at least one Lean import is required")
        object.__setattr__(self, "project", project)
        object.__setattr__(self, "imports", imports)

    def theorem(self, name):
        return LeanTheorem(self, name)


@dataclass(frozen=True)
class LeanTheorem:
    library: LeanLibrary
    name: str

    def __post_init__(self):
        if not isinstance(self.library, LeanLibrary):
            raise TypeError("expected a LeanLibrary")
        lean_name(self.name)


@dataclass(frozen=True)
class LeanEnvironment:
    project: Path
    imports: tuple[str, ...]
    theorems: tuple[str, ...]
    toolchain: str
    manifest_sha256: str | None
    modules: tuple[tuple[str, str], ...]

    @property
    def prelude(self):
        return "".join(f"import {name}\n" for name in self.imports)


def environment(libraries, lemmas):
    """Fingerprint direct compiled imports. Lean checks the full proof closure."""
    if isinstance(lemmas, str):
        raise TypeError("pass a sequence of theorem names")
    libraries = tuple(libraries)
    lemmas = tuple(lemmas)
    if not all(isinstance(lib, LeanLibrary) for lib in libraries):
        raise TypeError("expected LeanLibrary instances")
    if not libraries:
        if lemmas:
            raise ValueError("supply libraries with lemma hints")
        return None
    project = libraries[0].project
    if any(lib.project != project for lib in libraries):
        raise ValueError("all imports must share one Lake project")
    imports = tuple(dict.fromkeys(m for lib in libraries for m in lib.imports))
    names = tuple(dict.fromkeys(lean_name(n) for n in lemmas))
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "Imports.lean"
        src.write_text("".join(f"import {m}\n" for m in imports))
        proc = subprocess.run(
            [lake_executable(), "env", "lean", "--deps", src],
            cwd=project,
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise RuntimeError(
                f"Cannot resolve Lean imports in {project}. Build the modules first.\n{proc.stdout}{proc.stderr}"
            )
        paths = [Path(line) for line in proc.stdout.splitlines()]
        modules = []
        for name in imports:
            suffix = os.sep.join(name.split(".")) + ".olean"
            path = next(
                (p for p in paths if str(p).endswith(os.sep + suffix) and p.is_file()),
                None,
            )
            if path is None:
                raise RuntimeError(f"Build {name} in {project} before verification")
            modules.append((name, sha256(path.read_bytes()).hexdigest()))
    pin = project / "lean-toolchain"
    manifest = project / "lake-manifest.json"
    return LeanEnvironment(
        project,
        imports,
        names,
        pin.read_text().strip() if pin.is_file() else "unpinned",
        sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None,
        tuple(modules),
    )
