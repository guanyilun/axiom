"""Build offline from the source archive and test the installed wheel in isolation."""

import os
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]


def main():
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        subprocess.run(
            ["uv", "build", "--offline", "--out-dir", work], cwd=ROOT, check=True
        )
        (wheel,) = work.glob("*.whl")
        (archive,) = work.glob("*.tar.gz")
        with ZipFile(wheel) as package:
            for name in ("Transfer.lean", "Rounding.lean"):
                path = f"axiom/proofs/{name}"
                if package.read(path) != (ROOT / "src" / path).read_bytes():
                    raise ValueError(f"stale proof resource: {name}")
        with tarfile.open(archive) as source:
            for name in (
                "lean-toolchain",
                "lakefile.toml",
                "lake-manifest.json",
                "tests/test_library.py",
            ):
                (entry,) = [
                    p for p in source.getmembers() if p.name.split("/", 1)[-1] == name
                ]
                content = source.extractfile(entry).read()
                if content != (ROOT / name).read_bytes():
                    raise ValueError(f"stale source file: {name}")
                if name == "tests/test_library.py":
                    (work / "test_library.py").write_bytes(content)
        env = work / "env"
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(
            ["uv", "venv", "--offline", "--python", sys.executable, env], check=True
        )
        subprocess.run(
            ["uv", "pip", "install", "--offline", "--python", python, wheel], check=True
        )
        subprocess.run(
            [
                python,
                "-I",
                "-m",
                "unittest",
                "discover",
                "-s",
                ".",
                "-p",
                "test_library.py",
                "-v",
            ],
            cwd=work,
            env={**os.environ, "AXIOM_LEAN_PROJECT": str(ROOT), "AXIOM_LEAN": "1"},
            check=True,
        )


if __name__ == "__main__":
    main()
