"""A compiled helper can be reused independently of the calling program."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import axiom as ax
from axiom.backends.artifacts import _context, _publish, _restore, _unit
from axiom.backends.programs import _standalone
from axiom.core import REAL, Var
from axiom.frontends.tracing import capture
from axiom.lean import run_lean


def scalar(fn):
    return capture(fn, inputs)


inputs = (Var("x", REAL),)
positive = scalar(lambda x: x > 0)
twice = scalar(lambda x: 2 * x)
double = ax.helper(scalar(lambda x: x + x), against=twice, requires=positive)
four = ax.helper(
    scalar(lambda x: double(double(x))),
    against=scalar(lambda x: 4 * x),
    requires=positive,
)


def check(directory, reverse=False):
    caller = (
        scalar(lambda x: double(x) - four(x))
        if reverse
        else scalar(lambda x: four(x) + double(x))
    )
    reference = scalar(lambda x: -2 * x) if reverse else scalar(lambda x: 6 * x)
    return ax.Session(artifact_dir=directory).verify(
        caller, against=reference, requires=positive
    )


class Artifacts(unittest.TestCase):
    def test_keys(self):
        def keys(dep, context):
            name, _ = _unit(dep.contract, {}, _standalone, context)
            parent = ax.helper(
                scalar(lambda x: dep(x)), against=twice, requires=positive
            )
            outer, _ = _unit(
                parent.contract, {dep.contract: name}, _standalone, context
            )
            return name, outer

        base = keys(double, b"one")
        changed = ax.helper(
            double.contract.source, against=twice, requires=scalar(lambda x: x > 1)
        )
        for pair in (keys(double, b"two"), keys(changed, b"one")):
            self.assertNotEqual(base[0], pair[0])
            self.assertNotEqual(base[1], pair[1])

    def test_pins(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, AXIOM_LEAN_PROJECT=tmp),
            patch("axiom.backends.artifacts.lake_executable", return_value="lake"),
            patch(
                "axiom.backends.artifacts.subprocess.check_output", return_value=b"Lean"
            ),
        ):
            Path(tmp, "lakefile.toml").touch()
            before = _context()
            Path(tmp, "lake-manifest.json").write_text("changed")
            self.assertNotEqual(before, _context())

    def test_corruption(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            cache = work / "cache"
            cache.mkdir()
            binary = work / "A.olean"
            binary.write_bytes(b"checked")
            _publish(cache, work, "A")
            binary.unlink()
            (cache / "A.olean").write_bytes(b"broken")
            self.assertFalse(_restore(cache, work, "A"))
            self.assertFalse(binary.exists())

    def test_wrapped_axioms(self):
        with (
            TemporaryDirectory() as tmp,
            patch("axiom.lean.lake_executable", return_value="lake"),
            patch("axiom.lean.subprocess.run") as run,
        ):
            for extra, status in (("Quot.sound", "PROVED"), ("sorryAx", "UNKNOWN")):
                output = f"'Demo.p' depends on axioms: [propext,\n Classical.choice,\n {extra}]\n"
                run.return_value = subprocess.CompletedProcess(
                    [], 0, stdout=output, stderr=""
                )
                self.assertEqual(
                    run_lean("", "Demo.p", folder=Path(tmp)).status, status
                )

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_fresh_process_and_replay(self):
        with TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), tmp], check=True
            )
            report = check(tmp, reverse=True)
            self.assertEqual(report.status, "PROVED", report.diagnostics[-800:])
            self.assertFalse(report.reused)
            self.assertEqual([a.reused for a in report.artifacts], [True, True])
            self.assertNotIn("import AxiomHelper", report.source)
            self.assertNotIn("namespace AxiomHelper", report.source)
            binary = Path(tmp, report.artifacts[-1].module + ".olean")
            binary.write_bytes(b"damaged")
            repaired = check(tmp)
            self.assertEqual(repaired.status, "PROVED", repaired.diagnostics[-800:])
            self.assertEqual([a.reused for a in repaired.artifacts], [True, False])
        self.assertEqual(run_lean(report.source, "programCorrect").status, "PROVED")

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_failed_helper_never_published(self):
        with TemporaryDirectory() as tmp:
            bad = ax.helper(scalar(lambda x: x + 1), against=twice)
            report = ax.Session(artifact_dir=tmp).verify(
                scalar(lambda x: bad(x)), against=twice
            )
            self.assertEqual(report.status, "UNKNOWN")
            self.assertEqual(list(Path(tmp).glob("*.olean")), [])


if __name__ == "__main__":
    result = check(sys.argv[1])
    assert result.status == "PROVED", result.diagnostics[-1200:]
    assert [a.reused for a in result.artifacts] == [False, False]
