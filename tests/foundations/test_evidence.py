"""Evidence must retain the scope and provenance of the original check."""

import json
import os
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import axiom as ax
from axiom.core import REAL, Var
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from examples.pipeline import check


@ax.spec
def third(x: ax.Real):
    return x / 3


@ax.implements(third)
def rounded(x):
    return x / 3


@ax.spec
def identity(x: ax.Real):
    return x


@ax.implements(identity)
def wrong(x):
    return x + 1


class Evidence(unittest.TestCase):
    def test_unsupported(self):
        @ax.implements(identity)
        def branch(x):
            if x:
                return x
            return 0

        record = ax.evidence(ax.verify(branch))
        self.assertEqual(record["status"], "UNSUPPORTED")
        self.assertTrue(record["diagnostics"])
        self.assertIsNone(record["replay"])
        self.assertIsNone(record["axioms"])

    def test_separate_steps(self):
        child = ax.Report("PROVED", "child", "")
        report = ax.Report(
            "PROVED", "root", "", steps=(child,), dependencies=(("first", "PROVED"),)
        )
        with TemporaryDirectory() as tmp:
            manifest = ax.write_evidence(report, tmp)
            data = json.loads(manifest.read_text())
            self.assertEqual(data["composition"], "separate")
            self.assertEqual(data["steps"][0]["status"], "PROVED")
            self.assertEqual(ax.write_evidence(report, tmp), manifest)
            path = Path(tmp, data["steps"][0]["replay"]["file"])
            self.assertEqual(path.read_text(), "child")
            path.write_text("changed")
            with self.assertRaises(ValueError):
                ax.write_evidence(report, tmp)
            self.assertEqual(path.read_text(), "changed")

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_numerical_failure(self):
        with patch(
            "axiom.tools.numerics.verify", return_value=ax.Report("PROVED", "", "")
        ):
            audit = ax.audit(rounded, [(3.0,), (1.0,), (6.0,)], rtol=0)
        record = ax.evidence(audit)
        self.assertNotIn("status", record)
        self.assertEqual(record["checked"], 2)
        self.assertEqual(record["formal"]["status"], "PROVED")
        case = record["last_case"]
        self.assertEqual(case["status"], "FAILED")
        self.assertEqual(case["expected"], "1/3")
        self.assertEqual(case["inputs"], [1.0])
        self.assertEqual(case["rtol"], "0")
        self.assertNotIn("replay", case)
        json.dumps(record, allow_nan=False)

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_snapshot(self):
        import numpy as np

        @ax.spec
        def vec(x: ax.Vector[2]):
            return x

        @ax.implements(vec)
        def copy(x):
            return x

        x = np.array([1.0, 2.0])
        report = ax.check_numerics(copy, x)
        x[:] = 0
        record = ax.evidence(report)
        self.assertEqual(record["inputs"], [[1.0, 2.0]])
        self.assertEqual(record["status"], "PASSED")
        self.assertEqual(record["scope"], "single_input")


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class LeanEvidence(unittest.TestCase):
    def test_program(self):
        inputs = (Var("x", REAL),)
        pos = capture(lambda x: x > 0, inputs)
        spec = capture(lambda x: 2 * x, inputs)
        twice = ax.helper(capture(lambda x: x + x, inputs), against=spec, requires=pos)
        caller = capture(lambda x: twice(x), inputs)
        with TemporaryDirectory() as tmp:
            session = ax.Session(artifact_dir=tmp)
            proof = session.verify(caller, against=spec, requires=pos)
            self.assertEqual(proof.status, "PROVED", proof.diagnostics[-900:])
            warm = session.verify(caller, against=spec, requires=pos)
            with patch.dict(os.environ, AXIOM_LEAN_PROJECT="missing"):
                manifest = ax.write_evidence(warm, tmp)
                record = json.loads(manifest.read_text())
            self.assertTrue(record["reused"])
            self.assertEqual(
                ax.evidence(proof)["context_sha256"], record["context_sha256"]
            )
            self.assertTrue(record["context_sha256"])
            self.assertEqual(record["composition"], "lean")
            self.assertEqual(record["theorem"], "programCorrect")
            self.assertIsNotNone(record["axioms"])
            self.assertEqual(len(record["artifacts"]), 1)
            self.assertIn("x0", record["assumptions"][0])
            self.assertEqual(
                record["dependencies"][0]["assumptions"], record["assumptions"]
            )
            replay = record["replay"]
            data = Path(tmp, replay["file"]).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), replay["sha256"])
            self.assertNotEqual(replay["sha256"], record["checked_source_sha256"])
        self.assertEqual(run_lean(data.decode(), record["theorem"]).status, "PROVED")

    def test_refutation(self):
        record = ax.evidence(ax.verify(wrong))
        self.assertEqual(record["status"], "REFUTED")
        self.assertEqual(record["counterexample"], {"x": 1})
        self.assertEqual(record["theorem"], "witness")
        self.assertEqual(record["checked_source_sha256"], record["replay"]["sha256"])

    def test_conditional(self):
        report = check(ax.Session(), None)
        record = ax.evidence(report)
        self.assertEqual(record["status"], "CONDITIONAL")
        self.assertEqual(record["steps"][0]["proof"]["status"], "ASSUMED")
        self.assertEqual(record["steps"][-1]["dependencies"], ["encode", "decode"])
        self.assertEqual(len(record["steps"][-1]["proof"]["assumptions"]), 2)
