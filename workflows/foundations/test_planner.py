"""Offline controls for the review ledger. Run from the repository root."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from workflows.foundations import team


class Planner(unittest.TestCase):
    def test_review_chain(self):
        team.levels()
        files = team.snapshot()
        for _, _, _, _, targets, _, _ in team.PLAN:
            for name in targets.split():
                files[name] = "integrated"
        with (
            TemporaryDirectory() as tmp,
            patch.object(team, "OUT", Path(tmp)),
            patch.object(team, "snapshot", return_value=files),
        ):
            store = team.OUT / "accepted"
            store.mkdir()
            for key in team.TASKS:
                with contextlib.redirect_stdout(io.StringIO()) as buf:
                    team.record_template(key)
                data = json.loads(buf.getvalue())
                record = store / f"{key}.json"
                record.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    team.approval(key, files)
                data.update(status="accepted", reviewer="test", evidence="test")
                if key == "core":
                    record.write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError, "independent"):
                        team.approval(key, files)
                    data["reviews"] = {"math": "run1", "design": "run2"}
                record.write_text(json.dumps(data))
                team.approval(key, files)
            # The coordinator owns the core even before creating a snapshot.
            with patch.object(team, "ROOT", Path(tmp)):
                with self.assertRaisesRegex(ValueError, "coordinator-owned"):
                    team.packet("trial", "core", False)
                with self.assertRaisesRegex(ValueError, "Missing integrated outputs"):
                    team.approval("lean", {})
            files["src/axiom/core/types.py"] = "changed"
            with self.assertRaisesRegex(ValueError, "core"):
                team.approval("release", files)
            team.approval("transfer", files)

    def test_snapshot(self):
        with (
            TemporaryDirectory(dir=team.ROOT) as tmp,
            patch.object(team, "OUT", Path(tmp)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            team.prepare("trial")
            self.assertTrue((team.OUT / "trial/inputs/docs/architecture.md").is_file())
            team.packet("trial", "contract", False)
            with self.assertRaises(ValueError):
                team.packet("trial", "core", False)
            (team.OUT / "trial/inputs/README.md").write_text("changed")
            with self.assertRaises(ValueError):
                team.packet("trial", "contract", False)
