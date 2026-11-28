import json
import copy
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from skillforge.cli import _with_verified_status, main
from skillforge.models import Skill


class CliTests(unittest.TestCase):
    def test_demo_writes_complete_artifact_set(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "demo"
            with redirect_stdout(StringIO()):
                status = main(["demo", "--output", str(output)])

            self.assertEqual(status, 0)
            expected = {
                "candidates.json",
                "verification.json",
                "verified_skills.json",
                "evaluation.json",
                "report.md",
                "report.html",
            }
            self.assertEqual({path.name for path in output.iterdir()}, expected)

            candidates = json.loads((output / "candidates.json").read_text())
            published = json.loads((output / "verified_skills.json").read_text())
            evaluation = json.loads((output / "evaluation.json").read_text())
            self.assertEqual(len(candidates), 2)
            self.assertEqual(len(published), 1)
            self.assertEqual(published[0]["variant"], "current")
            self.assertEqual(
                {
                    name: result["success_rate"]
                    for name, result in evaluation["conditions"].items()
                },
                {
                    "no_library": 0.0,
                    "raw_trajectory": 0.0,
                    "unverified_skill": 0.0,
                    "verified_skill": 1.0,
                },
            )

    def test_staged_evaluation_rejects_duplicate_or_tampered_skill_artifacts(self):
        payload = {
            "id": "skill-a",
            "name": "Example",
            "app": "minicalc",
            "task": "enter_sum",
            "variant": "current",
            "description": "",
            "parameters": {},
            "preconditions": {"saved": False},
            "steps": [{"kind": "save", "args": {}}],
            "expected": {"saved": True},
            "source_trace_ids": ["trace-a"],
            "verified": False,
            "pass_rate": 0.0,
            "fingerprint": "candidate-fingerprint",
        }
        candidate = Skill.from_dict(payload)
        published = copy.deepcopy(candidate)
        published.verified = True
        published.pass_rate = 1.0
        self.assertTrue(_with_verified_status([candidate], [published])[0].verified)

        with self.assertRaisesRegex(ValueError, "duplicate candidate skill id"):
            _with_verified_status([candidate, copy.deepcopy(candidate)], [published])

        tampered = copy.deepcopy(published)
        tampered.steps[0].kind = "type_text"
        with self.assertRaisesRegex(ValueError, "does not match candidate behavior"):
            _with_verified_status([candidate], [tampered])


if __name__ == "__main__":
    unittest.main()
