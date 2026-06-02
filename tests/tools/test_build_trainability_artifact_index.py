import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.audit_training_eval_coverage import build_training_eval_coverage
from starVLA.tools.build_trainability_artifact_index import (
    FORMAT_VERSION,
    build_trainability_artifact_index,
    main,
)


class BuildTrainabilityArtifactIndexTest(unittest.TestCase):
    def test_index_payload_can_feed_training_eval_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            first = root / "first.json"
            second = root / "second.json"
            index = root / "index.json"
            entries = list(REPRODUCTION_PLAN)
            first.write_text(
                json.dumps(_trainability_payload((entry.dataset, entry.framework_name) for entry in entries[:13])),
                encoding="utf-8",
            )
            second.write_text(
                json.dumps(_trainability_payload((entry.dataset, entry.framework_name) for entry in entries[13:])),
                encoding="utf-8",
            )
            index.write_text(
                json.dumps(build_trainability_artifact_index((first.name, second.name))),
                encoding="utf-8",
            )

            report = build_training_eval_coverage(
                trainability_artifacts=(index,),
                required_trainability_scope="real_or_private_scratch",
            )

        self.assertEqual(report["summary"]["missing_reproduction_frameworks"], [])
        self.assertEqual(report["summary"]["trainable_reproduction_frameworks"], len(REPRODUCTION_PLAN))

    def test_cli_writes_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            first = root / "first.json"
            output = root / "index.json"
            first.write_text(
                json.dumps(_trainability_payload((("NAVSIM/OpenScene", "DrivingPDMPlanner"),))),
                encoding="utf-8",
            )

            exit_code = main(
                [
                    "--trainability-artifact",
                    str(first),
                    "--require-exists",
                    "--description",
                    "strict DWC real-manifest artifacts",
                    "--output",
                    str(output),
                ]
            )
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["summary"]["artifact_count"], 1)
        self.assertEqual(payload["description"], "strict DWC real-manifest artifacts")

    def test_require_exists_rejects_missing_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "missing.json"

            with self.assertRaises(FileNotFoundError):
                build_trainability_artifact_index((missing,), require_exists=True)


def _trainability_payload(rows: object) -> dict[str, object]:
    return {
        "format": "starvla_trainability_smoke_v1",
        "status": "pass",
        "rows": [
            {
                "dataset": dataset,
                "framework": framework,
                "device": "cuda",
                "finite": True,
                "backward_ok": True,
                "parameter_delta": 1e-4,
                "status": "pass",
                "manifest_path": f"/remote/workspace/starvla/{framework}/manifest.jsonl",
            }
            for dataset, framework in rows
        ],
    }


if __name__ == "__main__":
    unittest.main()
