import json
import tempfile
import unittest
from pathlib import Path

from starVLA.eval.official_benchmark_gates import build_official_benchmark_gates
from starVLA.eval.waymo_rfs_artifact import (
    FORMAT_VERSION,
    main,
    summarize_waymo_rfs_json,
)


class WaymoRFSArtifactTest(unittest.TestCase):
    def test_official_summary_promotes_waymo_gate_with_submission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            score_json = root / "waymo_score.json"
            submission = root / "waymo_submission.json"
            score_json.write_text(
                json.dumps(
                    {
                        "summary": {
                            "realism_factor_score": 0.742,
                            "scenario_count": 64,
                        }
                    }
                ),
                encoding="utf-8",
            )
            _write_valid_waymo_submission(submission)

            metrics = summarize_waymo_rfs_json(
                score_json,
                split="waymo_val",
                claim_scope="official",
                min_records=64,
            )
            metrics_path = root / "waymo_rfs_metrics.json"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            gate = build_official_benchmark_gates(
                waymo_rfs_path=metrics_path,
                waymo_submission_path=submission,
            )[1]

        self.assertEqual(metrics["format"], FORMAT_VERSION)
        self.assertEqual(metrics["metric_scope"], "official_waymo_rfs")
        self.assertEqual(metrics["records"], 64)
        self.assertTrue(gate.official_claim_ready)
        self.assertEqual(gate.primary_metric_name, "rfs")
        self.assertEqual(gate.primary_metric, 0.742)

    def test_smoke_summary_keeps_waymo_gate_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            score_json = root / "waymo_score.json"
            submission = root / "waymo_submission.json"
            score_json.write_text(json.dumps({"rfs": 0.742}), encoding="utf-8")
            _write_valid_waymo_submission(submission)

            metrics = summarize_waymo_rfs_json(
                score_json,
                split="waymo_smoke",
                claim_scope="smoke",
                max_records=1,
            )
            metrics_path = root / "waymo_rfs_metrics.json"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            gate = build_official_benchmark_gates(
                waymo_rfs_path=metrics_path,
                waymo_submission_path=submission,
            )[1]

        self.assertEqual(metrics["metric_scope"], "official_waymo_rfs_smoke")
        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "official_artifact_invalid")
        self.assertIn("smoke/capped", gate.issues[0])

    def test_bare_rfs_json_does_not_promote_waymo_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            rfs_path = root / "bare_rfs.json"
            submission = root / "waymo_submission.json"
            rfs_path.write_text(json.dumps({"rfs": 0.742, "records": 64}), encoding="utf-8")
            _write_valid_waymo_submission(submission)

            gate = build_official_benchmark_gates(
                waymo_rfs_path=rfs_path,
                waymo_submission_path=submission,
            )[1]

        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "official_artifact_invalid")
        self.assertIn("normalized starvla_waymo_rfs_artifact_v1", gate.issues[0])

    def test_official_summary_rejects_too_few_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            score_json = Path(tmp_dir) / "waymo_score.json"
            score_json.write_text(json.dumps({"rfs": 0.742, "records": 1}), encoding="utf-8")

            with self.assertRaises(ValueError):
                summarize_waymo_rfs_json(score_json, claim_scope="official", min_records=2)

    def test_cli_writes_normalized_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            score_json = root / "waymo_score.json"
            output_path = root / "waymo_metrics.json"
            score_json.write_text(json.dumps({"RFS": 0.742, "records": 4}), encoding="utf-8")

            exit_code = main(
                [
                    str(score_json),
                    "--split",
                    "waymo_val",
                    "--claim-scope",
                    "official",
                    "--min-records",
                    "4",
                    "--output",
                    str(output_path),
                ]
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["metric_scope"], "official_waymo_rfs")


def _write_valid_waymo_submission(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "format": "starvla_waymo_e2ed_submission_json_v1",
                "submission_type": "E2ED_SUBMISSION",
                "unique_method_name": "starvla_test",
                "prediction_waypoint_count": 20,
                "prediction_waypoint_dt_s": 0.25,
                "predictions": [
                    {
                        "submission_type": "E2ED_SUBMISSION",
                        "frame_name": "context-1",
                        "trajectory": {
                            "pos_x": [0.0] * 20,
                            "pos_y": [0.0] * 20,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    unittest.main()
