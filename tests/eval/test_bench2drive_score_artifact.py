import json
import tempfile
import unittest
from pathlib import Path

from starVLA.eval.bench2drive_score_artifact import (
    FORMAT_VERSION,
    main,
    summarize_bench2drive_score_json,
)
from starVLA.eval.official_benchmark_gates import build_official_benchmark_gates


class Bench2DriveScoreArtifactTest(unittest.TestCase):
    def test_smoke_summary_keeps_official_claim_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            score_json = root / "bench2drive_score.json"
            score_json.write_text(
                json.dumps(
                    {
                        "driving_score": 0.55,
                        "route_completion": 0.8,
                        "infraction_score": 0.69,
                    }
                ),
                encoding="utf-8",
            )

            metrics = summarize_bench2drive_score_json(
                score_json,
                split="route_smoke",
                claim_scope="smoke",
                max_routes=1,
            )
            metrics_path = root / "bench2drive_metrics.json"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            gate = build_official_benchmark_gates(bench2drive_score_path=metrics_path)[2]

        self.assertEqual(metrics["format"], FORMAT_VERSION)
        self.assertEqual(metrics["metric_scope"], "official_bench2drive_closed_loop_smoke")
        self.assertEqual(metrics["records"], 1)
        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "official_artifact_invalid")
        self.assertIn("smoke/capped", gate.issues[0])

    def test_official_summary_promotes_bench2drive_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            score_json = root / "bench2drive_score.json"
            control_path = root / "bench2drive_control.jsonl"
            score_json.write_text(
                json.dumps(
                    {
                        "summary": {
                            "driving score": 0.55,
                            "route completion": 0.8,
                            "infraction score": 0.69,
                            "success_rate": 0.42,
                            "routes": 2,
                        }
                    }
                ),
                encoding="utf-8",
            )

            metrics = summarize_bench2drive_score_json(
                score_json,
                split="bench2drive_val",
                claim_scope="official",
                min_routes=2,
            )
            metrics_path = root / "bench2drive_metrics.json"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            _write_valid_bench2drive_control(control_path)
            gate = build_official_benchmark_gates(
                bench2drive_score_path=metrics_path,
                bench2drive_control_path=control_path,
            )[2]

        self.assertEqual(metrics["metric_scope"], "official_bench2drive_closed_loop")
        self.assertEqual(metrics["records"], 2)
        self.assertEqual(metrics["success_rate"], 0.42)
        self.assertTrue(gate.official_claim_ready)
        self.assertEqual(gate.primary_metric_name, "driving_score")
        self.assertEqual(gate.primary_metric, 0.55)

    def test_official_summary_rejects_too_few_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            score_json = Path(tmp_dir) / "bench2drive_score.json"
            score_json.write_text(
                json.dumps(
                    {
                        "driving_score": 0.55,
                        "route_completion": 0.8,
                        "infraction_score": 0.69,
                        "routes": 1,
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                summarize_bench2drive_score_json(
                    score_json,
                    claim_scope="official",
                    min_routes=2,
                )

    def test_missing_required_closed_loop_metric_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            score_json = Path(tmp_dir) / "bench2drive_score.json"
            score_json.write_text(json.dumps({"driving_score": 0.55, "routes": 1}), encoding="utf-8")

            with self.assertRaises(ValueError):
                summarize_bench2drive_score_json(score_json, claim_scope="official")

    def test_cli_writes_normalized_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            score_json = root / "bench2drive_score.json"
            output_path = root / "bench2drive_metrics.json"
            score_json.write_text(
                json.dumps(
                    {
                        "driving_score": 0.55,
                        "route_completion": 0.8,
                        "infraction_score": 0.69,
                    }
                ),
                encoding="utf-8",
            )

            exit_code = main(
                [
                    str(score_json),
                    "--split",
                    "route_smoke",
                    "--claim-scope",
                    "smoke",
                    "--max-routes",
                    "1",
                    "--output",
                    str(output_path),
                ]
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["metric_scope"], "official_bench2drive_closed_loop_smoke")


def _write_valid_bench2drive_control(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "format": "starvla_bench2drive_control_jsonl_v1",
                "dataset": "bench2drive",
                "scene_id": "route-1",
                "sample_id": "route-1_00001",
                "route_id": "route-1",
                "control": {
                    "steer": 0.0,
                    "throttle": 0.1,
                    "brake": 0.0,
                    "target_speed_mps": 2.0,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    unittest.main()
