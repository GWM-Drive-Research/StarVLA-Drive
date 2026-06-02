import json
import tempfile
import unittest
from pathlib import Path

from starVLA.eval.official_benchmark_gates import (
    build_official_benchmark_gates,
    main,
    render_markdown_gates,
)
from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, SMOKE_OR_COMPATIBILITY


class OfficialBenchmarkGatesTest(unittest.TestCase):
    def test_default_gates_are_fixture_only_without_artifacts(self) -> None:
        gates = build_official_benchmark_gates()

        self.assertEqual([gate.benchmark for gate in gates], ["navsim", "waymo_e2e", "bench2drive", "nuscenes"])
        self.assertTrue(all(not gate.official_claim_ready for gate in gates))
        self.assertTrue(all(gate.claim_level == SMOKE_OR_COMPATIBILITY for gate in gates))
        self.assertEqual(gates[0].status, "official_artifact_missing")
        self.assertIn("NAVSIM PDMS/EPDMS metrics JSON", gates[0].required_artifacts)
        self.assertEqual(gates[-1].status, "debug_only")

    def test_navsim_metrics_artifact_promotes_official_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            metrics_path = Path(tmp_dir) / "navsim_metrics.json"
            metrics_path.write_text(
                json.dumps({"pdms": 91.3, "epdms": 86.8, "records": 128}),
                encoding="utf-8",
            )

            gate = build_official_benchmark_gates(navsim_metrics_path=metrics_path)[0]

        self.assertTrue(gate.official_claim_ready)
        self.assertEqual(gate.claim_level, OFFICIAL_REPRODUCTION)
        self.assertEqual(gate.metric_scope, "official_navsim")
        self.assertEqual(gate.primary_metric_name, "pdms")
        self.assertEqual(gate.primary_metric, 91.3)
        self.assertEqual(gate.status, "official_metric_ready")

    def test_waymo_submission_without_rfs_stays_metric_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            submission_path = Path(tmp_dir) / "waymo_submission.json"
            _write_valid_waymo_submission(submission_path)

            gate = build_official_benchmark_gates(waymo_submission_path=submission_path)[1]

        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "submission_ready_metric_pending")
        self.assertEqual(gate.primary_metric_name, "rfs")
        self.assertIsNone(gate.primary_metric)
        self.assertIn("official Waymo RFS score JSON", gate.required_artifacts)

    def test_invalid_waymo_submission_json_is_not_submission_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            submission_path = Path(tmp_dir) / "waymo_submission.json"
            submission_path.write_text(json.dumps({"submission_type": "E2ED_SUBMISSION"}), encoding="utf-8")

            gate = build_official_benchmark_gates(waymo_submission_path=submission_path)[1]

        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "submission_artifact_invalid")
        self.assertTrue(any("predictions" in issue for issue in gate.issues), gate.issues)

    def test_waymo_rfs_artifact_promotes_official_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            rfs_path = Path(tmp_dir) / "waymo_rfs.json"
            submission_path = Path(tmp_dir) / "waymo_submission.bin"
            rfs_path.write_text(
                json.dumps(
                    {
                        "format": "starvla_waymo_rfs_artifact_v1",
                        "benchmark": "waymo_e2e",
                        "metric_scope": "official_waymo_rfs",
                        "claim_scope": "official",
                        "source_format": "waymo_e2ed_rfs_json",
                        "rfs": 0.742,
                        "records": 64,
                        "official_min_records": 1,
                    }
                ),
                encoding="utf-8",
            )
            submission_path.write_bytes(b"official-submission-placeholder")

            gate = build_official_benchmark_gates(
                waymo_rfs_path=rfs_path,
                waymo_submission_path=submission_path,
            )[1]

        self.assertTrue(gate.official_claim_ready)
        self.assertEqual(gate.claim_level, OFFICIAL_REPRODUCTION)
        self.assertEqual(gate.metric_scope, "official_waymo_rfs")
        self.assertEqual(gate.primary_metric_name, "rfs")
        self.assertEqual(gate.primary_metric, 0.742)

    def test_waymo_rfs_without_submission_stays_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            rfs_path = Path(tmp_dir) / "waymo_rfs.json"
            rfs_path.write_text(
                json.dumps(
                    {
                        "format": "starvla_waymo_rfs_artifact_v1",
                        "benchmark": "waymo_e2e",
                        "metric_scope": "official_waymo_rfs",
                        "claim_scope": "official",
                        "source_format": "waymo_e2ed_rfs_json",
                        "rfs": 0.742,
                        "records": 64,
                    }
                ),
                encoding="utf-8",
            )

            gate = build_official_benchmark_gates(waymo_rfs_path=rfs_path)[1]

        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.claim_level, SMOKE_OR_COMPATIBILITY)
        self.assertEqual(gate.status, "submission_artifact_missing")
        self.assertIn("submission artifact is missing", gate.issues[0])

    def test_bench2drive_closed_loop_artifact_promotes_official_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            score_path = root / "bench2drive_score.json"
            control_path = root / "bench2drive_control.jsonl"
            score_path.write_text(
                json.dumps(
                    {
                        "format": "starvla_bench2drive_score_artifact_v1",
                        "benchmark": "bench2drive",
                        "metric_scope": "official_bench2drive_closed_loop",
                        "claim_scope": "official",
                        "source_format": "bench2drive_carla_closed_loop_json",
                        "driving_score": 0.55,
                        "route_completion": 0.8,
                        "infraction_score": 0.69,
                        "routes": 2,
                    }
                ),
                encoding="utf-8",
            )
            _write_valid_bench2drive_control(control_path)

            gate = build_official_benchmark_gates(
                bench2drive_score_path=score_path,
                bench2drive_control_path=control_path,
            )[2]

        self.assertTrue(gate.official_claim_ready)
        self.assertEqual(gate.metric_scope, "official_bench2drive_closed_loop")
        self.assertEqual(gate.primary_metric_name, "driving_score")
        self.assertEqual(gate.primary_metric, 0.55)
        self.assertIn("bench2drive_control_export", gate.artifact_paths)

    def test_bench2drive_score_without_control_export_stays_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            score_path = Path(tmp_dir) / "bench2drive_score.json"
            score_path.write_text(
                json.dumps(
                    {
                        "format": "starvla_bench2drive_score_artifact_v1",
                        "benchmark": "bench2drive",
                        "metric_scope": "official_bench2drive_closed_loop",
                        "claim_scope": "official",
                        "source_format": "bench2drive_carla_closed_loop_json",
                        "driving_score": 0.55,
                        "route_completion": 0.8,
                        "infraction_score": 0.69,
                        "routes": 2,
                    }
                ),
                encoding="utf-8",
            )

            gate = build_official_benchmark_gates(bench2drive_score_path=score_path)[2]

        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "control_artifact_missing")
        self.assertTrue(any("control export" in issue for issue in gate.issues), gate.issues)

    def test_bench2drive_score_with_invalid_control_export_stays_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            score_path = root / "bench2drive_score.json"
            control_path = root / "bench2drive_control.jsonl"
            score_path.write_text(
                json.dumps(
                    {
                        "format": "starvla_bench2drive_score_artifact_v1",
                        "benchmark": "bench2drive",
                        "metric_scope": "official_bench2drive_closed_loop",
                        "claim_scope": "official",
                        "source_format": "bench2drive_carla_closed_loop_json",
                        "driving_score": 0.55,
                        "route_completion": 0.8,
                        "infraction_score": 0.69,
                        "routes": 2,
                    }
                ),
                encoding="utf-8",
            )
            control_path.write_text(json.dumps({"format": "wrong"}) + "\n", encoding="utf-8")

            gate = build_official_benchmark_gates(
                bench2drive_score_path=score_path,
                bench2drive_control_path=control_path,
            )[2]

        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "control_artifact_invalid")
        self.assertTrue(any("invalid format" in issue for issue in gate.issues), gate.issues)

    def test_bare_bench2drive_score_does_not_promote_official_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            score_path = Path(tmp_dir) / "bench2drive_score.json"
            score_path.write_text(json.dumps({"driving_score": 0.55, "route_completion": 0.8}), encoding="utf-8")

            gate = build_official_benchmark_gates(bench2drive_score_path=score_path)[2]

        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "official_artifact_invalid")
        self.assertIn("normalized starvla_bench2drive_score_artifact_v1", gate.issues[0])

    def test_bench2drive_control_export_without_score_stays_metric_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            control_path = Path(tmp_dir) / "bench2drive_controls.jsonl"
            control_path.write_text(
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

            gate = build_official_benchmark_gates(bench2drive_control_path=control_path)[2]

        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "closed_loop_runtime_ready_metric_pending")
        self.assertEqual(gate.records, 1)
        self.assertEqual(gate.metrics["metric_scope"], "closed_loop_control_export_schema")
        self.assertIn("bench2drive_control_export", gate.artifact_paths)

    def test_invalid_artifact_is_reported_without_promoting_claim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            metrics_path = Path(tmp_dir) / "navsim_metrics.json"
            metrics_path.write_text(json.dumps({"records": 128}), encoding="utf-8")

            gate = build_official_benchmark_gates(navsim_metrics_path=metrics_path)[0]

        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "official_artifact_invalid")
        self.assertIn("missing one of expected metrics", gate.issues[0])

    def test_tiny_navsim_artifact_is_not_an_official_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            metrics_path = Path(tmp_dir) / "navsim_metrics.json"
            metrics_path.write_text(json.dumps({"pdms": 1.0, "records": 1, "valid_records": 1}), encoding="utf-8")

            gate = build_official_benchmark_gates(navsim_metrics_path=metrics_path)[0]

        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "official_artifact_invalid")
        self.assertIn("too few valid rows", gate.issues[0])

    def test_empty_or_directory_artifact_path_stays_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            empty_path_gate = build_official_benchmark_gates(navsim_metrics_path="")[0]
            directory_gate = build_official_benchmark_gates(navsim_metrics_path=Path(tmp_dir))[0]

        self.assertFalse(empty_path_gate.official_claim_ready)
        self.assertEqual(empty_path_gate.status, "official_artifact_missing")
        self.assertEqual(empty_path_gate.issues, ())
        self.assertEqual(empty_path_gate.artifact_paths, {})
        self.assertFalse(directory_gate.official_claim_ready)
        self.assertEqual(directory_gate.status, "official_artifact_missing")
        self.assertIn("artifact path is not a file", directory_gate.issues[0])

    def test_markdown_and_cli_report_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            navsim_metrics = root / "navsim_metrics.json"
            output_json = root / "gates.json"
            output_md = root / "gates.md"
            navsim_metrics.write_text(json.dumps({"pdms": 1.0, "records": 128}), encoding="utf-8")

            exit_code = main(
                [
                    "--navsim-metrics",
                    str(navsim_metrics),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["summary"]["official_ready"], 1)
        self.assertEqual(payload["summary"]["official_pending"], 3)
        self.assertIn("NAVSIM/OpenScene", markdown)
        self.assertIn("official_metric_ready", markdown)
        table = render_markdown_gates(build_official_benchmark_gates())
        self.assertIn("| Dataset | Benchmark | Official Ready |", table)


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
