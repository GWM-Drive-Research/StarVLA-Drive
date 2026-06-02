import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.audit_official_blockers import (
    FORMAT_VERSION,
    build_official_blocker_preflight,
    main,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


class AuditOfficialBlockersTest(unittest.TestCase):
    def test_waymo_reports_submission_proto_and_rfs_blockers_separately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            waymo_root = root / "waymo"
            _touch(waymo_root / "training_202504031202.tfrecord-00000-of-00263")
            _touch(waymo_root / "val_202504211843.tfrecord-00000-of-00093")
            submission = root / "waymo_submission.json"
            submission.write_text(json.dumps({"submission_type": "E2ED_SUBMISSION"}), encoding="utf-8")

            report = build_official_blocker_preflight(
                env={
                    "DWC_WAYMO_E2E_ROOT": str(waymo_root),
                    "WAYMO_SUBMISSION_ARTIFACT": str(submission),
                },
                installed_modules={
                    "tensorflow",
                    "waymo_open_dataset",
                    "waymo_open_dataset.protos.end_to_end_driving_data_pb2",
                    "google.protobuf",
                },
            )

        waymo = _gate(report, "waymo_official_rfs")
        self.assertEqual(waymo["status"], "runtime_blocked")
        self.assertIn("missing_waymo_e2e_submission_proto", waymo["blockers"])
        self.assertIn("missing_waymo_rfs_artifact", waymo["blockers"])
        self.assertTrue(waymo["evidence"]["train_val_tfrecords_ready"])
        self.assertTrue(waymo["evidence"]["submission_artifact_exists"])

    def test_waymo_submission_proto_and_submission_without_rfs_is_metric_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            waymo_root = root / "waymo"
            _touch(waymo_root / "training_202504031202.tfrecord-00000-of-00263")
            _touch(waymo_root / "val_202504211843.tfrecord-00000-of-00093")
            submission = root / "waymo_submission.bin"
            submission.write_bytes(b"submission")

            report = build_official_blocker_preflight(
                env={
                    "DWC_WAYMO_E2E_ROOT": str(waymo_root),
                    "WAYMO_SUBMISSION_ARTIFACT": str(submission),
                },
                installed_modules={
                    "tensorflow",
                    "waymo_open_dataset",
                    "waymo_open_dataset.protos.end_to_end_driving_data_pb2",
                    "waymo_open_dataset.protos.end_to_end_driving_submission_pb2",
                    "google.protobuf",
                },
            )

        waymo = _gate(report, "waymo_official_rfs")
        self.assertEqual(waymo["status"], "metric_pending")
        self.assertEqual(waymo["blockers"], ["missing_waymo_rfs_artifact"])
        self.assertTrue(waymo["evidence"]["submission_artifact_ready"])

    def test_waymo_invalid_submission_json_is_not_runtime_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            waymo_root = root / "waymo"
            _touch(waymo_root / "training_202504031202.tfrecord-00000-of-00263")
            submission = root / "waymo_submission.json"
            submission.write_text(json.dumps({"submission_type": "E2ED_SUBMISSION"}), encoding="utf-8")

            report = build_official_blocker_preflight(
                env={
                    "DWC_WAYMO_E2E_ROOT": str(waymo_root),
                    "WAYMO_SUBMISSION_ARTIFACT": str(submission),
                },
                installed_modules={
                    "tensorflow",
                    "waymo_open_dataset",
                    "waymo_open_dataset.protos.end_to_end_driving_data_pb2",
                    "waymo_open_dataset.protos.end_to_end_driving_submission_pb2",
                    "google.protobuf",
                },
            )

        waymo = _gate(report, "waymo_official_rfs")
        self.assertEqual(waymo["status"], "artifact_blocked")
        self.assertIn("invalid_waymo_submission_artifact", waymo["blockers"])
        self.assertFalse(waymo["evidence"]["submission_artifact_ready"])

    def test_waymo_bare_rfs_artifact_is_invalid_until_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            waymo_root = root / "waymo"
            _touch(waymo_root / "training_202504031202.tfrecord-00000-of-00263")
            submission = root / "waymo_submission.bin"
            rfs = root / "waymo_rfs.json"
            submission.write_bytes(b"submission")
            rfs.write_text(json.dumps({"rfs": 0.742, "records": 64}), encoding="utf-8")

            report = build_official_blocker_preflight(
                env={
                    "DWC_WAYMO_E2E_ROOT": str(waymo_root),
                    "WAYMO_SUBMISSION_ARTIFACT": str(submission),
                    "WAYMO_RFS_ARTIFACT": str(rfs),
                },
                installed_modules={
                    "tensorflow",
                    "waymo_open_dataset",
                    "waymo_open_dataset.protos.end_to_end_driving_data_pb2",
                    "waymo_open_dataset.protos.end_to_end_driving_submission_pb2",
                    "google.protobuf",
                },
            )

        waymo = _gate(report, "waymo_official_rfs")
        self.assertEqual(waymo["status"], "metric_pending")
        self.assertIn("invalid_waymo_rfs_artifact", waymo["blockers"])
        self.assertTrue(
            any("starvla_waymo_rfs_artifact_v1" in blocker for blocker in waymo["blockers"]),
            waymo["blockers"],
        )

    def test_bench2drive_control_export_without_carla_runtime_is_runtime_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            control = root / "control.jsonl"
            control.write_text(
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

            report = build_official_blocker_preflight(
                env={
                    "BENCH2DRIVE_CONTROL_EXPORT": str(control),
                },
                installed_modules=set(),
            )

        gate = _gate(report, "bench2drive_carla_closed_loop")
        self.assertEqual(gate["status"], "runtime_blocked")
        self.assertIn("missing_carla_runtime", gate["blockers"])
        self.assertIn("missing_bench2drive_runtime", gate["blockers"])
        self.assertIn("missing_bench2drive_score_artifact", gate["blockers"])
        self.assertTrue(gate["evidence"]["control_export_ready"])

    def test_bench2drive_valid_runtime_without_score_is_metric_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            control = root / "control.jsonl"
            bench_root = root / "Bench2Drive"
            carla_root = root / "CARLA"
            bench_root.mkdir()
            carla_root.mkdir()
            control.write_text(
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

            report = build_official_blocker_preflight(
                env={
                    "BENCH2DRIVE_CONTROL_EXPORT": str(control),
                    "BENCH2DRIVE_ROOT": str(bench_root),
                    "CARLA_ROOT": str(carla_root),
                },
                installed_modules=set(),
            )

        gate = _gate(report, "bench2drive_carla_closed_loop")
        self.assertEqual(gate["status"], "metric_pending")
        self.assertEqual(gate["blockers"], ["missing_bench2drive_score_artifact"])

    def test_bench2drive_score_without_control_reports_control_blocker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            bench_root = root / "Bench2Drive"
            carla_root = root / "CARLA"
            score = root / "bench2drive_score.json"
            bench_root.mkdir()
            carla_root.mkdir()
            score.write_text(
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

            report = build_official_blocker_preflight(
                env={
                    "BENCH2DRIVE_SCORE_ARTIFACT": str(score),
                    "BENCH2DRIVE_ROOT": str(bench_root),
                    "CARLA_ROOT": str(carla_root),
                },
                installed_modules=set(),
            )

        gate = _gate(report, "bench2drive_carla_closed_loop")
        self.assertEqual(gate["status"], "artifact_blocked")
        self.assertIn("missing_or_invalid_bench2drive_control_export", gate["blockers"])
        self.assertNotIn("missing_bench2drive_score_artifact", gate["blockers"])

    def test_av2_and_kitti360_standard_roots_are_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            av2 = root / "av2"
            kitti = root / "kitti360"
            _touch(av2 / "sensor" / "train" / "log-1" / "sample.json")
            _touch(kitti / "data" / "fallback.npy")

            report = build_official_blocker_preflight(
                env={
                    "DWC_AV2_ROOT": str(av2),
                    "DWC_KITTI360_ROOT": str(kitti),
                    "PY123D_PYTHON": "python3",
                },
                installed_modules=set(),
            )

        av2_gate = _gate(report, "av2_standard_sensor_root")
        kitti_gate = _gate(report, "kitti360_standard_raw_root")
        self.assertEqual(av2_gate["status"], "ready")
        self.assertEqual(av2_gate["blockers"], [])
        self.assertEqual(kitti_gate["status"], "data_blocked")
        self.assertIn("missing_kitti360_standard_dir:data_2d_raw", kitti_gate["blockers"])
        self.assertIn("non_standard_kitti360_fallback_data_dir", kitti_gate["blockers"])

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output_json = root / "official_blockers.json"
            output_md = root / "official_blockers.md"

            exit_code = main(
                [
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertIn("Waymo E2E/WOD-E2E", markdown)
        self.assertIn("bench2drive_carla_closed_loop", markdown)


def _gate(report: dict[str, object], gate_id: str) -> dict[str, object]:
    gates = report["gates"]
    assert isinstance(gates, list)
    for gate in gates:
        if gate["gate_id"] == gate_id:
            return gate
    raise AssertionError(gate_id)


if __name__ == "__main__":
    unittest.main()
