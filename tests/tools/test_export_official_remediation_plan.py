import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.export_official_remediation_plan import (
    FORMAT_VERSION,
    build_official_remediation_plan,
    main,
)


class ExportOfficialRemediationPlanTest(unittest.TestCase):
    def test_waymo_runtime_and_rfs_blockers_generate_ordered_steps(self) -> None:
        report = build_official_remediation_plan(
            _blockers_payload(
                [
                    {
                        "gate_id": "waymo_official_rfs",
                        "dataset": "Waymo E2E/WOD-E2E",
                        "status": "runtime_blocked",
                        "blockers": [
                            "missing_waymo_e2e_data_proto",
                            "missing_waymo_e2e_submission_proto",
                            "missing_waymo_rfs_artifact",
                        ],
                    }
                ]
            )
        )

        self.assertEqual(report["format"], FORMAT_VERSION)
        self.assertEqual(report["summary"]["remediation_steps"], 2)
        self.assertEqual([step["step_id"] for step in report["steps"]], ["W0-waymo-sdk-runtime", "W1-waymo-rfs"])
        self.assertEqual(report["steps"][0]["phase"], "runtime")
        self.assertIn("DiffusionLTFPlanner", report["steps"][0]["affected_frameworks"])
        self.assertIn("waymo_open_dataset.protos.end_to_end_driving_submission_pb2", report["steps"][0]["done_check"][0])
        self.assertIn("WAYMO_RFS_ARTIFACT", " ".join(report["steps"][1]["commands"]))
        self.assertIn("starVLA.eval.waymo_rfs_artifact", " ".join(report["steps"][1]["commands"]))

    def test_bench2drive_runtime_and_score_generate_separate_steps(self) -> None:
        report = build_official_remediation_plan(
            _blockers_payload(
                [
                    {
                        "gate_id": "bench2drive_carla_closed_loop",
                        "dataset": "Bench2Drive",
                        "status": "runtime_blocked",
                        "blockers": [
                            "missing_carla_runtime",
                            "missing_bench2drive_runtime",
                            "missing_bench2drive_score_artifact",
                        ],
                    }
                ]
            )
        )

        self.assertEqual(
            [step["step_id"] for step in report["steps"]],
            ["B0-bench2drive-runtime", "B1-bench2drive-score"],
        )
        self.assertIn("UniDriveVLACompat", report["steps"][0]["affected_frameworks"])
        self.assertIn("CARLA_ROOT", " ".join(report["steps"][0]["commands"]))
        self.assertIn("bench2drive_score_artifact", " ".join(report["steps"][1]["commands"]))
        self.assertIn("BENCH2DRIVE_CONTROL_EXPORT", " ".join(report["steps"][1]["expected_artifacts"]))
        self.assertIn("control export validates", " ".join(report["steps"][1]["done_check"]))

    def test_p2_standard_roots_generate_data_steps(self) -> None:
        report = build_official_remediation_plan(
            _blockers_payload(
                [
                    {
                        "gate_id": "av2_standard_sensor_root",
                        "dataset": "Argoverse 2",
                        "status": "data_blocked",
                        "blockers": ["missing_av2_standard_sensor_split"],
                    },
                    {
                        "gate_id": "kitti360_standard_raw_root",
                        "dataset": "KITTI-360",
                        "status": "data_blocked",
                        "blockers": [
                            "missing_kitti360_standard_dir:data_2d_raw",
                            "non_standard_kitti360_fallback_data_dir",
                        ],
                    },
                ]
            )
        )

        step_ids = [step["step_id"] for step in report["steps"]]
        self.assertIn("P2-av2-standard-root", step_ids)
        self.assertIn("P2-kitti360-standard-root", step_ids)
        av2_step = _step(report, "P2-av2-standard-root")
        kitti_step = _step(report, "P2-kitti360-standard-root")
        self.assertIn("DWC_AV2_ROOT", " ".join(av2_step["commands"]))
        self.assertIn("DWC_KITTI360_ROOT", " ".join(kitti_step["commands"]))
        self.assertEqual(kitti_step["phase"], "data")

    def test_ready_gate_is_reported_without_remediation_step(self) -> None:
        report = build_official_remediation_plan(
            _blockers_payload(
                [
                    {
                        "gate_id": "navsim_official_pdms",
                        "dataset": "NAVSIM/OpenScene",
                        "status": "ready",
                        "blockers": [],
                    }
                ]
            )
        )

        self.assertEqual(report["summary"]["ready_gates"], 1)
        self.assertEqual(report["summary"]["remediation_steps"], 0)
        self.assertEqual(report["ready_gates"][0]["gate_id"], "navsim_official_pdms")

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            blockers = root / "official_blockers.json"
            output_json = root / "remediation.json"
            output_md = root / "remediation.md"
            blockers.write_text(
                json.dumps(
                    _blockers_payload(
                        [
                            {
                                "gate_id": "waymo_official_rfs",
                                "dataset": "Waymo E2E/WOD-E2E",
                                "status": "runtime_blocked",
                                "blockers": ["missing_waymo_e2e_submission_proto"],
                            }
                        ]
                    )
                ),
                encoding="utf-8",
            )

            exit_code = main(
                [
                    "--official-blockers",
                    str(blockers),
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
        self.assertIn("W0-waymo-sdk-runtime", markdown)


def _blockers_payload(gates: list[dict[str, object]]) -> dict[str, object]:
    return {
        "format": "starvla_official_blockers_v1",
        "summary": {"gates": len(gates), "ready": 0, "metric_pending": 0, "blocked": len(gates), "blockers": 0},
        "gates": gates,
    }


def _step(report: dict[str, object], step_id: str) -> dict[str, object]:
    steps = report["steps"]
    assert isinstance(steps, list)
    for step in steps:
        if step["step_id"] == step_id:
            return step
    raise AssertionError(step_id)


if __name__ == "__main__":
    unittest.main()
