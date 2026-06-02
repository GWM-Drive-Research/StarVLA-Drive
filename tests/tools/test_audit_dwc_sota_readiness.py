import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.audit_dwc_sota_readiness import (
    FORMAT_VERSION,
    build_dwc_sota_readiness,
    main,
)


class AuditDwcSotaReadinessTest(unittest.TestCase):
    def test_real_trainability_and_official_gates_are_kept_separate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trainability_path = root / "trainability.json"
            official_path = root / "official.json"
            trainability_path.write_text(
                json.dumps(_trainability_payload((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN)),
                encoding="utf-8",
            )
            official_path.write_text(json.dumps(_official_payload()), encoding="utf-8")

            report = build_dwc_sota_readiness(
                trainability_artifacts=(trainability_path,),
                official_gates_artifact=official_path,
            )

        self.assertEqual(report["format"], FORMAT_VERSION)
        self.assertEqual(report["summary"]["real_trainable_frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(report["summary"]["official_ready_gates"], 1)
        self.assertEqual(report["summary"]["sota_claim_ready_frameworks"], 0)
        navsim = _row(report, "DrivingPDMPlanner")
        self.assertEqual(navsim["trainability_status"], "real_trainable")
        self.assertEqual(navsim["comparison_status"], "official_metric_comparable")
        self.assertEqual(navsim["sota_claim_status"], "not_sota_smoke_or_compatibility")
        waymo = _row(report, "DiffusionLTFPlanner")
        self.assertEqual(waymo["comparison_status"], "schema_ready_metric_pending")
        self.assertIn("official_metric_pending:submission_ready_metric_pending", waymo["blockers"])

    def test_missing_real_trainability_blocks_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability_path = Path(tmp_dir) / "trainability.json"
            trainability_path.write_text(
                json.dumps(_trainability_payload((("NAVSIM/OpenScene", "DrivingPDMPlanner"),))),
                encoding="utf-8",
            )

            report = build_dwc_sota_readiness(trainability_artifacts=(trainability_path,))

        missing = _row(report, "DiffusionLTFPlanner")
        self.assertEqual(missing["trainability_status"], "missing_real_trainability")
        self.assertEqual(missing["comparison_status"], "not_comparable_trainability_missing")
        self.assertIn("missing_real_trainability", missing["blockers"])

    def test_dataset_rows_preserve_base_smoke_trainability_without_planned_frameworks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability_path = Path(tmp_dir) / "trainability.json"
            trainability_path.write_text(
                json.dumps(_trainability_payload((("PandaSet", "DrivingTrajectorySmoke"),))),
                encoding="utf-8",
            )

            report = build_dwc_sota_readiness(trainability_artifacts=(trainability_path,))

        pandaset = _dataset(report, "PandaSet")
        self.assertEqual(pandaset["dataset_trainability_status"], "base_smoke_passed")
        self.assertEqual(pandaset["observed_trainability_frameworks"], ["DrivingTrajectorySmoke"])
        self.assertEqual(report["summary"]["datasets_with_trainability"], 1)

    def test_dwc_audit_blockers_are_lifted_to_dataset_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trainability_path = root / "trainability.json"
            dwc_audit_path = root / "dwc.json"
            trainability_path.write_text(
                json.dumps(_trainability_payload((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN)),
                encoding="utf-8",
            )
            dwc_audit_path.write_text(
                json.dumps(
                    {
                        "gates": {
                            "p2_py123d": {
                                "ready_datasets": ["nuplan", "pandaset"],
                                "missing_datasets": ["argoverse2"],
                                "issues": ["missing_p2_dataset_roots"],
                            },
                            "waymo_e2e": {
                                "issues": ["missing_waymo_open_dataset"],
                                "official_sdk_ready": False,
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            report = build_dwc_sota_readiness(
                trainability_artifacts=(trainability_path,),
                dwc_audit_artifact=dwc_audit_path,
            )

        argoverse = _dataset(report, "Argoverse 2")
        self.assertIn("dwc_audit_missing_dataset:argoverse2", argoverse["blockers"])
        waymo = _dataset(report, "Waymo E2E/WOD-E2E")
        self.assertIn("dwc_audit_issue:missing_waymo_open_dataset", waymo["blockers"])

    def test_official_blockers_are_lifted_to_dataset_and_framework_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trainability_path = root / "trainability.json"
            official_blockers_path = root / "official_blockers.json"
            trainability_path.write_text(
                json.dumps(_trainability_payload((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN)),
                encoding="utf-8",
            )
            official_blockers_path.write_text(
                json.dumps(
                    {
                        "format": "starvla_official_blockers_v1",
                        "gates": [
                            {
                                "gate_id": "waymo_official_rfs",
                                "dataset": "Waymo E2E/WOD-E2E",
                                "status": "runtime_blocked",
                                "blockers": ["missing_waymo_e2e_submission_proto"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = build_dwc_sota_readiness(
                trainability_artifacts=(trainability_path,),
                official_blockers_artifact=official_blockers_path,
            )

        waymo_dataset = _dataset(report, "Waymo E2E/WOD-E2E")
        waymo_framework = _row(report, "DiffusionLTFPlanner")
        expected = "official_blocker:waymo_official_rfs:missing_waymo_e2e_submission_proto"
        self.assertIn("official_blocker_status:waymo_official_rfs:runtime_blocked", waymo_dataset["blockers"])
        self.assertIn(expected, waymo_dataset["blockers"])
        self.assertIn(expected, waymo_framework["blockers"])

    def test_ready_official_gate_suppresses_stale_official_blockers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trainability_path = root / "trainability.json"
            official_path = root / "official.json"
            official_blockers_path = root / "official_blockers.json"
            trainability_path.write_text(
                json.dumps(_trainability_payload((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN)),
                encoding="utf-8",
            )
            official_path.write_text(json.dumps(_official_payload()), encoding="utf-8")
            official_blockers_path.write_text(
                json.dumps(
                    {
                        "format": "starvla_official_blockers_v1",
                        "gates": [
                            {
                                "gate_id": "navsim_official_pdms",
                                "dataset": "NAVSIM/OpenScene",
                                "status": "runtime_blocked",
                                "blockers": ["navsim_runtime_missing"],
                            },
                            {
                                "gate_id": "waymo_official_rfs",
                                "dataset": "Waymo E2E/WOD-E2E",
                                "status": "runtime_blocked",
                                "blockers": ["missing_waymo_e2e_submission_proto"],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = build_dwc_sota_readiness(
                trainability_artifacts=(trainability_path,),
                official_gates_artifact=official_path,
                official_blockers_artifact=official_blockers_path,
            )

        navsim_dataset = _dataset(report, "NAVSIM/OpenScene")
        navsim_framework = _row(report, "DrivingPDMPlanner")
        waymo_dataset = _dataset(report, "Waymo E2E/WOD-E2E")
        waymo_framework = _row(report, "DiffusionLTFPlanner")
        stale_navsim = "official_blocker_status:navsim_official_pdms:runtime_blocked"
        active_waymo = "official_blocker_status:waymo_official_rfs:runtime_blocked"

        self.assertEqual(report["summary"]["datasets_with_blockers"], 4)
        self.assertEqual(navsim_dataset["official_gate_status"], "official_metric_ready")
        self.assertNotIn(stale_navsim, navsim_dataset["blockers"])
        self.assertNotIn(stale_navsim, navsim_framework["blockers"])
        self.assertIn(active_waymo, waymo_dataset["blockers"])
        self.assertIn(active_waymo, waymo_framework["blockers"])

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trainability_path = root / "trainability.json"
            output_json = root / "readiness.json"
            output_md = root / "readiness.md"
            trainability_path.write_text(
                json.dumps(_trainability_payload((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN)),
                encoding="utf-8",
            )

            exit_code = main(
                [
                    "--trainability-artifact",
                    str(trainability_path),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )

            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["summary"]["planned_frameworks"], len(REPRODUCTION_PLAN))
        self.assertIn("SOTA Claim Status", markdown)
        self.assertIn("Claim Boundary", markdown)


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


def _official_payload() -> dict[str, object]:
    return {
        "format": "starvla_official_benchmark_gates_v1",
        "summary": {"total": 4, "official_ready": 1, "official_pending": 3, "invalid_artifacts": 0},
        "gates": [
            {
                "dataset": "NAVSIM/OpenScene",
                "benchmark": "navsim",
                "status": "official_metric_ready",
                "official_claim_ready": True,
                "metric_scope": "official_navsim",
                "primary_metric_name": "pdms",
                "primary_metric": 0.21,
                "issues": [],
            },
            {
                "dataset": "Waymo E2E/WOD-E2E",
                "benchmark": "waymo_e2e",
                "status": "submission_ready_metric_pending",
                "official_claim_ready": False,
                "metric_scope": "official_waymo_rfs",
                "primary_metric_name": "rfs",
                "primary_metric": None,
                "issues": [],
            },
            {
                "dataset": "Bench2Drive",
                "benchmark": "bench2drive",
                "status": "closed_loop_runtime_ready_metric_pending",
                "official_claim_ready": False,
                "metric_scope": "official_bench2drive_closed_loop",
                "primary_metric_name": "driving_score",
                "primary_metric": None,
                "issues": [],
            },
            {
                "dataset": "nuScenes mini",
                "benchmark": "nuscenes",
                "status": "debug_only",
                "official_claim_ready": False,
                "metric_scope": "open_loop_debug",
                "primary_metric_name": "fde",
                "primary_metric": None,
                "issues": [],
            },
        ],
    }


def _row(report: dict[str, object], framework: str) -> dict[str, object]:
    rows = report["framework_rows"]
    assert isinstance(rows, list)
    for row in rows:
        if row["framework"] == framework:
            return row
    raise AssertionError(framework)


def _dataset(report: dict[str, object], dataset: str) -> dict[str, object]:
    rows = report["dataset_rows"]
    assert isinstance(rows, list)
    for row in rows:
        if row["dataset"] == dataset:
            return row
    raise AssertionError(dataset)


if __name__ == "__main__":
    unittest.main()
