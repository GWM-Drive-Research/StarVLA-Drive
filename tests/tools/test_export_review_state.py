import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.export_review_state import (
    FORMAT_VERSION,
    build_review_state,
    main,
    render_markdown_review_state,
)


class ExportReviewStateTest(unittest.TestCase):
    def test_merges_dwc_evidence_into_one_review_state(self) -> None:
        state = build_review_state(
            sota_readiness=_sota_payload(),
            launch_environment=_launch_payload(),
            p2_remediation=_p2_payload(),
            official_blockers=_official_blockers_payload(),
            p2_pretraining_trainability=_p2_pretraining_payload(),
        )

        self.assertEqual(state["format"], FORMAT_VERSION)
        self.assertEqual(state["summary"]["dataset_launch_ready"], 2)
        self.assertEqual(state["summary"]["dataset_launch_blocked"], 2)
        self.assertEqual(state["summary"]["real_trainable_frameworks"], 19)
        self.assertEqual(state["summary"]["sota_claim_ready_frameworks"], 0)
        self.assertEqual(state["summary"]["p2_pretraining_passed"], 4)
        self.assertEqual(state["summary"]["p2_pretraining_scope"], "pretraining_only")
        self.assertEqual(state["summary"]["all_trainsets_trainable_status"], "blocked_missing_real_data")
        self.assertEqual(state["summary"]["horizontal_comparison_status"], "partial_official_ready")
        self.assertIn("Argoverse 2", " ".join(state["remaining_blockers"]["data_root_blockers"]))

        navsim = _dataset(state, "NAVSIM/OpenScene")
        waymo = _dataset(state, "Waymo E2E/WOD-E2E")
        argoverse = _dataset(state, "Argoverse 2")
        driving_pdm = _framework(state, "DrivingPDMPlanner")
        diffusion_ltf = _framework(state, "DiffusionLTFPlanner")

        self.assertEqual(navsim["review_status"], "ready_for_review")
        self.assertEqual(navsim["blockers"], [])
        self.assertEqual(waymo["review_status"], "trainable_metric_pending")
        self.assertIn("official_blocker:waymo_official_rfs:missing_waymo_rfs_artifact", waymo["comparison_blockers"])
        self.assertEqual(argoverse["review_status"], "blocked_missing_real_data")
        self.assertEqual(argoverse["pretraining_status"], "passed_pretraining_only")
        self.assertIn("standard_root_missing", argoverse["blockers"])
        self.assertEqual(driving_pdm["comparison_status"], "official_metric_comparable")
        self.assertEqual(diffusion_ltf["comparison_status"], "schema_ready_metric_pending")
        self.assertIn("faithful_reproduction_not_claimed", driving_pdm["blockers"])

    def test_renders_markdown_summary(self) -> None:
        state = build_review_state(
            sota_readiness=_sota_payload(),
            launch_environment=_launch_payload(),
            p2_remediation=_p2_payload(),
            p2_pretraining_trainability=_p2_pretraining_payload(),
        )

        markdown = render_markdown_review_state(state)

        self.assertIn("# StarVLA-Drive Review State", markdown)
        self.assertIn("NAVSIM/OpenScene", markdown)
        self.assertIn("Waymo E2E/WOD-E2E", markdown)
        self.assertIn("Argoverse 2", markdown)
        self.assertIn("passed_pretraining_only", markdown)
        self.assertIn("not a SOTA claim", markdown)

    def test_accepts_training_launch_matrix_shape(self) -> None:
        state = build_review_state(
            sota_readiness=_sota_payload(),
            launch_environment=_training_launch_matrix_payload(),
            official_blockers=_official_blockers_payload(),
        )

        self.assertEqual(state["summary"]["dataset_launch_ready"], 6)
        self.assertEqual(state["summary"]["dataset_launch_blocked"], 2)
        self.assertEqual(state["summary"]["all_trainsets_trainable_status"], "blocked_missing_real_data")
        self.assertEqual(_dataset(state, "NAVSIM/OpenScene")["launch_status"], "passed")
        self.assertEqual(_dataset(state, "NAVSIM/OpenScene")["review_status"], "ready_for_review")
        argoverse = _dataset(state, "Argoverse 2")
        self.assertEqual(argoverse["launch_status"], "blocked_standard_sensor_root_missing")
        self.assertEqual(argoverse["review_status"], "blocked_missing_real_data")
        self.assertIn("blocked_standard_sensor_root_missing", argoverse["blockers"])

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sota_path = root / "sota.json"
            launch_path = root / "launch.json"
            p2_path = root / "p2.json"
            p2_pretraining_path = root / "p2_pretraining.json"
            output_json = root / "review_state.json"
            output_md = root / "review_state.md"
            sota_path.write_text(json.dumps(_sota_payload()), encoding="utf-8")
            launch_path.write_text(json.dumps(_launch_payload()), encoding="utf-8")
            p2_path.write_text(json.dumps(_p2_payload()), encoding="utf-8")
            p2_pretraining_path.write_text(json.dumps(_p2_pretraining_payload()), encoding="utf-8")

            exit_code = main(
                [
                    "--sota-readiness",
                    str(sota_path),
                    "--launch-environment",
                    str(launch_path),
                    "--p2-remediation",
                    str(p2_path),
                    "--p2-pretraining-trainability",
                    str(p2_pretraining_path),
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
        self.assertEqual(payload["summary"]["p2_pretraining_passed"], 4)
        self.assertIn("review_state_status", payload["summary"])
        self.assertIn("Dataset Matrix", markdown)


def _sota_payload() -> dict[str, object]:
    return {
        "format": "starvla_dwc_sota_readiness_v1",
        "summary": {
            "datasets": 8,
            "datasets_with_blockers": 4,
            "datasets_with_trainability": 6,
            "official_metric_comparable_frameworks": 5,
            "official_pending_gates": 3,
            "official_ready_gates": 1,
            "planned_frameworks": 19,
            "real_trainable_frameworks": 19,
            "schema_ready_metric_pending_frameworks": 8,
            "sota_claim_ready_frameworks": 0,
        },
        "dataset_rows": [
            {
                "dataset": "NAVSIM/OpenScene",
                "priority": "P0",
                "dataset_trainability_status": "passed",
                "official_gate_status": "official_metric_ready",
                "official_claim_ready": True,
                "blockers": [],
            },
            {
                "dataset": "Waymo E2E/WOD-E2E",
                "priority": "P1",
                "dataset_trainability_status": "passed",
                "official_gate_status": "submission_ready_metric_pending",
                "official_claim_ready": False,
                "blockers": [
                    "dataset_plan_pending",
                    "official_blocker:waymo_official_rfs:missing_waymo_rfs_artifact",
                ],
            },
            {
                "dataset": "Argoverse 2",
                "priority": "P2",
                "dataset_trainability_status": "missing",
                "official_gate_status": "not_applicable",
                "official_claim_ready": False,
                "blockers": [
                    "dataset_plan_pending",
                    "standard_root_missing",
                    "dwc_audit_missing_dataset:argoverse2",
                ],
            },
            {
                "dataset": "KITTI-360",
                "priority": "P2",
                "dataset_trainability_status": "missing",
                "official_gate_status": "not_applicable",
                "official_claim_ready": False,
                "blockers": [
                    "dataset_plan_pending",
                    "standard_raw_root_unconfirmed",
                    "dwc_audit_missing_dataset:kitti360",
                ],
            },
        ],
        "framework_rows": [
            {
                "framework": "DrivingPDMPlanner",
                "family": "PDM-style baseline",
                "dataset": "NAVSIM/OpenScene",
                "trainability_status": "real_trainable",
                "comparison_status": "official_metric_comparable",
                "sota_claim_status": "not_sota_smoke_or_compatibility",
                "blockers": ["faithful_reproduction_not_claimed"],
            },
            {
                "framework": "DiffusionLTFPlanner",
                "family": "Diffusion planner",
                "dataset": "Waymo E2E/WOD-E2E",
                "trainability_status": "real_trainable",
                "comparison_status": "schema_ready_metric_pending",
                "sota_claim_status": "not_sota_smoke_or_compatibility",
                "blockers": [
                    "official_metric_pending:submission_ready_metric_pending",
                    "faithful_reproduction_not_claimed",
                ],
            },
        ],
    }


def _launch_payload() -> dict[str, object]:
    return {
        "format": "starvla_dwc_launch_environment_v1",
        "summary": {
            "datasets": 8,
            "env_ready_datasets": 2,
            "blocked_datasets": 2,
            "algorithm_rows": 19,
            "ready_algorithm_rows": 19,
            "env_exports": 4,
            "required_scope": "real_or_private_scratch",
        },
        "dataset_rows": [
            {
                "dataset": "NAVSIM/OpenScene",
                "launch_status": "ready",
                "blockers": [],
                "comparison_blockers": [],
            },
            {
                "dataset": "Waymo E2E/WOD-E2E",
                "launch_status": "ready",
                "blockers": [],
                "comparison_blockers": [
                    "official_blocker:waymo_official_rfs:missing_waymo_rfs_artifact"
                ],
            },
            {
                "dataset": "Argoverse 2",
                "launch_status": "blocked_missing_trainability",
                "blockers": ["standard_root_missing", "missing_real_trainability_rows"],
                "comparison_blockers": ["dataset_plan_pending"],
            },
            {
                "dataset": "KITTI-360",
                "launch_status": "blocked_missing_trainability",
                "blockers": ["standard_raw_root_unconfirmed", "missing_real_trainability_rows"],
                "comparison_blockers": ["dataset_plan_pending"],
            },
        ],
        "algorithm_rows": [
            {
                "framework": "DrivingPDMPlanner",
                "dataset": "NAVSIM/OpenScene",
                "launch_status": "ready",
            },
            {
                "framework": "DiffusionLTFPlanner",
                "dataset": "Waymo E2E/WOD-E2E",
                "launch_status": "ready",
            },
        ],
    }


def _training_launch_matrix_payload() -> dict[str, object]:
    return {
        "format": "starvla_drive_training_launch_matrix_v1",
        "summary": {
            "datasets": 8,
            "dwc_trajectory_ready_datasets": 6,
            "dwc_trajectory_blocked_datasets": 2,
            "algorithm_rows": 50,
            "ready_algorithm_rows": 50,
        },
        "dataset_rows": [
            {
                "dataset": "NAVSIM/OpenScene",
                "status": "ready",
                "dwc_trajectory_gate_status": "passed",
            },
            {
                "dataset": "Waymo E2E/WOD-E2E",
                "status": "ready",
                "dwc_trajectory_gate_status": "passed_metric_pending",
            },
            {
                "dataset": "Argoverse 2",
                "status": "ready",
                "dwc_trajectory_gate_status": "blocked_standard_sensor_root_missing",
            },
            {
                "dataset": "KITTI-360",
                "status": "ready",
                "dwc_trajectory_gate_status": "blocked_standard_raw_root_missing",
            },
        ],
        "algorithm_rows": [
            {
                "framework": "DrivingPDMPlanner",
                "dataset": "NAVSIM/OpenScene",
                "launch_status": "ready",
            },
            {
                "framework": "DiffusionLTFPlanner",
                "dataset": "Waymo E2E/WOD-E2E",
                "launch_status": "ready",
            },
        ],
    }


def _p2_payload() -> dict[str, object]:
    return {
        "format": "starvla_p2_dataset_remediation_plan_v1",
        "summary": {
            "datasets": 2,
            "ready": 0,
            "blocked": 2,
            "standard_candidate_found": 0,
            "non_standard_candidates": 4,
        },
        "dataset_rows": [
            {
                "dataset": "Argoverse 2",
                "status": "blocked_missing_standard_root",
                "recommended_action": "locate standard AV2 sensor split",
                "blocking_evidence": ["AV2 VQA shard is not sensor data"],
            },
            {
                "dataset": "KITTI-360",
                "status": "blocked_missing_standard_root",
                "recommended_action": "locate KITTI-360 raw root",
                "blocking_evidence": ["missing data_2d_raw/data_3d_raw/data_poses/calibration"],
            },
        ],
    }


def _p2_pretraining_payload() -> dict[str, object]:
    rows = []
    for dataset in ("Argoverse 2 pretraining-only", "KITTI-360 pretraining-only"):
        for device in ("cpu", "cuda"):
            rows.append(
                {
                    "dataset": dataset,
                    "case_id": dataset.lower().split()[0],
                    "framework": "DrivingPretrainingSmoke",
                    "device": device,
                    "finite": True,
                    "backward_ok": True,
                    "parameter_delta": 1e-4,
                    "status": "pass",
                    "trainability_scope": "pretraining_only",
                }
            )
    return {
        "format": "starvla_trainability_smoke_v1",
        "status": "pass",
        "summary": {"cases": 2, "framework_device_rows": 4, "passed": 4, "failed": 0},
        "rows": rows,
    }


def _official_blockers_payload() -> dict[str, object]:
    return {
        "format": "starvla_official_blockers_v1",
        "gates": [
            {
                "gate_id": "navsim_official_pdms",
                "dataset": "NAVSIM/OpenScene",
                "status": "runtime_blocked",
                "blockers": ["missing_navsim_metrics_artifact"],
            },
            {
                "gate_id": "waymo_official_rfs",
                "dataset": "Waymo E2E/WOD-E2E",
                "status": "data_blocked",
                "blockers": ["missing_waymo_rfs_artifact"],
            },
        ],
    }


def _dataset(state: dict[str, object], dataset: str) -> dict[str, object]:
    rows = state["dataset_rows"]
    assert isinstance(rows, list)
    for row in rows:
        if row["dataset"] == dataset:
            return row
    raise AssertionError(dataset)


def _framework(state: dict[str, object], framework: str) -> dict[str, object]:
    rows = state["framework_rows"]
    assert isinstance(rows, list)
    for row in rows:
        if row["framework"] == framework:
            return row
    raise AssertionError(framework)


if __name__ == "__main__":
    unittest.main()
