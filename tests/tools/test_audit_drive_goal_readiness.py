import json
import tempfile
import unittest
from pathlib import Path

from starVLA.algorithm_coverage_plan import ALGORITHM_COVERAGE_PLAN
from starVLA.dataset_plan import DATASET_PLAN
from starVLA.dwc_gate_plan import DWC_GATE_PLAN
from starVLA.evidence_plan import build_evidence_contracts
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.audit_drive_goal_readiness import (
    build_current_drive_goal_readiness,
    build_drive_goal_readiness,
    render_drive_goal_readiness_markdown,
    main,
)


class AuditDriveGoalReadinessTest(unittest.TestCase):
    def test_current_goal_readiness_is_locked_for_implementation(self) -> None:
        audit = build_drive_goal_readiness()

        self.assertEqual(audit["overall_status"], "locked_ready_for_implementation")
        self.assertTrue(audit["review_ready"])
        self.assertTrue(audit["implementation_locked"])
        self.assertEqual(audit["next_action"], "start_locked_implementation")
        self.assertEqual(audit["blocking_items"], [])

    def test_audit_covers_every_traceability_requirement(self) -> None:
        audit = build_drive_goal_readiness()
        requirements = {entry["requirement_id"]: entry for entry in audit["requirements"]}

        self.assertEqual(
            set(requirements),
            {
                "native-autodrive-framework",
                "all-trainsets-trainable",
                "key-vla-algorithms",
                "unified-eval-comparison",
                "reviewable-planning",
                "dwc-ppu-validation",
                "open-source-hygiene",
            },
        )
        self.assertEqual(requirements["native-autodrive-framework"]["status"], "ready_for_review")
        self.assertEqual(requirements["key-vla-algorithms"]["status"], "registry_smoke_real_trainability_ready")
        self.assertEqual(
            requirements["unified-eval-comparison"]["status"],
            "unified_leaderboard_ready_official_rows_partial",
        )
        self.assertEqual(requirements["dwc-ppu-validation"]["status"], "partially_verified_locked_execution_started")

    def test_review_state_evidence_overrides_planning_only_status(self) -> None:
        audit = build_drive_goal_readiness(review_state=_review_state_payload())
        requirements = {entry["requirement_id"]: entry for entry in audit["requirements"]}

        self.assertEqual(audit["overall_status"], "evidence_blocked_missing_real_data")
        self.assertIn("review_state_all_trainsets:blocked_missing_real_data", audit["blocking_items"])
        self.assertIn("review_state_sota_claims_not_ready", audit["blocking_items"])
        self.assertEqual(requirements["all-trainsets-trainable"]["status"], "blocked_missing_real_data")
        self.assertEqual(
            requirements["key-vla-algorithms"]["status"],
            "real_trainability_ready_sota_claims_pending",
        )
        self.assertEqual(requirements["unified-eval-comparison"]["status"], "partial_official_ready")
        self.assertIn("dataset_launch_blocked=2", requirements["all-trainsets-trainable"]["evidence"])
        self.assertIn("real_trainable_frameworks=19/19", requirements["key-vla-algorithms"]["evidence"])

    def test_current_review_state_goal_readiness_keeps_blockers_visible(self) -> None:
        audit = build_current_drive_goal_readiness()
        markdown = render_drive_goal_readiness_markdown(audit)

        self.assertEqual(audit["overall_status"], "evidence_blocked_missing_real_data")
        self.assertTrue(audit["review_ready"])
        self.assertTrue(audit["implementation_locked"])
        self.assertIn("review_state_all_trainsets:blocked_missing_real_data", audit["blocking_items"])
        self.assertIn("review_state_sota_claims_not_ready", audit["blocking_items"])
        self.assertEqual(audit["counts"]["review_state_real_trainable_frameworks"], 81)
        self.assertEqual(audit["counts"]["review_state_dataset_launch_blocked"], 2)
        self.assertIn("StarVLA-Drive Goal Readiness", markdown)
        self.assertIn("evidence_blocked_missing_real_data", markdown)

    def test_goal_audit_threads_strict_sota_and_pretraining_boundaries(self) -> None:
        audit = build_drive_goal_readiness(
            review_state=_review_state_payload(),
            sota_training_matrix=_sota_training_matrix_payload(),
            p2_pretraining_trainability=_p2_pretraining_payload(),
            implementation_ledger=_implementation_ledger_payload(),
        )
        requirements = {entry["requirement_id"]: entry for entry in audit["requirements"]}

        self.assertEqual(audit["counts"]["sota_training_real_trainable"], 19)
        self.assertEqual(audit["counts"]["sota_training_ready"], 0)
        self.assertEqual(audit["counts"]["p2_pretraining_passed"], 4)
        self.assertIn("strict_matrix_sota_training_not_ready", audit["blocking_items"])
        self.assertEqual(audit["sota_training_matrix"]["summary"]["sota_training_ready"], 0)
        self.assertEqual(audit["p2_pretraining_trainability"]["summary"]["scope"], "pretraining_only")
        self.assertEqual(audit["counts"]["implementation_completed_algorithm_steps"], 1)
        self.assertEqual(audit["implementation_ledger"]["summary"]["completed_algorithm_steps_ready"], 1)
        self.assertIn(
            "p2_pretraining_does_not_count_as_trajectory_action_trainability",
            requirements["all-trainsets-trainable"]["evidence"],
        )
        self.assertIn(
            "standard_sota_training_ready=0",
            requirements["key-vla-algorithms"]["evidence"],
        )
        self.assertIn(
            "implementation_completed_algorithm_steps_ready=1/1",
            requirements["key-vla-algorithms"]["evidence"],
        )

    def test_audit_counts_are_derived_from_structured_sources(self) -> None:
        audit = build_drive_goal_readiness()
        counts = audit["counts"]

        self.assertEqual(counts["datasets_total"], len(DATASET_PLAN))
        self.assertEqual(counts["dwc_gates_total"], len(DWC_GATE_PLAN))
        self.assertEqual(counts["reproduction_frameworks_total"], len(REPRODUCTION_PLAN))
        self.assertEqual(counts["algorithm_coverage_total"], len(ALGORITHM_COVERAGE_PLAN))
        self.assertEqual(counts["evidence_contracts_total"], len(build_evidence_contracts()))
        self.assertEqual(counts["native_wrapper_dirs_present"], 0)
        self.assertGreaterEqual(counts["public_train_configs"], 8)
        self.assertGreaterEqual(counts["public_datasets"], 8)
        self.assertGreaterEqual(counts["registered_smoke_frameworks"], 19)

    def test_cli_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "goal_readiness.json"

            exit_code = main(["--output", str(output_path)])

            payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["overall_status"], "locked_ready_for_implementation")
        self.assertIn("requirements", payload)

    def test_cli_accepts_review_state_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            review_state_path = root / "review_state.json"
            output_path = root / "goal_readiness.json"
            review_state_path.write_text(json.dumps(_review_state_payload()), encoding="utf-8")

            exit_code = main(["--review-state", str(review_state_path), "--output", str(output_path)])

            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["overall_status"], "evidence_blocked_missing_real_data")
        self.assertEqual(payload["review_state"]["summary"]["dataset_launch_blocked"], 2)

    def test_cli_accepts_strict_sota_and_pretraining_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            review_state_path = root / "review_state.json"
            sota_path = root / "sota_training_matrix.json"
            pretraining_path = root / "p2_pretraining_trainability.json"
            ledger_path = root / "implementation_ledger.json"
            output_path = root / "goal_readiness.json"
            review_state_path.write_text(json.dumps(_review_state_payload()), encoding="utf-8")
            sota_path.write_text(json.dumps(_sota_training_matrix_payload()), encoding="utf-8")
            pretraining_path.write_text(json.dumps(_p2_pretraining_payload()), encoding="utf-8")
            ledger_path.write_text(json.dumps(_implementation_ledger_payload()), encoding="utf-8")

            exit_code = main(
                [
                    "--review-state",
                    str(review_state_path),
                    "--sota-training-matrix",
                    str(sota_path),
                    "--p2-pretraining-trainability",
                    str(pretraining_path),
                    "--implementation-ledger",
                    str(ledger_path),
                    "--output",
                    str(output_path),
                ]
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["counts"]["p2_pretraining_cases"], 2)
        self.assertEqual(payload["sota_training_matrix"]["summary"]["frameworks"], 19)
        self.assertEqual(payload["implementation_ledger"]["summary"]["completed_algorithm_steps"], 1)


if __name__ == "__main__":
    unittest.main()


def _review_state_payload() -> dict[str, object]:
    return {
        "format": "starvla_drive_review_state_v1",
        "summary": {
            "review_state_status": "review_ready_with_dataset_blockers",
            "all_trainsets_trainable_status": "blocked_missing_real_data",
            "dataset_launch_ready": 6,
            "dataset_launch_blocked": 2,
            "datasets": 8,
            "horizontal_comparison_status": "partial_official_ready",
            "official_metric_comparable_frameworks": 5,
            "schema_ready_metric_pending_frameworks": 8,
            "planned_frameworks": 19,
            "real_trainable_frameworks": 19,
            "sota_claim_ready_frameworks": 0,
        },
        "remaining_blockers": {
            "data_root_blockers": [
                "Argoverse 2:standard_root_missing",
                "KITTI-360:standard_raw_root_unconfirmed",
            ],
            "official_metric_blockers": ["Waymo E2E/WOD-E2E:missing_waymo_rfs_artifact"],
            "reproduction_claim_blockers": ["DrivingPDMPlanner:faithful_reproduction_not_claimed"],
        },
    }


def _sota_training_matrix_payload() -> dict[str, object]:
    return {
        "format": "starvla_sota_training_matrix_v1",
        "summary": {
            "frameworks": 19,
            "command_ready": 19,
            "dwc_launch_ready": 19,
            "dwc_launch_unverified": 0,
            "real_trainable": 19,
            "official_metric_comparable": 5,
            "official_metric_pending": 8,
            "claim_level_pending_review": 5,
            "sota_training_ready": 0,
        },
    }


def _p2_pretraining_payload() -> dict[str, object]:
    return {
        "format": "starvla_trainability_smoke_v1",
        "status": "pass",
        "summary": {
            "cases": 2,
            "framework_device_rows": 4,
            "passed": 4,
            "failed": 0,
        },
        "rows": [
            {
                "case_id": "argoverse2_pretraining",
                "framework": "DrivingPretrainingSmoke",
                "device": "cpu",
                "status": "pass",
                "trainability_scope": "pretraining_only",
            },
            {
                "case_id": "argoverse2_pretraining",
                "framework": "DrivingPretrainingSmoke",
                "device": "cuda",
                "status": "pass",
                "trainability_scope": "pretraining_only",
            },
            {
                "case_id": "kitti360_pretraining",
                "framework": "DrivingPretrainingSmoke",
                "device": "cpu",
                "status": "pass",
                "trainability_scope": "pretraining_only",
            },
            {
                "case_id": "kitti360_pretraining",
                "framework": "DrivingPretrainingSmoke",
                "device": "cuda",
                "status": "pass",
                "trainability_scope": "pretraining_only",
            },
        ],
    }


def _implementation_ledger_payload() -> dict[str, object]:
    return {
        "format": "starvla_drive_implementation_evidence_ledger_v1",
        "summary": {
            "active_dataset_gates": 5,
            "active_dataset_gates_ready": 2,
            "active_algorithm_steps": 7,
            "active_algorithm_steps_ready": 3,
            "completed_algorithm_steps": 1,
            "completed_algorithm_steps_ready": 1,
        },
    }
