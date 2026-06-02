import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.build_review_evidence_bundle import (
    FORMAT_VERSION,
    build_review_evidence_bundle,
    main,
)


class BuildReviewEvidenceBundleTest(unittest.TestCase):
    def test_builds_public_review_bundle_with_selected_smoke_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bundle = build_review_evidence_bundle(
                tmp_dir,
                include_p2=False,
                selected_case_ids=("navsim_fixture",),
                selected_frameworks=("DrivingPDMPlanner",),
                devices=("cpu",),
            )
            bundle_path = Path(bundle["artifacts"]["bundle_json"])
            trainability_path = Path(bundle["artifacts"]["trainability"])
            leaderboard_path = Path(bundle["artifacts"]["leaderboard_json"])
            official_gates_path = Path(bundle["artifacts"]["official_gates_json"])
            traceability_path = Path(bundle["artifacts"]["algorithm_traceability_json"])
            traceability_md_path = Path(bundle["artifacts"]["algorithm_traceability_md"])
            upstream_path = Path(bundle["artifacts"]["upstream_reproduction_readiness_json"])
            upstream_md_path = Path(bundle["artifacts"]["upstream_reproduction_readiness_md"])
            launch_matrix_path = Path(bundle["artifacts"]["training_launch_matrix_json"])
            launch_matrix_md_path = Path(bundle["artifacts"]["training_launch_matrix_md"])
            ledger_path = Path(bundle["artifacts"]["implementation_ledger_json"])
            blockers_path = Path(bundle["artifacts"]["official_blockers_json"])
            remediation_path = Path(bundle["artifacts"]["official_remediation_json"])
            sota_path = Path(bundle["artifacts"]["sota_readiness_json"])
            promotion_path = Path(bundle["artifacts"]["algorithm_promotion_json"])
            sota_training_path = Path(bundle["artifacts"]["sota_training_matrix_json"])
            sota_training_md_path = Path(bundle["artifacts"]["sota_training_matrix_md"])
            candidate_queue_path = Path(bundle["artifacts"]["reproduction_candidate_queue_json"])
            candidate_queue_md_path = Path(bundle["artifacts"]["reproduction_candidate_queue_md"])
            dossier_dir = Path(bundle["artifacts"]["reproduction_dossier_dir"])
            dossier_path = Path(bundle["artifacts"]["reproduction_dossier_json"])
            dossier_md_path = Path(bundle["artifacts"]["reproduction_dossier_md"])
            dossier_overrides_path = Path(bundle["artifacts"]["reproduction_dossier_overrides_template_json"])
            override_validation_path = Path(bundle["artifacts"]["reproduction_override_validation_json"])
            override_validation_md_path = Path(bundle["artifacts"]["reproduction_override_validation_md"])
            registry_path = Path(bundle["artifacts"]["reproduction_artifact_registry_json"])
            registry_md_path = Path(bundle["artifacts"]["reproduction_artifact_registry_md"])
            fidelity_path = Path(bundle["artifacts"]["reproduction_fidelity_json"])
            fidelity_md_path = Path(bundle["artifacts"]["reproduction_fidelity_md"])
            review_state_path = Path(bundle["artifacts"]["review_state_json"])
            review_state_md_path = Path(bundle["artifacts"]["review_state_md"])
            goal_readiness_path = Path(bundle["artifacts"]["goal_readiness_json"])
            confirmation_path = Path(bundle["artifacts"]["dwc_sota_suite_confirmation_json"])
            confirmation_md_path = Path(bundle["artifacts"]["dwc_sota_suite_confirmation_md"])
            persisted = json.loads(bundle_path.read_text(encoding="utf-8"))
            goal_readiness = json.loads(goal_readiness_path.read_text(encoding="utf-8"))
            self.assertTrue(trainability_path.exists())
            self.assertTrue(leaderboard_path.exists())
            self.assertTrue(official_gates_path.exists())
            self.assertTrue(traceability_path.exists())
            self.assertTrue(traceability_md_path.exists())
            self.assertTrue(upstream_path.exists())
            self.assertTrue(upstream_md_path.exists())
            self.assertTrue(launch_matrix_path.exists())
            self.assertTrue(launch_matrix_md_path.exists())
            self.assertTrue(ledger_path.exists())
            self.assertTrue(blockers_path.exists())
            self.assertTrue(remediation_path.exists())
            self.assertTrue(sota_path.exists())
            self.assertTrue(promotion_path.exists())
            self.assertTrue(sota_training_path.exists())
            self.assertTrue(sota_training_md_path.exists())
            self.assertTrue(candidate_queue_path.exists())
            self.assertTrue(candidate_queue_md_path.exists())
            self.assertTrue(dossier_dir.exists())
            self.assertTrue(dossier_path.exists())
            self.assertTrue(dossier_md_path.exists())
            self.assertTrue(dossier_overrides_path.exists())
            self.assertTrue(override_validation_path.exists())
            self.assertTrue(override_validation_md_path.exists())
            self.assertTrue(registry_path.exists())
            self.assertTrue(registry_md_path.exists())
            self.assertTrue(fidelity_path.exists())
            self.assertTrue(fidelity_md_path.exists())
            self.assertTrue(review_state_path.exists())
            self.assertTrue(review_state_md_path.exists())
            self.assertTrue(goal_readiness_path.exists())
            self.assertTrue(confirmation_path.exists())
            self.assertTrue(confirmation_md_path.exists())

        self.assertEqual(bundle["format"], FORMAT_VERSION)
        self.assertEqual(persisted["format"], FORMAT_VERSION)
        self.assertEqual(bundle["summary"]["trainability_status"], "pass")
        self.assertEqual(bundle["summary"]["trainability_rows"], 1)
        self.assertGreaterEqual(bundle["summary"]["leaderboard_rows"], 8)
        self.assertEqual(bundle["summary"]["official_ready"], 0)
        self.assertEqual(bundle["summary"]["invalid_official_artifacts"], 0)
        self.assertEqual(bundle["summary"]["algorithm_traceability_status"], "pass")
        self.assertEqual(bundle["summary"]["algorithm_traceability_issues"], 0)
        self.assertGreaterEqual(bundle["summary"]["algorithm_traceability_ready"], 19)
        self.assertIn("official_blockers_ready", bundle["summary"])
        self.assertEqual(bundle["summary"]["training_launch_datasets"], 8)
        self.assertGreaterEqual(bundle["summary"]["training_launch_algorithm_rows"], 19)
        self.assertEqual(
            bundle["summary"]["training_launch_ready_algorithm_rows"],
            bundle["summary"]["training_launch_algorithm_rows"],
        )
        self.assertIn("official_remediation_steps", bundle["summary"])
        self.assertIn("sota_real_trainable_frameworks", bundle["summary"])
        self.assertIn("promotion_official_metric_blocked", bundle["summary"])
        self.assertIn("sota_training_ready", bundle["summary"])
        self.assertIn("sota_training_claim_level_pending_review", bundle["summary"])
        self.assertIn("reproduction_candidate_review_needed", bundle["summary"])
        self.assertIn("reproduction_candidate_official_metric_needed", bundle["summary"])
        self.assertIn("reproduction_dossier_frameworks", bundle["summary"])
        self.assertIn("reproduction_dossier_pending_review", bundle["summary"])
        self.assertIn("reproduction_override_ready_for_registry", bundle["summary"])
        self.assertIn("reproduction_override_pending_evidence", bundle["summary"])
        self.assertIn("faithful_reproduction_ready", bundle["summary"])
        self.assertIn("faithful_reproduction_blocked", bundle["summary"])
        self.assertIn("review_state_status", bundle["summary"])
        self.assertEqual(bundle["summary"]["review_state_all_trainsets"], "blocked_missing_real_data")
        self.assertIn("review_state_horizontal_comparison", bundle["summary"])
        self.assertIn("goal_readiness_status", bundle["summary"])
        self.assertIn("dwc_sota_suite_confirmation_status", bundle["summary"])
        self.assertEqual(bundle["summary"]["completed_algorithm_steps"], 1)
        self.assertIn("completed_algorithm_steps_ready", bundle["summary"])
        self.assertIn("implementation_ledger", goal_readiness)
        self.assertEqual(
            goal_readiness["counts"]["implementation_completed_algorithm_steps"],
            bundle["summary"]["completed_algorithm_steps"],
        )

    def test_cli_writes_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            exit_code = main(
                [
                    "--output-dir",
                    tmp_dir,
                    "--no-include-p2",
                    "--case",
                    "waymo_e2e_fixture",
                    "--framework",
                    "DiffusionLTFPlanner",
                    "--device",
                    "cpu",
                ]
            )
            bundle_path = Path(tmp_dir) / "bundle.json"
            payload = json.loads(bundle_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["summary"]["trainability_rows"], 1)
        self.assertEqual(payload["summary"]["algorithm_traceability_status"], "pass")
        self.assertIn("algorithm_promotion_json", payload["artifacts"])
        self.assertIn("external_vla_sources_json", payload["artifacts"])
        self.assertIn("external_vla_sources_md", payload["artifacts"])
        self.assertIn("upstream_reproduction_readiness_json", payload["artifacts"])
        self.assertIn("upstream_reproduction_readiness_md", payload["artifacts"])
        self.assertIn("sota_training_matrix_json", payload["artifacts"])
        self.assertIn("reproduction_candidate_queue_json", payload["artifacts"])
        self.assertIn("reproduction_dossier_json", payload["artifacts"])
        self.assertIn("reproduction_dossier_overrides_template_json", payload["artifacts"])
        self.assertIn("reproduction_override_validation_json", payload["artifacts"])
        self.assertIn("reproduction_artifact_registry_json", payload["artifacts"])
        self.assertIn("reproduction_fidelity_json", payload["artifacts"])
        self.assertIn("training_launch_matrix_json", payload["artifacts"])
        self.assertIn("review_state_json", payload["artifacts"])
        self.assertIn("goal_readiness_json", payload["artifacts"])
        self.assertIn("dwc_sota_suite_confirmation_json", payload["artifacts"])
        self.assertEqual(payload["summary"]["external_vla_open_source_sources"], 77)
        self.assertEqual(payload["summary"]["external_vla_registered_frameworks"], 72)
        self.assertEqual(payload["summary"]["external_vla_pending_public_code"], 12)
        self.assertIn("upstream_reproduction_cloned_sources", payload["summary"])
        self.assertIn("upstream_reproduction_faithful_candidates", payload["summary"])
        self.assertIn("upstream_reproduction_artifact_needed", payload["summary"])
        self.assertIn("upstream_reproduction_partial_candidates", payload["summary"])
        self.assertIn("upstream_reproduction_source_reference_only", payload["summary"])
        self.assertEqual(payload["selected_case_ids"], ["waymo_e2e_fixture"])
        self.assertEqual(payload["selected_frameworks"], ["DiffusionLTFPlanner"])

    def test_bundle_threads_dwc_audit_into_sota_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dwc_audit_path = root / "dwc_audit.json"
            dwc_audit_path.write_text(
                json.dumps(
                    {
                        "gates": {
                            "p2_py123d": {
                                "missing_datasets": ["argoverse2", "kitti360"],
                                "issues": ["missing_p2_dataset_roots"],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            bundle = build_review_evidence_bundle(
                root / "bundle",
                include_p2=False,
                selected_case_ids=("navsim_fixture",),
                selected_frameworks=("DrivingPDMPlanner",),
                devices=("cpu",),
                dwc_audit_path=dwc_audit_path,
            )
            sota = json.loads(Path(bundle["artifacts"]["sota_readiness_json"]).read_text(encoding="utf-8"))
            p2_remediation = json.loads(
                Path(bundle["artifacts"]["p2_remediation_json"]).read_text(encoding="utf-8")
            )

        argoverse = next(row for row in sota["dataset_rows"] if row["dataset"] == "Argoverse 2")
        kitti360 = next(row for row in sota["dataset_rows"] if row["dataset"] == "KITTI-360")
        self.assertEqual(bundle["artifacts"]["dwc_audit_json"], str(dwc_audit_path))
        self.assertIn("p2_remediation_json", bundle["artifacts"])
        self.assertEqual(p2_remediation["summary"]["blocked"], 2)
        self.assertEqual(bundle["summary"]["p2_remediation_blocked"], 2)
        self.assertIn("dwc_audit_missing_dataset:argoverse2", argoverse["blockers"])
        self.assertIn("dwc_audit_missing_dataset:kitti360", kitti360["blockers"])


if __name__ == "__main__":
    unittest.main()
