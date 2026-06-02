import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.export_reproduction_candidate_queue import (
    FORMAT_VERSION,
    build_reproduction_candidate_queue,
    main,
)


class ExportReproductionCandidateQueueTest(unittest.TestCase):
    def test_classifies_verified_candidate_review_and_metric_blocked_rows(self) -> None:
        queue = build_reproduction_candidate_queue(
            sota_training_matrix=_matrix(),
            artifact_registry=_registry(),
            official_blockers=_official_blockers(),
        )
        rows = {row["framework"]: row for row in queue["framework_rows"]}

        self.assertEqual(queue["format"], FORMAT_VERSION)
        self.assertEqual(rows["DrivingPDMPlanner"]["candidate_status"], "already_verified")
        self.assertEqual(rows["DrivingTransFuserPlanner"]["candidate_status"], "candidate_review_needed")
        self.assertEqual(rows["DiffusionLTFPlanner"]["candidate_status"], "official_metric_needed")
        self.assertEqual(rows["QwenDrivingTrajectory"]["candidate_status"], "transfer_metric_needed")
        self.assertIn("build_reproduction_candidate_bundle", rows["DrivingTransFuserPlanner"]["candidate_command"])
        self.assertIn("--framework DrivingTransFuserPlanner", rows["DrivingTransFuserPlanner"]["candidate_command"])
        self.assertIn("missing_waymo_rfs_artifact", rows["DiffusionLTFPlanner"]["dataset_blockers"])

    def test_markdown_and_cli_write_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            matrix_path = root / "matrix.json"
            registry_path = root / "registry.json"
            output_json = root / "queue.json"
            output_md = root / "queue.md"
            matrix_path.write_text(json.dumps(_matrix()), encoding="utf-8")
            registry_path.write_text(json.dumps(_registry()), encoding="utf-8")

            exit_code = main(
                [
                    "--sota-training-matrix",
                    str(matrix_path),
                    "--artifact-registry",
                    str(registry_path),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["summary"]["candidate_review_needed"], 1)
        self.assertIn("Reproduction Candidate Queue", markdown)


def _matrix() -> dict[str, object]:
    rows = [
        {
            "framework": "DrivingPDMPlanner",
            "dataset": "NAVSIM/OpenScene",
            "dwc_launch_status": "ready",
            "trainability_status": "real_trainable",
            "comparison_status": "official_metric_comparable",
            "standard_sota_training_status": "sota_training_ready",
            "artifact_status": "verified",
            "claim_review_status": "approved",
            "blockers": [],
        },
        {
            "framework": "DrivingTransFuserPlanner",
            "dataset": "NAVSIM/OpenScene",
            "dwc_launch_status": "ready",
            "trainability_status": "real_trainable",
            "comparison_status": "official_metric_comparable",
            "standard_sota_training_status": "reproduction_artifacts_not_verified",
            "artifact_status": "planned",
            "claim_review_status": "pending_review",
            "blockers": ["artifact_status:planned"],
        },
        {
            "framework": "DiffusionLTFPlanner",
            "dataset": "Waymo E2E/WOD-E2E",
            "dwc_launch_status": "ready",
            "trainability_status": "real_trainable",
            "comparison_status": "schema_ready_metric_pending",
            "standard_sota_training_status": "official_metric_pending",
            "artifact_status": "planned",
            "claim_review_status": "pending_review",
            "blockers": ["official_metric_pending:submission_ready_metric_pending"],
        },
        {
            "framework": "QwenDrivingTrajectory",
            "dataset": "nuScenes mini",
            "dwc_launch_status": "ready",
            "trainability_status": "real_trainable",
            "comparison_status": "open_loop_debug_only",
            "standard_sota_training_status": "transfer_to_official_metric_required",
            "artifact_status": "planned",
            "claim_review_status": "pending_review",
            "blockers": [],
        },
    ]
    return {
        "format": "starvla_sota_training_matrix_v1",
        "summary": {"frameworks": len(rows), "sota_training_ready": 1},
        "framework_rows": rows,
    }


def _registry() -> dict[str, object]:
    return {
        "format": "starvla_reproduction_artifact_registry_v1",
        "framework_rows": [
            {
                "framework": "DrivingPDMPlanner",
                "upstream_revision": "navsim-sha",
                "recipe_doc": "docs/reproductions/drivingpdmplanner.md",
                "config_mapping": "examples/NAVSIM/train_files/pdm_style_smoke.yaml",
                "checkpoint_or_training_recipe": "outputs/drivingpdmplanner.recipe.json",
                "official_metric_artifact": "outputs/navsim/drivingpdmplanner.json",
                "license_note": "reviewed",
                "artifact_status": "verified",
                "approved_claim_level": "official_reproduction",
                "claim_review_status": "approved",
            },
            {
                "framework": "DrivingTransFuserPlanner",
                "upstream_revision": "pending_upstream_revision",
                "recipe_doc": "docs/reproductions/drivingtransfuserplanner.md",
                "config_mapping": "examples/NAVSIM/train_files/transfuser_style_smoke.yaml",
                "checkpoint_or_training_recipe": "docs/reproductions/drivingtransfuserplanner.recipe.json",
                "official_metric_artifact": "${STARVLA_OUTPUT_ROOT}/official_metrics/drivingtransfuserplanner.json",
                "license_note": "pending_license_review",
                "artifact_status": "planned",
                "approved_claim_level": "smoke_or_compatibility",
                "claim_review_status": "pending_review",
            },
        ],
    }


def _official_blockers() -> dict[str, object]:
    return {
        "format": "starvla_official_blockers_v1",
        "gates": [
            {
                "dataset": "Waymo E2E/WOD-E2E",
                "gate_id": "waymo_official_rfs",
                "status": "metric_pending",
                "blockers": ["missing_waymo_rfs_artifact"],
            }
        ],
    }


if __name__ == "__main__":
    unittest.main()
