import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.export_sota_training_matrix import (
    FORMAT_VERSION,
    build_sota_training_matrix,
    main,
    render_markdown_matrix,
)


class ExportSotaTrainingMatrixTest(unittest.TestCase):
    def test_matrix_keeps_trainability_metric_and_claim_status_separate(self) -> None:
        matrix = build_sota_training_matrix(
            sota_readiness=_sota_payload(),
            launch_environment=_launch_payload(),
            algorithm_promotion=_promotion_payload(),
        )
        rows = {row["framework"]: row for row in matrix["framework_rows"]}

        self.assertEqual(matrix["format"], FORMAT_VERSION)
        self.assertEqual(matrix["summary"]["frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(matrix["summary"]["dwc_launch_ready"], 2)
        self.assertEqual(matrix["summary"]["real_trainable"], 2)
        self.assertEqual(matrix["summary"]["sota_training_ready"], 0)
        self.assertEqual(matrix["summary"]["official_metric_pending"], 1)
        self.assertEqual(matrix["summary"]["claim_level_pending_review"], 0)
        self.assertEqual(
            rows["DrivingPDMPlanner"]["standard_sota_training_status"],
            "reproduction_artifacts_not_verified",
        )
        self.assertEqual(
            rows["DiffusionLTFPlanner"]["standard_sota_training_status"],
            "official_metric_pending",
        )
        self.assertEqual(rows["DrivingPDMPlanner"]["dwc_launch_status"], "ready")
        self.assertEqual(rows["DrivingPDMPlanner"]["artifact_status"], "missing")
        self.assertIn("dwc_train_command", rows["DrivingPDMPlanner"])
        self.assertIn("faithful_reproduction_not_claimed", rows["DrivingPDMPlanner"]["blockers"])

    def test_approved_artifact_registry_can_promote_one_strict_sota_row(self) -> None:
        matrix = build_sota_training_matrix(
            sota_readiness=_sota_payload(),
            launch_environment=_launch_payload(),
            algorithm_promotion=_promotion_payload(),
            artifact_registry=_artifact_registry_payload(),
        )
        rows = {row["framework"]: row for row in matrix["framework_rows"]}

        self.assertEqual(matrix["summary"]["sota_training_ready"], 1)
        self.assertEqual(matrix["summary"]["claim_level_pending_review"], 0)
        self.assertEqual(rows["DrivingPDMPlanner"]["claim_level"], "official_reproduction")
        self.assertEqual(rows["DrivingPDMPlanner"]["plan_claim_level"], "smoke_or_compatibility")
        self.assertEqual(rows["DrivingPDMPlanner"]["artifact_status"], "verified")
        self.assertEqual(rows["DrivingPDMPlanner"]["claim_review_status"], "approved")
        self.assertEqual(rows["DrivingPDMPlanner"]["standard_sota_training_status"], "sota_training_ready")
        self.assertNotIn("faithful_reproduction_not_claimed", rows["DrivingPDMPlanner"]["blockers"])

    def test_markdown_and_cli_outputs_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sota_path = root / "sota.json"
            launch_path = root / "launch.json"
            promotion_path = root / "promotion.json"
            artifacts_path = root / "artifacts.json"
            output_json = root / "matrix.json"
            output_md = root / "matrix.md"
            sota_path.write_text(json.dumps(_sota_payload()), encoding="utf-8")
            launch_path.write_text(json.dumps(_launch_payload()), encoding="utf-8")
            promotion_path.write_text(json.dumps(_promotion_payload()), encoding="utf-8")
            artifacts_path.write_text(json.dumps(_artifact_registry_payload()), encoding="utf-8")

            exit_code = main(
                [
                    "--sota-readiness",
                    str(sota_path),
                    "--launch-environment",
                    str(launch_path),
                    "--algorithm-promotion",
                    str(promotion_path),
                    "--artifact-registry",
                    str(artifacts_path),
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
        self.assertEqual(render_markdown_matrix(payload) + "\n", markdown)
        self.assertIn("Standard SOTA Training Matrix", markdown)
        self.assertIn("DiffusionLTFPlanner", markdown)


def _sota_payload() -> dict[str, object]:
    return {
        "format": "starvla_dwc_sota_readiness_v1",
        "summary": {
            "planned_frameworks": 19,
            "real_trainable_frameworks": 2,
            "official_metric_comparable_frameworks": 1,
            "schema_ready_metric_pending_frameworks": 1,
            "sota_claim_ready_frameworks": 0,
        },
        "framework_rows": [
            {
                "framework": "DrivingPDMPlanner",
                "trainability_status": "real_trainable",
                "comparison_status": "official_metric_comparable",
                "sota_claim_status": "not_sota_smoke_or_compatibility",
                "blockers": ["faithful_reproduction_not_claimed"],
            },
            {
                "framework": "DiffusionLTFPlanner",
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


def _promotion_payload() -> dict[str, object]:
    return {
        "format": "starvla_algorithm_promotion_plan_v1",
        "framework_rows": [
            {
                "framework": "DrivingPDMPlanner",
                "promotion_status": "metric_ready_claim_level_pending_review",
                "next_actions": ["review upstream parity"],
            },
            {
                "framework": "DiffusionLTFPlanner",
                "promotion_status": "official_metric_blocked",
                "next_actions": ["score Waymo RFS"],
            },
        ],
    }


def _artifact_registry_payload() -> dict[str, object]:
    return {
        "format": "starvla_reproduction_artifact_registry_v1",
        "framework_rows": [
            {
                "framework": "DrivingPDMPlanner",
                "artifact_status": "verified",
                "approved_claim_level": "official_reproduction",
                "claim_review_status": "approved",
                "upstream_revision": "navsim-upstream-sha",
                "recipe_doc": "docs/reproductions/drivingpdmplanner.md",
                "config_mapping": "examples/NAVSIM/train_files/pdm_style_smoke.yaml",
                "checkpoint_or_training_recipe": "docs/reproductions/drivingpdmplanner.recipe.json",
                "official_metric_artifact": "outputs/navsim/drivingpdmplanner_official.json",
                "license_note": "NAVSIM license reviewed",
            }
        ],
    }


if __name__ == "__main__":
    unittest.main()
