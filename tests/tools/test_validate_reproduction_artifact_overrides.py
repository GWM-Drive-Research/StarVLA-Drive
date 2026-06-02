import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, REPRODUCTION_PLAN
from starVLA.tools.export_reproduction_review_dossier import build_reproduction_artifact_overrides_template
from starVLA.tools.validate_reproduction_artifact_overrides import (
    FORMAT_VERSION,
    build_reproduction_artifact_override_validation,
    main,
)


class ValidateReproductionArtifactOverridesTest(unittest.TestCase):
    def test_template_rows_stay_pending_and_do_not_become_registry_ready(self) -> None:
        report = build_reproduction_artifact_override_validation(
            build_reproduction_artifact_overrides_template()
        )

        self.assertEqual(report["format"], FORMAT_VERSION)
        self.assertEqual(report["summary"]["frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(report["summary"]["ready_for_registry"], 0)
        self.assertEqual(report["summary"]["pending_evidence"], len(REPRODUCTION_PLAN))
        first = report["framework_rows"][0]
        self.assertEqual(first["framework"], "DrivingPDMPlanner")
        self.assertIn("placeholder_upstream_revision", first["blockers"])
        self.assertIn("artifact_status_not_verified", first["blockers"])
        self.assertIn("claim_review_not_approved", first["blockers"])

    def test_complete_verified_override_is_ready_for_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            overrides = _write_verified_override(root)

            report = build_reproduction_artifact_override_validation(overrides, repo_root=root)

        self.assertEqual(report["summary"]["ready_for_registry"], 1)
        row = report["framework_rows"][0]
        self.assertEqual(row["verification_status"], "ready_for_registry")
        self.assertEqual(row["blockers"], [])

    def test_missing_official_metric_blocks_approved_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            overrides = _write_verified_override(root)
            metric_path = root / "metrics" / "drivingpdmplanner.json"
            metric_path.unlink()

            report = build_reproduction_artifact_override_validation(overrides, repo_root=root)

        self.assertEqual(report["summary"]["ready_for_registry"], 0)
        row = report["framework_rows"][0]
        self.assertEqual(row["verification_status"], "blocked_missing_evidence")
        self.assertIn("missing_official_metric_artifact_file", row["blockers"])

    def test_cli_writes_report_and_enforces_require_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            overrides = _write_verified_override(root)
            overrides_path = root / "overrides.json"
            output_json = root / "validation.json"
            output_md = root / "validation.md"
            overrides_path.write_text(json.dumps(overrides), encoding="utf-8")

            exit_code = main(
                [
                    "--overrides",
                    str(overrides_path),
                    "--repo-root",
                    str(root),
                    "--require-ready",
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["summary"]["ready_for_registry"], 1)
        self.assertIn("Reproduction Artifact Override Validation", markdown)


def _write_verified_override(root: Path) -> dict[str, object]:
    (root / "configs").mkdir()
    (root / "docs").mkdir()
    (root / "recipes").mkdir()
    (root / "metrics").mkdir()
    (root / "configs" / "drivingpdmplanner.yaml").write_text("framework:\n  name: DrivingPDMPlanner\n", encoding="utf-8")
    (root / "docs" / "drivingpdmplanner.md").write_text("# DrivingPDMPlanner\n", encoding="utf-8")
    (root / "recipes" / "drivingpdmplanner.recipe.json").write_text(
        json.dumps(
            {
                "format": "starvla_reproduction_training_recipe_template_v1",
                "framework": "DrivingPDMPlanner",
                "config_mapping": "configs/drivingpdmplanner.yaml",
                "status": "verified",
            }
        ),
        encoding="utf-8",
    )
    (root / "metrics" / "drivingpdmplanner.json").write_text(
        json.dumps(
            {
                "format": "starvla_navsim_score_artifact_v1",
                "benchmark": "navsim",
                "claim_scope": "official",
                "pdms": 0.9,
            }
        ),
        encoding="utf-8",
    )
    return {
        "format": "starvla_reproduction_artifact_overrides_template_v1",
        "framework_rows": [
            {
                "framework": "DrivingPDMPlanner",
                "upstream_revision": "navsim-upstream-sha",
                "recipe_doc": "docs/drivingpdmplanner.md",
                "config_mapping": "configs/drivingpdmplanner.yaml",
                "checkpoint_or_training_recipe": "recipes/drivingpdmplanner.recipe.json",
                "official_metric_artifact": "metrics/drivingpdmplanner.json",
                "license_note": "NAVSIM license reviewed for reproduction docs",
                "artifact_status": "verified",
                "approved_claim_level": OFFICIAL_REPRODUCTION,
                "claim_review_status": "approved",
            }
        ],
    }


if __name__ == "__main__":
    unittest.main()
