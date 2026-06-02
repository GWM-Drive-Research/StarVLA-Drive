import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.audit_reproduction_fidelity import build_reproduction_fidelity_audit
from starVLA.tools.export_reproduction_artifact_registry import build_reproduction_artifact_registry
from starVLA.tools.export_reproduction_review_dossier import (
    FORMAT_VERSION,
    OVERRIDES_TEMPLATE_FORMAT,
    build_reproduction_artifact_overrides_template,
    build_reproduction_review_dossier,
    main,
    write_reproduction_review_dossier,
)


class ExportReproductionReviewDossierTest(unittest.TestCase):
    def test_builds_dossier_rows_for_every_framework(self) -> None:
        dossier = build_reproduction_review_dossier()

        self.assertEqual(dossier["format"], FORMAT_VERSION)
        self.assertEqual(dossier["summary"]["frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(dossier["summary"]["pending_review"], len(REPRODUCTION_PLAN))
        self.assertEqual(dossier["summary"]["verified"], 0)
        rows = {row["framework"]: row for row in dossier["framework_rows"]}
        for entry in REPRODUCTION_PLAN:
            row = rows[entry.framework_name]
            self.assertEqual(row["dataset"], entry.dataset)
            self.assertEqual(row["adapter"], entry.adapter)
            self.assertEqual(row["artifact_status"], "planned")
            self.assertEqual(row["claim_review_status"], "pending_review")
            self.assertTrue(row["dossier_doc"].startswith("docs/reproductions/"))
            self.assertTrue(row["dossier_doc"].endswith(".md"))
            self.assertIn("official_metric_artifact", row["required_artifacts"])
            self.assertIn("claim_review_status", row["review_fields"])

    def test_override_template_is_registry_compatible_but_not_sota_approved(self) -> None:
        template = build_reproduction_artifact_overrides_template()

        self.assertEqual(template["format"], OVERRIDES_TEMPLATE_FORMAT)
        self.assertEqual(template["summary"]["frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(template["summary"]["verified"], 0)
        self.assertEqual(template["summary"]["pending_review"], len(REPRODUCTION_PLAN))
        for row in template["framework_rows"]:
            self.assertEqual(row["artifact_status"], "planned")
            self.assertEqual(row["claim_review_status"], "pending_review")

        registry = build_reproduction_artifact_registry(overrides=template)
        report = build_reproduction_fidelity_audit(
            sota_training_matrix=_all_ready_matrix(),
            official_gates=_all_ready_gates(),
            artifact_registry=registry,
        )

        self.assertEqual(registry["summary"]["verified"], 0)
        self.assertEqual(report["summary"]["faithful_reproduction_ready"], 0)
        self.assertEqual(report["summary"]["artifact_complete"], 0)
        self.assertIn("artifact_registry_not_verified", report["framework_rows"][0]["blockers"])

    def test_writer_creates_index_template_and_framework_docs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dossier = build_reproduction_review_dossier(output_dir=str(root))

            artifacts = write_reproduction_review_dossier(dossier, output_dir=root, output_json=root / "index.json")

            index_json = json.loads((root / "index.json").read_text(encoding="utf-8"))
            readme = (root / "README.md").read_text(encoding="utf-8")
            template = json.loads((root / "reproduction_artifact_overrides.template.json").read_text(encoding="utf-8"))
            first_doc = root / "drivingpdmplanner.md"
            first_recipe = root / "drivingpdmplanner.recipe.json"
            first_markdown = first_doc.read_text(encoding="utf-8")
            first_recipe_payload = json.loads(first_recipe.read_text(encoding="utf-8"))

        self.assertEqual(index_json["format"], FORMAT_VERSION)
        self.assertEqual(template["format"], OVERRIDES_TEMPLATE_FORMAT)
        self.assertIn("StarVLA-Drive Reproduction Review Dossiers", readme)
        self.assertIn("DrivingPDMPlanner", first_markdown)
        self.assertIn("Claim Boundary", first_markdown)
        self.assertEqual(first_recipe_payload["framework"], "DrivingPDMPlanner")
        self.assertIn("dwc_trainability", first_recipe_payload["commands"])
        self.assertEqual(artifacts["framework_docs"], len(REPRODUCTION_PLAN))
        self.assertEqual(artifacts["recipe_templates"], len(REPRODUCTION_PLAN))

    def test_cli_writes_review_dossier_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output = Path(tmp_dir) / "reproductions"

            exit_code = main(["--output-dir", str(output), "--output-json", str(output / "index.json")])

            payload = json.loads((output / "index.json").read_text(encoding="utf-8"))
            template = json.loads(
                (output / "reproduction_artifact_overrides.template.json").read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["summary"]["frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(template["summary"]["pending_review"], len(REPRODUCTION_PLAN))


def _all_ready_matrix() -> dict[str, object]:
    rows = [
        {
            "framework": entry.framework_name,
            "dataset": entry.dataset,
            "standard_sota_training_status": "sota_training_ready",
            "trainability_status": "real_trainable",
            "comparison_status": "official_metric_comparable",
            "blockers": [],
        }
        for entry in REPRODUCTION_PLAN
    ]
    return {
        "format": "starvla_sota_training_matrix_v1",
        "summary": {"frameworks": len(rows), "sota_training_ready": len(rows)},
        "framework_rows": rows,
    }


def _all_ready_gates() -> dict[str, object]:
    datasets = sorted({entry.dataset for entry in REPRODUCTION_PLAN})
    return {
        "format": "starvla_official_benchmark_gates_v1",
        "summary": {"total": len(datasets), "official_ready": len(datasets), "official_pending": 0},
        "gates": [
            {
                "dataset": dataset,
                "benchmark": dataset.lower().replace(" ", "_"),
                "status": "official_metric_ready",
                "official_claim_ready": True,
                "primary_metric_name": "score",
                "primary_metric": 1.0,
            }
            for dataset in datasets
        ],
    }


if __name__ == "__main__":
    unittest.main()
