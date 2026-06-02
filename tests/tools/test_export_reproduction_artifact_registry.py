import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.audit_reproduction_fidelity import build_reproduction_fidelity_audit
from starVLA.tools.export_reproduction_artifact_registry import (
    FORMAT_VERSION,
    build_reproduction_artifact_registry,
    main,
)


class ExportReproductionArtifactRegistryTest(unittest.TestCase):
    def test_default_registry_covers_all_frameworks_without_auto_approving_claims(self) -> None:
        registry = build_reproduction_artifact_registry()

        self.assertEqual(registry["format"], FORMAT_VERSION)
        self.assertEqual(registry["summary"]["frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(registry["summary"]["verified"], 0)
        self.assertEqual(registry["summary"]["pending_review"], len(REPRODUCTION_PLAN))
        rows = {row["framework"]: row for row in registry["framework_rows"]}
        for entry in REPRODUCTION_PLAN:
            row = rows[entry.framework_name]
            self.assertEqual(row["dataset"], entry.dataset)
            self.assertEqual(row["upstream_reference_url"], entry.upstream_reference_url)
            self.assertEqual(row["config_mapping"], entry.smoke_config)
            self.assertEqual(row["artifact_status"], "planned")
            self.assertEqual(row["claim_review_status"], "pending_review")

    def test_default_registry_does_not_satisfy_fidelity_audit(self) -> None:
        registry = build_reproduction_artifact_registry()
        report = build_reproduction_fidelity_audit(
            sota_training_matrix=_all_ready_matrix(),
            official_gates=_all_ready_gates(),
            artifact_registry=registry,
        )

        self.assertEqual(report["summary"]["artifact_complete"], 0)
        self.assertEqual(report["summary"]["faithful_reproduction_ready"], 0)
        first = report["framework_rows"][0]
        self.assertIn("artifact_registry_not_verified", first["blockers"])
        self.assertIn("claim_review_not_approved", first["blockers"])

    def test_overrides_can_mark_selected_framework_verified(self) -> None:
        overrides = {
            "framework_rows": [
                {
                    "framework": "DrivingPDMPlanner",
                    "upstream_revision": "navsim-main-sha",
                    "official_metric_artifact": "outputs/navsim/pdm_official.json",
                    "artifact_status": "verified",
                    "approved_claim_level": "official_reproduction",
                    "claim_review_status": "approved",
                }
            ]
        }
        registry = build_reproduction_artifact_registry(overrides=overrides)

        row = next(row for row in registry["framework_rows"] if row["framework"] == "DrivingPDMPlanner")
        self.assertEqual(row["upstream_revision"], "navsim-main-sha")
        self.assertEqual(row["artifact_status"], "verified")
        self.assertEqual(row["claim_review_status"], "approved")
        self.assertEqual(registry["summary"]["verified"], 1)

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output_json = root / "registry.json"
            output_md = root / "registry.md"

            exit_code = main(["--output-json", str(output_json), "--output-md", str(output_md)])
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["summary"]["frameworks"], len(REPRODUCTION_PLAN))
        self.assertIn("Reproduction Artifact Registry", markdown)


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
    seen = []
    for entry in REPRODUCTION_PLAN:
        if entry.dataset not in seen:
            seen.append(entry.dataset)
    return {
        "format": "starvla_official_benchmark_gates_v1",
        "summary": {"total": len(seen), "official_ready": len(seen), "official_pending": 0},
        "gates": [
            {
                "dataset": dataset,
                "benchmark": dataset.lower().replace(" ", "_"),
                "status": "official_metric_ready",
                "official_claim_ready": True,
                "primary_metric_name": "score",
                "primary_metric": 1.0,
            }
            for dataset in seen
        ],
    }


if __name__ == "__main__":
    unittest.main()
