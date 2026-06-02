import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, REPRODUCTION_PLAN
from starVLA.tools.audit_reproduction_fidelity import (
    FORMAT_VERSION,
    build_reproduction_fidelity_audit,
    main,
)


class AuditReproductionFidelityTest(unittest.TestCase):
    def test_missing_artifacts_keep_trainable_rows_as_non_faithful(self) -> None:
        report = build_reproduction_fidelity_audit(
            sota_training_matrix=_matrix({"DrivingPDMPlanner": "official_metric_pending"}),
            official_gates=_official_gates({"NAVSIM/OpenScene": True}),
        )

        row = _row(report, "DrivingPDMPlanner")
        self.assertEqual(report["format"], FORMAT_VERSION)
        self.assertEqual(row["fidelity_status"], "blocked_fidelity_artifacts")
        self.assertIn("missing_upstream_revision", row["blockers"])
        self.assertIn("claim_level_not_official_reproduction", row["blockers"])
        self.assertEqual(report["summary"]["faithful_reproduction_ready"], 0)

    def test_complete_artifacts_and_strict_matrix_make_framework_ready(self) -> None:
        report = build_reproduction_fidelity_audit(
            sota_training_matrix=_matrix({"DrivingPDMPlanner": "sota_training_ready"}),
            official_gates=_official_gates({"NAVSIM/OpenScene": True}),
            artifact_registry=_artifact_registry(("DrivingPDMPlanner",)),
        )

        row = _row(report, "DrivingPDMPlanner")
        self.assertEqual(row["fidelity_status"], "faithful_reproduction_ready")
        self.assertEqual(row["approved_claim_level"], OFFICIAL_REPRODUCTION)
        self.assertEqual(row["blockers"], [])
        self.assertEqual(report["summary"]["faithful_reproduction_ready"], 1)

    def test_official_metric_gate_still_blocks_complete_recipe_artifacts(self) -> None:
        report = build_reproduction_fidelity_audit(
            sota_training_matrix=_matrix({"DiffusionLTFPlanner": "official_metric_pending"}),
            official_gates=_official_gates({"Waymo E2E/WOD-E2E": False}),
            artifact_registry=_artifact_registry(("DiffusionLTFPlanner",)),
        )

        row = _row(report, "DiffusionLTFPlanner")
        self.assertEqual(row["fidelity_status"], "blocked_official_metric")
        self.assertIn("official_metric_not_ready", row["blockers"])

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            matrix_path = root / "matrix.json"
            gates_path = root / "gates.json"
            artifacts_path = root / "artifacts.json"
            output_json = root / "fidelity.json"
            output_md = root / "fidelity.md"
            matrix_path.write_text(
                json.dumps(_matrix({"DrivingPDMPlanner": "sota_training_ready"})),
                encoding="utf-8",
            )
            gates_path.write_text(json.dumps(_official_gates({"NAVSIM/OpenScene": True})), encoding="utf-8")
            artifacts_path.write_text(json.dumps(_artifact_registry(("DrivingPDMPlanner",))), encoding="utf-8")

            exit_code = main(
                [
                    "--sota-training-matrix",
                    str(matrix_path),
                    "--official-gates",
                    str(gates_path),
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
        self.assertIn("Reproduction Fidelity Audit", markdown)


def _matrix(status_by_framework: dict[str, str]) -> dict[str, object]:
    rows = []
    for entry in REPRODUCTION_PLAN:
        status = status_by_framework.get(entry.framework_name, "compatibility_training_ready_claim_review_required")
        rows.append(
            {
                "framework": entry.framework_name,
                "dataset": entry.dataset,
                "standard_sota_training_status": status,
                "dwc_launch_status": "ready",
                "trainability_status": "real_trainable",
                "comparison_status": "official_metric_comparable"
                if status == "sota_training_ready"
                else "trainable_metric_pending",
                "blockers": [] if status == "sota_training_ready" else [status],
            }
        )
    return {
        "format": "starvla_sota_training_matrix_v1",
        "summary": {
            "frameworks": len(rows),
            "real_trainable": len(rows),
            "sota_training_ready": sum(
                row["standard_sota_training_status"] == "sota_training_ready" for row in rows
            ),
        },
        "framework_rows": rows,
    }


def _official_gates(ready_by_dataset: dict[str, bool]) -> dict[str, object]:
    gates = [
        {
            "dataset": dataset,
            "benchmark": dataset.lower().replace(" ", "_"),
            "status": "official_metric_ready" if ready else "official_artifact_missing",
            "official_claim_ready": ready,
            "primary_metric_name": "score",
            "primary_metric": 0.42 if ready else None,
        }
        for dataset, ready in ready_by_dataset.items()
    ]
    return {
        "format": "starvla_official_benchmark_gates_v1",
        "summary": {
            "total": len(gates),
            "official_ready": sum(gate["official_claim_ready"] for gate in gates),
            "official_pending": sum(not gate["official_claim_ready"] for gate in gates),
            "invalid_artifacts": 0,
        },
        "gates": gates,
    }


def _artifact_registry(frameworks: tuple[str, ...]) -> dict[str, object]:
    return {
        "format": "starvla_reproduction_artifact_registry_v1",
        "framework_rows": [
            {
                "framework": framework,
                "upstream_revision": "upstream-sha",
                "recipe_doc": f"docs/reproductions/{framework}.md",
                "config_mapping": f"examples/reproductions/{framework}.yaml",
                "checkpoint_or_training_recipe": f"recipes/{framework}.json",
                "official_metric_artifact": f"metrics/{framework}.json",
                "license_note": "license reviewed",
                "artifact_status": "verified",
                "approved_claim_level": OFFICIAL_REPRODUCTION,
                "claim_review_status": "approved",
            }
            for framework in frameworks
        ],
    }


def _row(report: dict[str, object], framework: str) -> dict[str, object]:
    rows = report["framework_rows"]
    assert isinstance(rows, list)
    for row in rows:
        if row["framework"] == framework:
            return row
    raise AssertionError(framework)


if __name__ == "__main__":
    unittest.main()
