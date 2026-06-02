import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.export_algorithm_promotion_plan import (
    FORMAT_VERSION,
    build_algorithm_promotion_plan,
    main,
)


class ExportAlgorithmPromotionPlanTest(unittest.TestCase):
    def test_navsim_metric_ready_rows_require_claim_review(self) -> None:
        report = build_algorithm_promotion_plan(
            _sota_payload(
                {
                    "DrivingPDMPlanner": {
                        "dataset": "NAVSIM/OpenScene",
                        "trainability_status": "real_trainable",
                        "comparison_status": "official_metric_comparable",
                        "sota_claim_status": "not_sota_smoke_or_compatibility",
                        "official_gate_status": "official_metric_ready",
                        "blockers": ["faithful_reproduction_not_claimed"],
                    }
                }
            )
        )

        row = _row(report, "DrivingPDMPlanner")
        self.assertEqual(report["format"], FORMAT_VERSION)
        self.assertEqual(row["promotion_status"], "metric_ready_claim_level_pending_review")
        self.assertEqual(row["required_remediation_steps"], [])
        self.assertIn("framework-specific official metric artifact", row["next_actions"][0])

    def test_waymo_rows_attach_runtime_and_metric_remediation_steps(self) -> None:
        report = build_algorithm_promotion_plan(
            _sota_payload(
                {
                    "DiffusionLTFPlanner": {
                        "dataset": "Waymo E2E/WOD-E2E",
                        "trainability_status": "real_trainable",
                        "comparison_status": "schema_ready_metric_pending",
                        "sota_claim_status": "not_sota_smoke_or_compatibility",
                        "official_gate_status": "submission_ready_metric_pending",
                        "blockers": ["official_blocker_status:waymo_official_rfs:runtime_blocked"],
                    }
                }
            ),
            _remediation_payload(
                [
                    {
                        "step_id": "W0-waymo-sdk-runtime",
                        "gate_id": "waymo_official_rfs",
                        "dataset": "Waymo E2E/WOD-E2E",
                        "phase": "runtime",
                    },
                    {
                        "step_id": "W1-waymo-rfs",
                        "gate_id": "waymo_official_rfs",
                        "dataset": "Waymo E2E/WOD-E2E",
                        "phase": "metric",
                    },
                ]
            ),
        )

        row = _row(report, "DiffusionLTFPlanner")
        self.assertEqual(row["promotion_status"], "official_metric_blocked")
        self.assertEqual(row["required_remediation_steps"], ["W0-waymo-sdk-runtime", "W1-waymo-rfs"])
        self.assertIn("Waymo RFS", " ".join(row["next_actions"]))

    def test_nuscenes_debug_rows_require_transfer_metric(self) -> None:
        report = build_algorithm_promotion_plan(
            _sota_payload(
                {
                    "QwenDrivingTrajectory": {
                        "dataset": "nuScenes mini",
                        "trainability_status": "real_trainable",
                        "comparison_status": "open_loop_debug_only",
                        "sota_claim_status": "not_sota_smoke_or_compatibility",
                        "official_gate_status": "debug_only",
                        "blockers": ["faithful_reproduction_not_claimed"],
                    }
                }
            )
        )

        row = _row(report, "QwenDrivingTrajectory")
        self.assertEqual(row["promotion_status"], "debug_only_transfer_metric_required")
        self.assertIn("NAVSIM/Waymo/Bench2Drive", row["next_actions"][0])

    def test_missing_trainability_blocks_promotion(self) -> None:
        report = build_algorithm_promotion_plan(
            _sota_payload(
                {
                    "UniDriveVLACompat": {
                        "dataset": "Bench2Drive",
                        "trainability_status": "missing_real_trainability",
                        "comparison_status": "not_comparable_trainability_missing",
                        "sota_claim_status": "blocked_missing_trainability",
                        "official_gate_status": "official_artifact_missing",
                        "blockers": ["missing_real_trainability"],
                    }
                }
            )
        )

        row = _row(report, "UniDriveVLACompat")
        self.assertEqual(row["promotion_status"], "blocked_missing_trainability")
        self.assertIn("real/private-scratch finite-loss", row["next_actions"][0])

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sota = root / "sota.json"
            remediation = root / "remediation.json"
            output_json = root / "promotion.json"
            output_md = root / "promotion.md"
            sota.write_text(
                json.dumps(
                    _sota_payload(
                        {
                            "DrivingPDMPlanner": {
                                "dataset": "NAVSIM/OpenScene",
                                "trainability_status": "real_trainable",
                                "comparison_status": "official_metric_comparable",
                                "sota_claim_status": "not_sota_smoke_or_compatibility",
                                "official_gate_status": "official_metric_ready",
                                "blockers": ["faithful_reproduction_not_claimed"],
                            }
                        }
                    )
                ),
                encoding="utf-8",
            )
            remediation.write_text(json.dumps(_remediation_payload([])), encoding="utf-8")

            exit_code = main(
                [
                    "--sota-readiness",
                    str(sota),
                    "--official-remediation",
                    str(remediation),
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
        self.assertIn("DrivingPDMPlanner", markdown)


def _sota_payload(rows_by_framework: dict[str, dict[str, object]]) -> dict[str, object]:
    default_rows = []
    for entry in REPRODUCTION_PLAN:
        values = rows_by_framework.get(
            entry.framework_name,
            {
                "dataset": entry.dataset,
                "trainability_status": "real_trainable",
                "comparison_status": "trainable_no_official_gate",
                "sota_claim_status": "not_sota_smoke_or_compatibility",
                "official_gate_status": "not_applicable",
                "blockers": ["faithful_reproduction_not_claimed"],
            },
        )
        default_rows.append({"framework": entry.framework_name, **values})
    return {
        "format": "starvla_dwc_sota_readiness_v1",
        "summary": {"planned_frameworks": len(REPRODUCTION_PLAN)},
        "framework_rows": default_rows,
    }


def _remediation_payload(steps: list[dict[str, object]]) -> dict[str, object]:
    return {
        "format": "starvla_official_remediation_plan_v1",
        "summary": {"remediation_steps": len(steps)},
        "steps": steps,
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
