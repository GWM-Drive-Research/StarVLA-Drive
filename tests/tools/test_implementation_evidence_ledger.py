import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.implementation_evidence_ledger import (
    FORMAT_VERSION,
    build_implementation_evidence_ledger,
    main,
    render_markdown_ledger,
)


class ImplementationEvidenceLedgerTest(unittest.TestCase):
    def test_recommended_preview_builds_contract_ledger_without_artifacts(self) -> None:
        ledger = build_implementation_evidence_ledger(recommended_preview=True)

        self.assertEqual(ledger["format"], FORMAT_VERSION)
        self.assertTrue(ledger["implementation_locked"])
        self.assertEqual(ledger["summary"]["active_dataset_gates"], 5)
        self.assertEqual(ledger["summary"]["active_algorithm_steps"], 7)
        self.assertEqual(ledger["summary"]["completed_algorithm_steps"], 1)
        self.assertEqual(ledger["summary"]["completed_algorithm_steps_ready"], 0)
        self.assertEqual(ledger["summary"]["official_ready"], 0)
        navsim_gate = _dataset_gate(ledger, "G2-navsim-official-metric")
        latest_open = _algorithm_step(ledger, "A8-latest-open-vla-wma-expansion")
        self.assertEqual(navsim_gate["lock_scope"], "active")
        self.assertEqual(latest_open["lock_scope"], "completed")
        self.assertEqual(navsim_gate["official_gate_status"], "official_artifact_missing")
        self.assertIn(
            navsim_gate["evidence_status"],
            {"contract_defined", "plan_status_passed_artifact_required", "trainability_partial_or_missing"},
        )

    def test_trainability_and_navsim_official_artifacts_promote_reference_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trainability = root / "trainability.json"
            official = root / "official_gates.json"
            trainability.write_text(
                json.dumps(
                    {
                        "format": "starvla_trainability_smoke_v1",
                        "status": "pass",
                        "rows": [
                            {
                                "dataset": entry.dataset,
                                "framework": entry.framework_name,
                                "device": "cuda",
                                "finite": True,
                                "backward_ok": True,
                                "parameter_delta": 1e-4,
                                "status": "pass",
                                "manifest_path": f"/remote/workspace/starvla/{entry.framework_name}/manifest.jsonl",
                            }
                            for entry in REPRODUCTION_PLAN
                        ],
                    }
                ),
                encoding="utf-8",
            )
            official.write_text(
                json.dumps(
                    {
                        "summary": {
                            "total": 4,
                            "official_ready": 1,
                            "official_pending": 3,
                            "invalid_artifacts": 0,
                        },
                        "gates": [
                            {
                                "benchmark": "navsim",
                                "dataset": "NAVSIM/OpenScene",
                                "official_claim_ready": True,
                                "status": "official_metric_ready",
                                "primary_metric_name": "pdms",
                                "primary_metric": 0.21078653437905362,
                                "records": 5915,
                            },
                            {
                                "benchmark": "waymo_e2e",
                                "official_claim_ready": False,
                                "status": "official_artifact_missing",
                            },
                            {
                                "benchmark": "bench2drive",
                                "official_claim_ready": False,
                                "status": "official_artifact_missing",
                            },
                            {
                                "benchmark": "nuscenes",
                                "official_claim_ready": False,
                                "status": "debug_only",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            ledger = build_implementation_evidence_ledger(
                trainability_artifacts=(trainability,),
                official_gates_artifact=official,
                required_trainability_scope="real_or_private_scratch",
                recommended_preview=True,
            )

        self.assertEqual(ledger["summary"]["trainable_reproduction_frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(ledger["summary"]["missing_reproduction_frameworks"], [])
        self.assertEqual(ledger["summary"]["official_ready"], 1)
        self.assertEqual(ledger["summary"]["completed_algorithm_steps_ready"], 1)
        navsim_gate = _dataset_gate(ledger, "G2-navsim-official-metric")
        navsim_algorithm = _algorithm_step(ledger, "A0-navsim-baselines")
        latest_open = _algorithm_step(ledger, "A8-latest-open-vla-wma-expansion")
        self.assertEqual(navsim_gate["evidence_status"], "official_metric_ready")
        self.assertEqual(navsim_algorithm["evidence_status"], "trainability_and_reference_official_metric_ready")
        self.assertEqual(latest_open["evidence_status"], "trainability_ready")
        self.assertEqual(navsim_algorithm["missing_frameworks"], [])

    def test_public_and_real_gate_scopes_are_evaluated_separately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            public_trainability = root / "public_trainability.json"
            real_trainability = root / "real_trainability.json"
            public_trainability.write_text(
                json.dumps(
                    _trainability_payload(
                        ((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN),
                        manifest_prefix="examples",
                    )
                ),
                encoding="utf-8",
            )
            real_trainability.write_text(
                json.dumps(
                    _trainability_payload(
                        (
                            ("nuScenes mini", "DrivingTrajectorySmoke"),
                            ("nuScenes mini", "QwenDrivingTrajectory"),
                            ("nuScenes mini", "DriveWorldVLACompat"),
                        ),
                        manifest_prefix="/remote/workspace/starvla",
                    )
                ),
                encoding="utf-8",
            )

            ledger = build_implementation_evidence_ledger(
                trainability_artifacts=(public_trainability, real_trainability),
                required_trainability_scope="any",
                recommended_preview=True,
            )

        public_gate = _dataset_gate(ledger, "G0-public-fixture-trainability")
        nuscenes_gate = _dataset_gate(ledger, "G1-nuscenes-mini-raw-ppu")
        self.assertEqual(public_gate["evidence_status"], "trainability_ready")
        self.assertEqual(nuscenes_gate["evidence_status"], "trainability_ready")
        self.assertEqual(nuscenes_gate["missing_frameworks"], [])

    def test_markdown_and_cli_outputs_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output_json = root / "ledger.json"
            output_md = root / "ledger.md"

            exit_code = main(
                [
                    "--recommended-preview",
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
        self.assertIn("Implementation Evidence Ledger", markdown)
        self.assertIn("G2-navsim-official-metric", markdown)
        self.assertIn("Completed algorithm steps ready:", markdown)
        self.assertEqual(render_markdown_ledger(payload) + "\n", markdown)


def _dataset_gate(ledger: dict[str, object], step_id: str) -> dict[str, object]:
    rows = ledger["dataset_gates"]
    assert isinstance(rows, list)
    for row in rows:
        if isinstance(row, dict) and row.get("step_id") == step_id:
            return row
    raise AssertionError(f"dataset gate not found: {step_id}")


def _algorithm_step(ledger: dict[str, object], step_id: str) -> dict[str, object]:
    rows = ledger["algorithm_steps"]
    assert isinstance(rows, list)
    for row in rows:
        if isinstance(row, dict) and row.get("step_id") == step_id:
            return row
    raise AssertionError(f"algorithm step not found: {step_id}")


def _trainability_payload(rows: object, *, manifest_prefix: str) -> dict[str, object]:
    return {
        "format": "starvla_trainability_smoke_v1",
        "status": "pass",
        "rows": [
            {
                "dataset": dataset,
                "framework": framework,
                "device": "cpu",
                "finite": True,
                "backward_ok": True,
                "parameter_delta": 1e-4,
                "status": "pass",
                "manifest_path": f"{manifest_prefix}/{framework}/manifest.jsonl",
            }
            for dataset, framework in rows
        ],
    }


if __name__ == "__main__":
    unittest.main()
