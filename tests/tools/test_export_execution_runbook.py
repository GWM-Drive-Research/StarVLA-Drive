import tempfile
import unittest
from pathlib import Path

from starVLA.roadmap_plan import REVIEW_DECISION_TEMPLATE_PATH
from starVLA.tools.export_execution_runbook import main, render_execution_runbook


class ExportExecutionRunbookTest(unittest.TestCase):
    def test_current_locked_runbook_is_executable(self) -> None:
        runbook = render_execution_runbook()

        self.assertIn("# StarVLA-Drive Execution Runbook", runbook)
        self.assertIn("Status: implementation-locked", runbook)
        self.assertIn("This runbook is generated from the current locked review decisions.", runbook)
        self.assertIn("## Active Dataset Gates", runbook)
        self.assertIn("G0-public-fixture-trainability", runbook)
        self.assertIn("G4-bench2drive-route-conversion", runbook)

    def test_recommended_preview_runbook_lists_active_work_and_evidence(self) -> None:
        runbook = render_execution_runbook(use_recommended_preview=True)

        self.assertIn("Status: recommended preview", runbook)
        self.assertIn("This runbook does not fill `docs/starvla_drive_review_decisions.md`.", runbook)
        self.assertIn("## Active Dataset Gates", runbook)
        self.assertIn("G0-public-fixture-trainability", runbook)
        self.assertIn("G4-bench2drive-route-conversion", runbook)
        self.assertIn("## Active Algorithm Steps", runbook)
        self.assertIn("A0-navsim-baselines", runbook)
        self.assertIn("A6-reasoning-vla-alpamayo", runbook)
        self.assertIn("## Completed Algorithm Steps", runbook)
        self.assertIn("A8-latest-open-vla-wma-expansion", runbook)
        self.assertIn("## Active Evidence Contracts", runbook)
        self.assertIn("## Completed Evidence Contracts", runbook)
        self.assertIn("evidence:A8-latest-open-vla-wma-expansion", runbook)
        self.assertIn("evidence:G0-public-fixture-trainability", runbook)
        self.assertIn("## Implementation Evidence Ledger", runbook)
        self.assertIn("starVLA.tools.build_review_evidence_bundle", runbook)
        self.assertIn("starVLA.tools.audit_algorithm_dataset_traceability", runbook)
        self.assertIn("starVLA.tools.export_training_launch_matrix", runbook)
        self.assertIn("starVLA.tools.run_latest_public_source_dwc_gate", runbook)
        self.assertIn("$STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE", runbook)
        self.assertIn("--nuplan-manifest \"$STARVLA_DWC_NUPLAN_MANIFEST\"", runbook)
        self.assertIn("--nuplan-root \"$STARVLA_DWC_NUPLAN_ROOT\"", runbook)
        self.assertIn("--kitti360-manifest \"$STARVLA_DWC_KITTI360_MANIFEST\"", runbook)
        self.assertIn("--kitti360-root \"$STARVLA_DWC_KITTI360_ROOT\"", runbook)
        self.assertIn("27-row latest-source slice", runbook)
        self.assertNotIn("DriveJEPAPlanner only", runbook)
        self.assertIn("starVLA.tools.resolve_dwc_launch_environment", runbook)
        self.assertIn("starVLA.tools.implementation_evidence_ledger", runbook)
        self.assertIn("starVLA.tools.audit_official_blockers", runbook)
        self.assertIn("starVLA.eval.waymo_rfs_artifact", runbook)
        self.assertIn("starVLA.tools.export_official_remediation_plan", runbook)
        self.assertIn("starVLA.tools.export_p2_dataset_remediation_plan", runbook)
        self.assertIn("starVLA.tools.audit_dwc_sota_readiness", runbook)
        self.assertIn("starVLA.tools.export_algorithm_promotion_plan", runbook)
        self.assertIn("starVLA.tools.export_reproduction_review_dossier", runbook)
        self.assertIn("starVLA.tools.build_reproduction_candidate_bundle", runbook)
        self.assertIn("starVLA.tools.validate_reproduction_artifact_overrides", runbook)
        self.assertIn("starVLA.tools.export_reproduction_artifact_registry", runbook)
        self.assertIn("starVLA.tools.audit_reproduction_fidelity", runbook)
        self.assertIn("--implementation-ledger \"$STARVLA_IMPLEMENTATION_LEDGER_JSON\"", runbook)
        self.assertIn("starVLA.tools.confirm_dwc_sota_suite", runbook)
        self.assertIn("SOTA-readiness matrix", runbook)
        self.assertIn("Required artifacts", runbook)
        self.assertIn("Validation commands", runbook)
        self.assertIn("Storage policy", runbook)
        self.assertIn("## Backlog", runbook)
        self.assertIn("A7-emerging-2026-review-backlog", runbook)

    def test_cli_writes_recommended_preview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "execution_runbook.md"

            exit_code = main(["--recommended-preview", "--output", str(output_path)])

            runbook = output_path.read_text(encoding="utf-8")
        self.assertEqual(exit_code, 0)
        self.assertIn("Status: recommended preview", runbook)
        self.assertIn("Active evidence contracts", runbook)

    def test_locked_decision_file_renders_executable_runbook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            decision_path = Path(tmp_dir) / "decisions.md"
            decision_path.write_text(_filled_decision_text(), encoding="utf-8")

            runbook = render_execution_runbook(decision_path=decision_path)

        self.assertIn("Status: implementation-locked", runbook)
        self.assertIn("This runbook is generated from the current locked review decisions.", runbook)
        self.assertIn("## Active Dataset Gates", runbook)
        self.assertIn("G2-navsim-official-metric", runbook)
        self.assertIn("## Active Evidence Contracts", runbook)
        self.assertIn("## Implementation Evidence Ledger", runbook)
        self.assertIn("evidence:A6-reasoning-vla-alpamayo", runbook)

    def test_cli_accepts_custom_decision_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            decision_path = Path(tmp_dir) / "decisions.md"
            output_path = Path(tmp_dir) / "execution_runbook.md"
            decision_path.write_text(_filled_decision_text(), encoding="utf-8")

            exit_code = main(["--decisions", str(decision_path), "--output", str(output_path)])

            runbook = output_path.read_text(encoding="utf-8")
        self.assertEqual(exit_code, 0)
        self.assertIn("Status: implementation-locked", runbook)
        self.assertIn("Active dataset gates: 5", runbook)
        self.assertIn("Completed algorithm steps outside active/backlog: 1", runbook)
        self.assertIn("Implementation Evidence Ledger", runbook)

    def test_static_recommended_preview_is_synced(self) -> None:
        expected = render_execution_runbook(use_recommended_preview=True) + "\n"
        actual = Path("docs/starvla_drive_execution_runbook.md").read_text(encoding="utf-8")

        self.assertEqual(actual, expected)


def _filled_decision_text() -> str:
    decision_text = Path(REVIEW_DECISION_TEMPLATE_PATH).read_text(encoding="utf-8")
    replacements = {
        "official_metric_order = TBD": "official_metric_order = navsim_first",
        "first_heavy_direct_vla_backbone = TBD": "first_heavy_direct_vla_backbone = qwen",
        "opendrivevla_autovla_scope = TBD": "opendrivevla_autovla_scope = opendrive_first_auto_backlog",
        "post_nuscenes_dwc_gate_order = TBD": "post_nuscenes_dwc_gate_order = waymo_first",
        "emerging_2026_algorithm_scope = TBD": "emerging_2026_algorithm_scope = tracked_backlog",
        "p2_py123d_scope = TBD": "p2_py123d_scope = fixture_only",
    }
    for old, new in replacements.items():
        decision_text = decision_text.replace(old, new)
    return decision_text


if __name__ == "__main__":
    unittest.main()
