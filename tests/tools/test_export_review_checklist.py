import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.export_review_checklist import (
    DEFAULT_REVIEW_CHECKLIST_JSON_PATH,
    DEFAULT_REVIEW_CHECKLIST_MD_PATH,
    build_review_checklist,
    main,
    render_review_checklist_json,
    render_review_checklist_markdown,
)


class ExportReviewChecklistTest(unittest.TestCase):
    def test_checklist_exposes_review_counts_and_blockers(self) -> None:
        payload = build_review_checklist()
        markdown = render_review_checklist_markdown()

        self.assertEqual(payload["format"], "starvla_drive_review_checklist_v1")
        self.assertEqual(payload["status"], "ready_for_review")
        self.assertEqual(payload["counts"]["planned_frameworks"], 82)
        self.assertEqual(payload["counts"]["dwc_real_trainable_frameworks"], 81)
        self.assertEqual(payload["counts"]["dwc_real_trainable_total"], 82)
        self.assertIn("R3DPACompat needs a fresh DWC/PPU real-data trainability row", markdown)
        self.assertIn("Waymo RFS/export artifact", markdown)
        self.assertIn("Bench2Drive CARLA closed-loop score", markdown)
        self.assertIn("27-row latest public-source DWC gate", markdown)
        self.assertIn("Cloned third_party source is not faithful reproduction.", markdown)
        self.assertIn("docs/starvla_drive_review_decisions.md", markdown)
        self.assertIn("python3 -m starVLA.tools.validate_review_plan --require-lock", markdown)

    def test_decision_lock_table_covers_all_six_review_decisions(self) -> None:
        payload = build_review_checklist()
        keys = {row["key"] for row in payload["decision_locks"]}

        self.assertEqual(
            keys,
            {
                "official_metric_order",
                "first_heavy_direct_vla_backbone",
                "opendrivevla_autovla_scope",
                "post_nuscenes_dwc_gate_order",
                "emerging_2026_algorithm_scope",
                "p2_py123d_scope",
            },
        )

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "checklist.json"
            md_path = Path(tmp_dir) / "checklist.md"

            exit_code = main(["--output-json", str(json_path), "--output-md", str(md_path)])
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = md_path.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], "starvla_drive_review_checklist_v1")
        self.assertIn("# StarVLA-Drive Human Review Checklist", markdown)

    def test_static_review_checklist_docs_are_synced(self) -> None:
        self.assertEqual(
            Path(DEFAULT_REVIEW_CHECKLIST_JSON_PATH).read_text(encoding="utf-8"),
            render_review_checklist_json() + "\n",
        )
        self.assertEqual(
            Path(DEFAULT_REVIEW_CHECKLIST_MD_PATH).read_text(encoding="utf-8"),
            render_review_checklist_markdown() + "\n",
        )


if __name__ == "__main__":
    unittest.main()
