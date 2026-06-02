import json
import tempfile
import unittest
from pathlib import Path

from starVLA.latest_public_source_gate_plan import LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.export_current_review_state import (
    DEFAULT_CURRENT_REVIEW_STATE_JSON_PATH,
    DEFAULT_CURRENT_REVIEW_STATE_MD_PATH,
    build_current_review_state,
    main,
    render_current_review_state_json,
    render_current_review_state_markdown,
)


class ExportCurrentReviewStateTest(unittest.TestCase):
    def test_state_uses_current_framework_source_and_dataset_counts(self) -> None:
        payload = build_current_review_state()

        self.assertEqual(payload["counts"]["planned_frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(payload["counts"]["planned_frameworks"], 82)
        self.assertEqual(payload["counts"]["public_source_rows"], 77)
        self.assertEqual(payload["counts"]["pending_no_public_code_rows"], 12)
        self.assertEqual(payload["counts"]["dwc_real_trainable_frameworks"], 81)
        self.assertEqual(payload["counts"]["dwc_real_trainable_total"], 82)
        self.assertEqual(
            payload["latest_public_source_pending_frameworks"],
            list(LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS),
        )
        self.assertEqual(len(payload["dataset_rows"]), 8)

    def test_markdown_keeps_review_boundaries_current(self) -> None:
        markdown = render_current_review_state_markdown()

        self.assertIn("# StarVLA-Drive Current Review State", markdown)
        self.assertIn("Planned frameworks: `82`", markdown)
        self.assertIn("Public VLA/WMA source rows: `77`", markdown)
        self.assertIn("DWC real trainability: `81/82`", markdown)
        self.assertIn("Latest DWC Rows Still Required", markdown)
        self.assertIn("- `R3DPACompat`", markdown)
        self.assertNotIn("- `GenesisWorldModelCompat`", markdown)
        self.assertNotIn("- `DGGTCompat`", markdown)
        self.assertNotIn("- `DeepSightCompat`", markdown)
        self.assertNotIn("- `DrivePICompat`", markdown)
        self.assertNotIn("- `GenieDriveCompat`", markdown)
        self.assertIn("Faithful SOTA claims: `0`", markdown)
        self.assertNotIn("48/50", markdown)
        self.assertNotIn("48/54", markdown)
        self.assertNotIn("43/43", markdown)
        self.assertNotIn("54/54", markdown)
        self.assertNotIn("53/53", markdown)
        self.assertNotIn("63/63", markdown)

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "state.json"
            md_path = Path(tmp_dir) / "state.md"

            exit_code = main(["--output-json", str(json_path), "--output-md", str(md_path)])
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = md_path.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], "starvla_drive_current_review_state_v1")
        self.assertIn("Dataset Boundary", markdown)

    def test_static_current_review_state_docs_are_synced(self) -> None:
        self.assertEqual(
            Path(DEFAULT_CURRENT_REVIEW_STATE_JSON_PATH).read_text(encoding="utf-8"),
            render_current_review_state_json() + "\n",
        )
        self.assertEqual(
            Path(DEFAULT_CURRENT_REVIEW_STATE_MD_PATH).read_text(encoding="utf-8"),
            render_current_review_state_markdown() + "\n",
        )


if __name__ == "__main__":
    unittest.main()
