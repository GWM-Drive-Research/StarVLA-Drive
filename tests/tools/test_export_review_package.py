import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.export_review_package import (
    DEFAULT_REVIEW_PACKAGE_SUMMARY_JSON_PATH,
    DEFAULT_REVIEW_PACKAGE_SUMMARY_MD_PATH,
    build_review_package_summary,
    main,
    render_review_package_summary_json,
    render_review_package_summary_markdown,
)


class ExportReviewPackageTest(unittest.TestCase):
    def test_summary_exposes_review_counts_and_one_command(self) -> None:
        payload = build_review_package_summary(upstream_max_depth=2, upstream_max_files=200)
        markdown = render_review_package_summary_markdown(payload)

        self.assertEqual(payload["format"], "starvla_drive_review_package_v1")
        self.assertEqual(payload["status"], "ready_for_review")
        self.assertEqual(payload["counts"]["planned_frameworks"], 82)
        self.assertEqual(payload["counts"]["public_source_rows"], 77)
        self.assertEqual(payload["counts"]["external_clones_missing"], 0)
        self.assertEqual(payload["goal_readiness_status"], "evidence_blocked_missing_real_data")
        self.assertEqual(payload["counts"]["goal_blocking_items"], 3)
        self.assertIn("python3 -m starVLA.tools.export_review_package", payload["validation_commands"])
        self.assertIn("StarVLA-Drive Review Package Summary", markdown)
        self.assertIn("Generated Artifacts", markdown)
        self.assertIn("Static Or DWC-Derived Artifacts", markdown)

    def test_cli_writes_temp_package_without_dossiers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            docs_dir = Path(tmp_dir) / "docs"
            exit_code = main(
                [
                    "--docs-dir",
                    str(docs_dir),
                    "--upstream-max-depth",
                    "1",
                    "--upstream-max-files",
                    "80",
                    "--skip-dossiers",
                ]
            )
            summary_path = docs_dir / "starvla_drive_review_package_summary.json"
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            summary_md_exists = (docs_dir / "starvla_drive_review_package_summary.md").exists()
            packet_exists = (docs_dir / "starvla_drive_review_packet.md").exists()
            artifact_index_exists = (docs_dir / "starvla_drive_review_artifact_index.json").exists()
            source_audit_exists = (docs_dir / "third_party_vla_sources.json").exists()
            upstream_readiness_exists = (docs_dir / "upstream_reproduction_readiness.md").exists()
            goal_readiness_exists = (docs_dir / "starvla_drive_goal_readiness.md").exists()

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], "starvla_drive_review_package_v1")
        self.assertEqual(payload["status"], "ready_for_review")
        self.assertTrue(summary_md_exists)
        self.assertTrue(packet_exists)
        self.assertTrue(artifact_index_exists)
        self.assertTrue(source_audit_exists)
        self.assertTrue(upstream_readiness_exists)
        self.assertTrue(goal_readiness_exists)

    def test_static_review_package_summary_docs_are_synced(self) -> None:
        self.assertEqual(
            Path(DEFAULT_REVIEW_PACKAGE_SUMMARY_JSON_PATH).read_text(encoding="utf-8"),
            render_review_package_summary_json() + "\n",
        )
        self.assertEqual(
            Path(DEFAULT_REVIEW_PACKAGE_SUMMARY_MD_PATH).read_text(encoding="utf-8"),
            render_review_package_summary_markdown() + "\n",
        )


if __name__ == "__main__":
    unittest.main()
