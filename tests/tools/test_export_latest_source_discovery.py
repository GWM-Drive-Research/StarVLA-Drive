import json
import tempfile
import unittest
from pathlib import Path

from starVLA.latest_source_discovery_plan import (
    SOURCE_DISCOVERY_BUCKETS,
    bucket_pending_names,
    bucket_source_names,
)
from starVLA.tools.export_latest_source_discovery import (
    DEFAULT_LATEST_SOURCE_DISCOVERY_JSON_PATH,
    DEFAULT_LATEST_SOURCE_DISCOVERY_MD_PATH,
    build_latest_source_discovery,
    main,
    render_latest_source_discovery_json,
    render_latest_source_discovery_markdown,
)


class ExportLatestSourceDiscoveryTest(unittest.TestCase):
    def test_company_and_university_buckets_cover_expected_latest_sources(self) -> None:
        payload = build_latest_source_discovery()
        bucket_ids = {bucket["bucket_id"] for bucket in payload["buckets"]}
        source_names = set(bucket_source_names())
        pending_names = set(bucket_pending_names())

        self.assertEqual(payload["format"], "starvla_latest_autodrive_vla_source_discovery_v1")
        self.assertEqual(payload["status"], "pass")
        self.assertEqual(payload["counts"]["open_source_sources"], 77)
        self.assertEqual(payload["counts"]["starvla_mapped_frameworks"], 72)
        self.assertEqual(payload["counts"]["pending_no_public_code_sources"], 12)
        self.assertIn("xiaomi_ev_research", bucket_ids)
        self.assertIn("li_auto_ad", bucket_ids)
        self.assertIn("xpeng_related", bucket_ids)
        self.assertIn("huawei_associated", bucket_ids)
        self.assertIn("university_open_academic", bucket_ids)
        self.assertIn("Genesis", source_names)
        self.assertIn("DGGT", source_names)
        self.assertIn("EvoDriveVLA", source_names)
        self.assertIn("GenieDrive", source_names)
        self.assertIn("DeepSight", source_names)
        self.assertIn("HERMES++", source_names)
        self.assertIn("R3DPA", source_names)
        self.assertIn("SimScale", source_names)
        self.assertIn("RAD-2", source_names)
        self.assertIn("DVGT-2", source_names)
        self.assertIn("CoWVLA", source_names)
        self.assertIn("DIVE", source_names)
        self.assertIn("StateTransformer-2", source_names)
        self.assertIn("VLA-World", pending_names)
        self.assertIn("XPENG VLA 2.0 / X-World", pending_names)
        self.assertIn("DriveVLM-RL", pending_names)
        self.assertIn("GEM", pending_names)
        self.assertEqual(payload["missing_expected_sources"], [])
        self.assertEqual(payload["unmapped_pending_sources"], [])

    def test_every_bucket_has_reviewable_rows_or_pending_rows(self) -> None:
        payload = build_latest_source_discovery()
        self.assertEqual(len(payload["buckets"]), len(SOURCE_DISCOVERY_BUCKETS))

        for bucket in payload["buckets"]:
            with self.subTest(bucket=bucket["bucket_id"]):
                self.assertTrue(bucket["open_source_rows"] or bucket["pending_rows"])
                self.assertTrue(bucket["notes"])

    def test_markdown_mentions_source_only_and_dwc_boundaries(self) -> None:
        markdown = render_latest_source_discovery_markdown()

        self.assertIn("# Latest Autonomous-Driving VLA/WMA Source Discovery", markdown)
        self.assertIn("Xiaomi Research / Xiaomi EV / Xiaomi MLab", markdown)
        self.assertIn("Li Auto AD", markdown)
        self.assertIn("XPENG VLA 2.0 / X-World", markdown)
        self.assertIn("VLA-World", markdown)
        self.assertIn("GenesisWorldModelCompat", markdown)
        self.assertIn("DGGTCompat", markdown)
        self.assertIn("DeepSightCompat", markdown)
        self.assertIn("R3DPACompat", markdown)
        self.assertIn("CoWVLACompat", markdown)
        self.assertIn("LightVLACompat", markdown)
        self.assertIn("StateTransformerPlanner", markdown)
        self.assertIn("does not mean faithful SOTA reproduction", markdown)

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "latest_sources.json"
            md_path = Path(tmp_dir) / "latest_sources.md"

            exit_code = main(["--output-json", str(json_path), "--output-md", str(md_path)])
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = md_path.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "pass")
        self.assertIn("Company And University Buckets", markdown)

    def test_static_latest_source_discovery_docs_are_synced(self) -> None:
        self.assertEqual(
            Path(DEFAULT_LATEST_SOURCE_DISCOVERY_JSON_PATH).read_text(encoding="utf-8"),
            render_latest_source_discovery_json() + "\n",
        )
        self.assertEqual(
            Path(DEFAULT_LATEST_SOURCE_DISCOVERY_MD_PATH).read_text(encoding="utf-8"),
            render_latest_source_discovery_markdown() + "\n",
        )


if __name__ == "__main__":
    unittest.main()
