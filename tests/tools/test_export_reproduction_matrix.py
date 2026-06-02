import json
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.export_reproduction_matrix import render_reproduction_matrix


class ExportReproductionMatrixTest(unittest.TestCase):
    def test_renders_json_from_structured_plan(self) -> None:
        payload = json.loads(render_reproduction_matrix(output_format="json"))

        self.assertEqual(len(payload), len(REPRODUCTION_PLAN))
        self.assertEqual(payload[0]["framework_name"], "DrivingPDMPlanner")
        self.assertEqual(payload[0]["claim_level"], "smoke_or_compatibility")
        self.assertIn("next_evidence", payload[0])
        framework_names = {entry["framework_name"] for entry in payload}
        self.assertIn("OpenDriveVLACompat", framework_names)
        self.assertIn("MindVLAU1Compat", framework_names)

    def test_renders_markdown_from_structured_plan(self) -> None:
        payload = render_reproduction_matrix(output_format="markdown")

        self.assertIn("| Family | Framework |", payload)
        self.assertIn("DrivingPDMPlanner", payload)
        self.assertIn("DiffusionLTFPlanner", payload)
        self.assertIn("StyleVLACompat", payload)
        self.assertIn("smoke_or_compatibility", payload)

    def test_static_reproduction_doc_mentions_all_frameworks(self) -> None:
        doc = Path("docs/reproduction_matrix.md").read_text(encoding="utf-8")

        for entry in REPRODUCTION_PLAN:
            with self.subTest(framework_name=entry.framework_name):
                self.assertIn(entry.framework_name, doc)
                self.assertIn(entry.smoke_config, doc)

    def test_rejects_unknown_format(self) -> None:
        with self.assertRaises(ValueError):
            render_reproduction_matrix(output_format="yaml")


if __name__ == "__main__":
    unittest.main()
