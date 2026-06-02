import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.audit_algorithm_dataset_traceability import (
    FORMAT_VERSION,
    build_algorithm_dataset_traceability,
    main,
    render_markdown_traceability,
)


class AuditAlgorithmDatasetTraceabilityTest(unittest.TestCase):
    def test_traceability_covers_every_reproduction_framework(self) -> None:
        payload = build_algorithm_dataset_traceability()
        rows = {row["framework_name"]: row for row in payload["rows"]}

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["status"], "pass")
        self.assertEqual(payload["summary"]["algorithms"], len(REPRODUCTION_PLAN))
        self.assertEqual(payload["summary"]["ready"], len(REPRODUCTION_PLAN))
        self.assertEqual(payload["summary"]["issues"], 0)
        self.assertEqual(set(rows), {entry.framework_name for entry in REPRODUCTION_PLAN})

    def test_traceability_links_algorithm_to_dataset_config_case_and_step(self) -> None:
        payload = build_algorithm_dataset_traceability()
        rows = {row["framework_name"]: row for row in payload["rows"]}

        diffusion = rows["DiffusionLTFPlanner"]
        bench2drive = rows["UniDriveVLACompat"]
        navsim = rows["DrivingPDMPlanner"]

        self.assertEqual(diffusion["dataset"], "Waymo E2E/WOD-E2E")
        self.assertEqual(diffusion["trainability_case_id"], "waymo_e2e_fixture")
        self.assertEqual(diffusion["algorithm_step_id"], "A2-waymo-diffusion-open-x-av")
        self.assertEqual(bench2drive["trainability_case_id"], "bench2drive_fixture")
        self.assertEqual(bench2drive["algorithm_step_id"], "A3-bench2drive-unidrive")
        self.assertEqual(navsim["algorithm_step_id"], "A0-navsim-baselines")
        for row in (diffusion, bench2drive, navsim):
            self.assertTrue(Path(row["smoke_config"]).exists())
            self.assertTrue(Path(row["manifest_path"]).exists())
            self.assertTrue(Path(row["window_root"]).exists())
            self.assertEqual(row["issues"], [])
            self.assertTrue(row["ready"])

    def test_markdown_and_cli_outputs_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output_json = root / "traceability.json"
            output_md = root / "traceability.md"

            exit_code = main(["--output-json", str(output_json), "--output-md", str(output_md)])
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertIn("DiffusionLTFPlanner", markdown)
        self.assertIn("waymo_e2e_fixture", markdown)
        self.assertEqual(render_markdown_traceability(payload) + "\n", markdown)


if __name__ == "__main__":
    unittest.main()
