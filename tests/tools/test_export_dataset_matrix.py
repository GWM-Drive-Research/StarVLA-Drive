import json
import tempfile
import unittest
from pathlib import Path

import yaml

from starVLA.dataset_plan import DATASET_PLAN, P0, PRIVATE_GATED, dataset_names
from starVLA.tools.export_dataset_matrix import main, render_dataset_matrix


class ExportDatasetMatrixTest(unittest.TestCase):
    def test_plan_covers_required_datasets(self) -> None:
        expected = {
            "NAVSIM/OpenScene",
            "nuScenes mini",
            "Waymo E2E/WOD-E2E",
            "Bench2Drive",
            "Argoverse 2",
            "nuPlan",
            "KITTI-360",
            "PandaSet",
            "Physical-AI/Alpamayo-style data",
        }

        self.assertEqual(set(dataset_names()), expected)

    def test_public_entries_have_existing_public_fixture_and_train_config(self) -> None:
        for entry in DATASET_PLAN:
            if entry.priority == PRIVATE_GATED:
                continue
            with self.subTest(dataset=entry.dataset):
                self.assertIsNotNone(entry.public_fixture_manifest)
                self.assertIsNotNone(entry.public_fixture_root)
                self.assertIsNotNone(entry.public_train_config)
                self.assertTrue(Path(entry.public_fixture_manifest or "").exists())
                self.assertTrue(Path(entry.public_fixture_root or "").exists())
                self.assertTrue(Path(entry.public_train_config or "").exists())

    def test_public_train_configs_are_full_manifest_training_configs(self) -> None:
        for entry in DATASET_PLAN:
            if entry.priority == PRIVATE_GATED:
                continue
            with self.subTest(dataset=entry.dataset):
                payload = yaml.safe_load(Path(entry.public_train_config or "").read_text(encoding="utf-8"))
                vla_data = payload["datasets"]["vla_data"]

                self.assertEqual(payload["framework"]["name"], "DrivingTrajectorySmoke")
                self.assertEqual(payload["framework"]["action_horizon"], 3)
                self.assertEqual(payload["framework"]["action_dim"], 6)
                self.assertEqual(vla_data["dataset_py"], "manifest_dataset")
                self.assertEqual(vla_data["manifest_path"], entry.public_fixture_manifest)
                self.assertEqual(vla_data["window_root"], entry.public_fixture_root)
                self.assertEqual(payload["trainer"]["max_train_steps"], 1)

    def test_every_entry_has_review_evidence_fields(self) -> None:
        for entry in DATASET_PLAN:
            with self.subTest(dataset=entry.dataset):
                self.assertTrue(entry.adapter)
                self.assertTrue(entry.real_data_gate)
                self.assertTrue(entry.trainability_done_when)
                self.assertTrue(entry.metric_gate)
                self.assertTrue(entry.next_evidence)
                self.assertTrue(entry.status)

    def test_renders_json_from_structured_plan(self) -> None:
        payload = json.loads(render_dataset_matrix(output_format="json"))

        self.assertEqual(len(payload), len(DATASET_PLAN))
        self.assertEqual(payload[0]["dataset"], "NAVSIM/OpenScene")
        self.assertEqual(payload[0]["priority"], P0)
        self.assertIn("trainability_done_when", payload[0])

    def test_renders_markdown_from_structured_plan(self) -> None:
        payload = render_dataset_matrix(output_format="markdown")

        self.assertIn("| Dataset | Priority |", payload)
        self.assertIn("NAVSIM/OpenScene", payload)
        self.assertIn("Bench2Drive", payload)

    def test_rejects_unknown_format(self) -> None:
        with self.assertRaises(ValueError):
            render_dataset_matrix(output_format="yaml")

    def test_cli_writes_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output = Path(tmp_dir) / "dataset_matrix.md"

            exit_code = main(["--format", "markdown", "--output", str(output)])

            self.assertEqual(exit_code, 0)
            self.assertIn("NAVSIM/OpenScene", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
