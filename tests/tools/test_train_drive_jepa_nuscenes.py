import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.train_drive_jepa_nuscenes import (
    DriveJEPANuScenesTrainConfig,
    train_drive_jepa_nuscenes,
)


class TrainDriveJEPANuScenesTest(unittest.TestCase):
    def test_trains_saves_checkpoint_and_writes_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = DriveJEPANuScenesTrainConfig(
                manifest_path="examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl",
                window_root="examples/nuScenes/fixtures/manifest_smoke",
                image_root="examples/nuScenes/fixtures/manifest_smoke",
                output_dir=Path(tmp_dir) / "run",
                max_train_steps=3,
                learning_rate=1e-3,
                seed=7,
            )

            result = train_drive_jepa_nuscenes(cfg)

            self.assertEqual(result["status"], "pass")
            self.assertEqual(result["train"]["steps"], 3)
            self.assertTrue(Path(result["artifacts"]["checkpoint_path"]).exists())
            self.assertTrue(Path(result["artifacts"]["metrics_path"]).exists())
            self.assertGreater(result["train"]["initial_loss"], result["train"]["final_loss"])
            self.assertEqual(result["metrics"]["metric_scope"], "starvla_open_loop_fixture_debug")
            self.assertEqual(result["metrics"]["metric_gate"]["status"], "pass")
            self.assertEqual(result["metrics"]["records"], 1)
            self.assertEqual(result["metrics"]["valid_1s"], 1)

            metrics = json.loads(Path(result["artifacts"]["metrics_path"]).read_text(encoding="utf-8"))
            self.assertEqual(metrics["framework"], "DriveJEPAPlanner")
            self.assertIn("l2_avg", metrics)

    def test_rejects_non_positive_steps(self) -> None:
        with self.assertRaises(ValueError):
            DriveJEPANuScenesTrainConfig(max_train_steps=0)


if __name__ == "__main__":
    unittest.main()
