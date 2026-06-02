import unittest
from types import SimpleNamespace

import numpy as np
import torch

from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.modules.unidrive_vla import command_index_from_example


def make_unidrive_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        framework=SimpleNamespace(
            name="UniDriveVLACompat",
            action_horizon=3,
            action_dim=6,
            context_dim=16,
            command_count=6,
            plan_anchor_modes=4,
            task_query_tokens={"det": 1, "map": 1, "ego": 1, "motion": 1},
            anchor_loss_weight=0.2,
            best_mode_loss_weight=0.5,
        ),
        datasets=SimpleNamespace(
            vla_data=SimpleNamespace(
                manifest_path="examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl",
                window_root="examples/Bench2Drive/fixtures/manifest_smoke",
                image_size=(8, 8),
                include_state=True,
                per_device_batch_size=1,
                num_workers=0,
            )
        ),
    )


class UniDriveNativeFrameworkTest(unittest.TestCase):
    def test_command_index_matches_unidrive_bench2drive_command2hot(self) -> None:
        self.assertEqual(command_index_from_example({"metadata": {"window": {"command_near": 1}}}), 0)
        self.assertEqual(command_index_from_example({"metadata": {"window": {"command_near": 6}}}), 5)

        # Upstream Bench2Drive command2hot maps negative commands to raw command 4.
        self.assertEqual(command_index_from_example({"metadata": {"window": {"command_near": -1}}}), 3)

        self.assertEqual(command_index_from_example({"lang": "turn left at the junction"}), 0)
        self.assertEqual(command_index_from_example({"lang": "follow the route"}), 3)

    def test_manifest_dataset_exposes_route_polyline_for_unidrive(self) -> None:
        batch = next(iter(build_dataloader(make_unidrive_cfg(), dataset_py="manifest_dataset")))

        self.assertIn("route_polyline_xy", batch[0])
        self.assertEqual(batch[0]["route_polyline_xy"].shape, (2, 2))
        np.testing.assert_allclose(batch[0]["route_polyline_xy"][1], np.array([10.0, 0.0], dtype=np.float32))

    def test_unidrive_compat_uses_native_anchor_training_terms(self) -> None:
        batch = next(iter(build_dataloader(make_unidrive_cfg(), dataset_py="manifest_dataset")))
        batch[0]["metadata"]["window"]["command_near"] = 4
        model = build_framework(make_unidrive_cfg())

        output = model.forward(batch)
        prediction = model.predict_action(batch)

        for key in ("action_loss", "trajectory_loss", "anchor_loss", "best_mode_loss"):
            self.assertIn(key, output)
            self.assertIsInstance(output[key], torch.Tensor)
            self.assertEqual(output[key].ndim, 0)
            self.assertTrue(torch.isfinite(output[key]))
        self.assertEqual(output["mode_logits"].shape, (1, 4))
        self.assertEqual(prediction["normalized_actions"].shape, (1, 3, 6))
        self.assertEqual(prediction["mode_scores"].shape, (1, 4))
        self.assertEqual(prediction["normalized_actions"].dtype, np.float32)
        self.assertIn("unidrive", model.reproduction_status)


if __name__ == "__main__":
    unittest.main()
