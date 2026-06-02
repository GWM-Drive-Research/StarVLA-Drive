import unittest
from types import SimpleNamespace

import numpy as np
import torch

from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.modules.drive_jepa import DriveJEPAConfig, DriveJEPANuScenesModel


def make_cfg(**overrides):
    framework = {
        "name": "DriveJEPAPlanner",
        "action_horizon": 3,
        "action_dim": 6,
        "context_dim": 16,
        "proposal_num": 4,
        "ref_num": 2,
        "tf_num_head": 4,
        "tf_d_ffn": 32,
        "trajectory_weight": 1.0,
        "score_weight": 0.1,
        "mtd_weight": 0.2,
        "inter_weight": 0.01,
    }
    framework.update(overrides)
    return SimpleNamespace(
        framework=SimpleNamespace(**framework),
        datasets=SimpleNamespace(
            vla_data=SimpleNamespace(
                manifest_path="examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl",
                window_root="examples/nuScenes/fixtures/manifest_smoke",
                image_size=(8, 8),
                include_state=True,
                per_device_batch_size=1,
                num_workers=0,
            )
        ),
    )


class DriveJEPAPlannerTest(unittest.TestCase):
    def test_nuscenes_manifest_forward_returns_multimodal_drive_jepa_losses(self) -> None:
        cfg = make_cfg()
        batch = next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
        batch[0]["world_targets"] = {
            "drive_jepa_pseudo_proposals": np.stack(
                [
                    batch[0]["action"],
                    batch[0]["action"] + np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
                ],
                axis=0,
            )
        }
        model = build_framework(cfg)

        output = model.forward(batch)
        prediction = model.predict_action(batch)

        self.assertEqual(output["proposals"].shape, (1, 4, 3, 6))
        self.assertEqual(output["proposal_scores"].shape, (1, 4))
        self.assertEqual(len(output["proposal_list"]), 2)
        self.assertIn("trajectory_loss", output)
        self.assertIn("proposal_score_loss", output)
        self.assertIn("mtd_loss", output)
        self.assertTrue(torch.isfinite(output["action_loss"]))
        self.assertEqual(prediction["normalized_actions"].shape, (1, 3, 6))
        self.assertEqual(prediction["proposal_scores"].shape, (1, 4))

    def test_lightweight_drive_jepa_core_selects_best_scored_proposal(self) -> None:
        config = DriveJEPAConfig(
            action_horizon=3,
            action_dim=6,
            context_dim=16,
            proposal_num=4,
            ref_num=2,
            tf_num_head=4,
            tf_d_ffn=32,
        )
        model = DriveJEPANuScenesModel(config)
        scene_tokens = torch.randn(2, 5, 16)
        ego_status = torch.randn(2, 11)

        output = model(scene_tokens=scene_tokens, ego_status=ego_status)

        self.assertEqual(output["proposals"].shape, (2, 4, 3, 6))
        self.assertEqual(output["trajectory"].shape, (2, 3, 6))
        selected = output["proposal_scores"].argmax(dim=1)
        expected = output["proposals"][torch.arange(2), selected]
        torch.testing.assert_close(output["trajectory"], expected)

    def test_planner_accepts_cached_drive_jepa_scene_tokens(self) -> None:
        cfg = make_cfg()
        batch = next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
        batch[0]["world_targets"] = {
            "drive_jepa_scene_tokens": np.ones((5, 16), dtype=np.float32),
        }
        model = build_framework(cfg)

        output = model.forward(batch)

        self.assertEqual(output["proposals"].shape, (1, 4, 3, 6))
        self.assertTrue(torch.isfinite(output["action_loss"]))


if __name__ == "__main__":
    unittest.main()
