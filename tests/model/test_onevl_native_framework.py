import unittest
from types import SimpleNamespace

import numpy as np
import torch

from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.modules.onevl import format_onevl_latent_prefix, parse_onevl_trajectory_text
from starVLA.model.modules.onevl_upstream import LatentCoTConfig, onevl_latent_prefix


def make_onevl_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        framework=SimpleNamespace(
            name="OneVLCompat",
            action_horizon=3,
            action_dim=6,
            context_dim=16,
            num_visual_latents=4,
            num_language_latents=2,
            language_aux_loss_weight=0.1,
            visual_aux_loss_weight=0.1,
        ),
        datasets=SimpleNamespace(
            vla_data=SimpleNamespace(
                manifest_path="examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl",
                window_root="examples/NAVSIM/fixtures/manifest_smoke",
                image_size=(8, 8),
                include_state=True,
                per_device_batch_size=1,
                num_workers=0,
            )
        ),
    )


class OneVLNativeFrameworkTest(unittest.TestCase):
    def test_latent_prefix_matches_upstream_contract(self) -> None:
        expected = (
            "<|start-latent-vis|>"
            "<|latent-vis|><|latent-vis|><|latent-vis|><|latent-vis|>"
            "<|end-latent-vis|>"
            "<|start-latent|><|latent|><|latent|><|end-latent|>"
        )

        self.assertEqual(format_onevl_latent_prefix(num_language_latents=2, num_visual_latents=4), expected)
        self.assertEqual(
            format_onevl_latent_prefix(num_language_latents=2, num_visual_latents=4),
            onevl_latent_prefix(LatentCoTConfig(c_thought=2, c_thought_visual=4)),
        )

    def test_response_parser_uses_upstream_navsim_converter(self) -> None:
        response = (
            "<|start-latent-vis|><|latent-vis|><|end-latent-vis|>"
            "<|start-latent|><|latent|><|end-latent|>"
            "<answer>[1.0, 2.0, 0.1], [3.0, 4.0, 0.2]</answer>"
        )

        trajectory = parse_onevl_trajectory_text(response, expected_horizon=2, action_dim=3)

        np.testing.assert_allclose(
            trajectory,
            np.asarray([[1.0, 2.0, 0.1], [3.0, 4.0, 0.2]], dtype=np.float32),
        )

    def test_onevl_compat_uses_dual_auxiliary_training_terms(self) -> None:
        batch = next(iter(build_dataloader(make_onevl_cfg(), dataset_py="manifest_dataset")))
        batch[0]["metadata"]["window"]["think_steps"] = "The route is clear and the ego can continue forward."
        batch[0]["world_targets"]["future_image_tokens"] = "<|visual token 1|><|visual token 2|>"
        model = build_framework(make_onevl_cfg())

        output = model.forward(batch)
        prediction = model.predict_action(batch)

        for key in ("action_loss", "trajectory_loss", "language_aux_loss", "visual_aux_loss"):
            self.assertIn(key, output)
            self.assertIsInstance(output[key], torch.Tensor)
            self.assertEqual(output[key].ndim, 0)
            self.assertTrue(torch.isfinite(output[key]))
        self.assertEqual(prediction["normalized_actions"].shape, (1, 3, 6))
        self.assertEqual(prediction["normalized_actions"].dtype, np.float32)
        self.assertEqual(model.native_planner.onevl_latent_prefix, format_onevl_latent_prefix())
        self.assertIn("onevl", model.reproduction_status)


if __name__ == "__main__":
    unittest.main()
