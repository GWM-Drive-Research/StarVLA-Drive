import unittest

import torch

from starVLA.model.modules.agent_tokenizer import AgentTokenizer
from starVLA.model.modules.camera_tokenizer import CameraTokenizer
from starVLA.model.modules.diffusion_trajectory_head import DiffusionTrajectoryHead
from starVLA.model.modules.map_tokenizer import MapTokenizer
from starVLA.model.modules.route_tokenizer import RouteTokenizer
from starVLA.model.modules.scene_encoder import DrivingSceneEncoder
from starVLA.model.modules.trajectory_head import TrajectoryHead


class DrivingModulesTest(unittest.TestCase):
    def test_tokenizers_and_scene_encoder_shapes(self) -> None:
        camera_tokens = CameraTokenizer(output_dim=16)(torch.randn(2, 3, 3, 16, 16))
        route_tokens = RouteTokenizer(output_dim=16)(torch.randn(2, 5, 2))
        map_tokens = MapTokenizer(output_dim=16)(torch.randn(2, 3, 5, 2))
        agent_tokens = AgentTokenizer(output_dim=16)(torch.randn(2, 4, 5), torch.randn(2, 4, 2))

        encoded = DrivingSceneEncoder(context_dim=16)(
            camera_tokens=camera_tokens,
            route_tokens=torch.cat([route_tokens, map_tokens], dim=1),
            agent_tokens=agent_tokens,
            ego_history=torch.randn(2, 6, 3),
        )

        self.assertEqual(camera_tokens.shape, (2, 3, 16))
        self.assertEqual(route_tokens.shape, (2, 1, 16))
        self.assertEqual(map_tokens.shape, (2, 1, 16))
        self.assertEqual(agent_tokens.shape, (2, 1, 16))
        self.assertEqual(encoded["context_tokens"].shape, (2, 7, 16))
        self.assertEqual(encoded["pooled_context"].shape, (2, 16))

    def test_driving_modules_accept_float_inputs_with_bfloat16_weights(self) -> None:
        camera_tokenizer = CameraTokenizer(output_dim=16).to(dtype=torch.bfloat16)
        route_tokenizer = RouteTokenizer(output_dim=16).to(dtype=torch.bfloat16)
        scene_encoder = DrivingSceneEncoder(context_dim=16).to(dtype=torch.bfloat16)
        trajectory_head = TrajectoryHead(context_dim=16, action_horizon=4, action_dim=6).to(dtype=torch.bfloat16)

        camera_tokens = camera_tokenizer(torch.randn(2, 3, 3, 8, 8, dtype=torch.float32))
        route_tokens = route_tokenizer(torch.randn(2, 5, 2, dtype=torch.float32))
        encoded = scene_encoder(
            camera_tokens=camera_tokens,
            route_tokens=route_tokens,
            ego_history=torch.randn(2, 2, 3, dtype=torch.float32),
        )
        prediction = trajectory_head(encoded["pooled_context"])
        loss = trajectory_head.loss(
            prediction,
            torch.randn(2, 4, 6, dtype=torch.float32),
            torch.ones(2, 4, dtype=torch.bool),
        )

        self.assertEqual(camera_tokens.dtype, torch.bfloat16)
        self.assertEqual(route_tokens.dtype, torch.bfloat16)
        self.assertEqual(encoded["pooled_context"].dtype, torch.bfloat16)
        self.assertEqual(prediction.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(loss))

    def test_trajectory_head_outputs_and_masked_loss(self) -> None:
        head = TrajectoryHead(context_dim=16, action_horizon=4, action_dim=6)
        context = torch.randn(2, 16)
        target = torch.randn(2, 4, 6)
        mask = torch.tensor([[True, True, False, False], [True, True, True, False]])

        pred = head(context)
        loss = head.loss(pred, target, mask)

        self.assertEqual(pred.shape, (2, 4, 6))
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))

    def test_trajectory_head_weighted_loss_can_focus_on_xy(self) -> None:
        prediction = torch.zeros(1, 2, 4)
        target = torch.tensor([[[3.0, 4.0, 100.0, 100.0], [0.0, 2.0, 100.0, 100.0]]])
        mask = torch.tensor([[True, True]])

        loss = TrajectoryHead.loss(prediction, target, mask, loss_weights=torch.tensor([1.0, 1.0, 0.0, 0.0]))

        self.assertEqual(float(loss), 7.25)

    def test_diffusion_trajectory_head_predicts_noise_and_masked_loss(self) -> None:
        head = DiffusionTrajectoryHead(context_dim=16, action_horizon=4, action_dim=6, num_diffusion_steps=8)
        context = torch.randn(2, 16)
        target = torch.randn(2, 4, 6)
        mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
        timesteps = torch.tensor([0, 7], dtype=torch.long)
        noise = torch.randn_like(target)

        output = head(context, target, mask=mask, timesteps=timesteps, noise=noise)

        self.assertEqual(output["pred_noise"].shape, (2, 4, 6))
        self.assertEqual(output["noisy_actions"].shape, (2, 4, 6))
        self.assertEqual(output["diffusion_loss"].ndim, 0)
        self.assertTrue(torch.isfinite(output["diffusion_loss"]))


if __name__ == "__main__":
    unittest.main()
