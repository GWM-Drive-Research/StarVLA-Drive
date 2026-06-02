import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image

from starVLA.eval.navsim_agent import StarVLANAVSIMAgent, navsim_agent_input_to_starvla_example


class FakeModel:
    def __init__(self, trajectory: np.ndarray) -> None:
        self.trajectory = trajectory
        self.calls = 0

    def eval(self):
        return self

    def predict_action(self, examples):
        self.calls += 1
        self.last_examples = examples
        batch = np.expand_dims(self.trajectory, axis=0).astype(np.float32)
        return {"normalized_actions": batch}


def fake_agent_input() -> SimpleNamespace:
    image = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))
    camera = SimpleNamespace(image=image)
    cameras = SimpleNamespace(cam_f0=camera)
    ego_status = SimpleNamespace(
        ego_pose=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        ego_velocity=np.array([2.0, 0.0, 0.0], dtype=np.float32),
        driving_command="go straight",
    )
    return SimpleNamespace(
        token="token-1",
        cameras=[cameras],
        ego_statuses=[ego_status],
    )


class StarVLANAVSIMAgentTest(unittest.TestCase):
    def test_agent_input_converts_to_starvla_example(self) -> None:
        example = navsim_agent_input_to_starvla_example(
            fake_agent_input(),
            camera_names=("cam_f0",),
            image_size=(8, 8),
        )

        self.assertEqual(example["sample_id"], "token-1")
        self.assertEqual(example["lang"], "go straight")
        self.assertEqual(len(example["image"]), 1)
        self.assertEqual(example["state"].shape, (1, 3))

    def test_compute_trajectory_returns_navsim_style_trajectory(self) -> None:
        model = FakeModel(
            np.array(
                [
                    [1.0, 0.0, 0.0, 2.0, 0.0, 1.0],
                    [2.0, 0.1, 0.0, 2.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
        )
        agent = StarVLANAVSIMAgent(
            model=model,
            camera_names=("cam_f0",),
            action_horizon=3,
            action_dim=6,
            trajectory_interval_s=0.5,
            image_size=(8, 8),
        )
        agent.initialize()

        trajectory = agent.compute_trajectory(fake_agent_input())

        self.assertEqual(model.calls, 1)
        self.assertEqual(trajectory.poses.shape, (3, 3))
        np.testing.assert_allclose(trajectory.poses[0], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(trajectory.poses[-1], [2.0, 0.1, 0.0])

    def test_get_sensor_config_requests_selected_cameras(self) -> None:
        agent = StarVLANAVSIMAgent(model=FakeModel(np.zeros((3, 6), dtype=np.float32)), camera_names=("cam_f0",))

        sensor_config = agent.get_sensor_config()

        self.assertTrue(sensor_config.cam_f0)
        self.assertFalse(sensor_config.cam_b0)
        self.assertFalse(sensor_config.lidar_pc)

    def test_public_navsim_agent_config_targets_starvla_agent(self) -> None:
        payload = yaml.safe_load(Path("examples/NAVSIM/eval_files/starvla_navsim_agent.yaml").read_text())

        self.assertEqual(payload["_target_"], "starVLA.eval.navsim_agent.StarVLANAVSIMAgent")
        self.assertEqual(payload["camera_names"], ["cam_f0"])
        self.assertEqual(payload["action_horizon"], 40)


if __name__ == "__main__":
    unittest.main()
