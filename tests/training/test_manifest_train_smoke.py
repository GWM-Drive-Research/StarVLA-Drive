import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.reproduction_plan import REPRODUCTION_PLAN

MANIFEST_SMOKE_CONFIGS = (
    "examples/NAVSIM/train_files/manifest_smoke.yaml",
    "examples/nuScenes/train_files/manifest_smoke.yaml",
    "examples/WaymoE2E/train_files/manifest_smoke.yaml",
    "examples/Bench2Drive/train_files/manifest_smoke.yaml",
    "examples/Argoverse2/train_files/manifest_smoke.yaml",
    "examples/nuPlan/train_files/manifest_smoke.yaml",
    "examples/KITTI360/train_files/manifest_smoke.yaml",
    "examples/PandaSet/train_files/manifest_smoke.yaml",
)


def make_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        framework=SimpleNamespace(
            name="DrivingTrajectorySmoke",
            action_horizon=3,
            action_dim=6,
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


def to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [to_namespace(item) for item in value]
    return value


def load_manifest_smoke_cfg(path: str) -> SimpleNamespace:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return to_namespace(payload)


def load_yaml_cfg(path: str) -> SimpleNamespace:
    return to_namespace(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


class ManifestTrainSmokeTest(unittest.TestCase):
    def test_manifest_batch_reaches_registered_framework_and_returns_action_loss(self) -> None:
        cfg = make_cfg()
        batch = next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
        model = build_framework(cfg)

        output = model.forward(batch)

        self.assertIn("action_loss", output)
        self.assertIsInstance(output["action_loss"], torch.Tensor)
        self.assertEqual(output["action_loss"].ndim, 0)
        self.assertTrue(torch.isfinite(output["action_loss"]))
        self.assertGreater(float(output["action_loss"].detach()), 0.0)

    def test_manifest_action_loss_drives_parameter_update(self) -> None:
        cfg = make_cfg()
        batch = next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
        model = build_framework(cfg)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

        before = model.trajectory.detach().clone()
        loss = model.forward(batch)["action_loss"]
        loss.backward()
        optimizer.step()

        self.assertFalse(torch.allclose(before, model.trajectory.detach()))

    def test_manifest_dataloader_saves_training_statistics_under_output_dir(self) -> None:
        cfg = make_cfg()
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg.output_dir = tmp_dir
            next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
            stats_path = Path(tmp_dir) / "dataset_statistics.json"
            payload = json.loads(stats_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["manifest_dataset"]["num_trajectories"], 1)
        self.assertEqual(payload["manifest_dataset"]["action"]["action_dim"], 6)

    def test_all_public_manifest_smoke_configs_are_trainable(self) -> None:
        for config_path in MANIFEST_SMOKE_CONFIGS:
            with self.subTest(config_path=config_path):
                cfg = load_manifest_smoke_cfg(config_path)
                dataset_py = getattr(cfg.datasets.vla_data, "dataset_py", None)
                batch = next(iter(build_dataloader(cfg, dataset_py=dataset_py)))
                model = build_framework(cfg)
                output = model.forward(batch)

                self.assertEqual(cfg.framework.name, "DrivingTrajectorySmoke")
                self.assertEqual(dataset_py, "manifest_dataset")
                self.assertEqual(batch[0]["action"].shape, (3, 6))
                self.assertTrue(torch.isfinite(output["action_loss"]))

    def test_all_reproduction_algorithm_smoke_configs_are_trainable(self) -> None:
        for entry in REPRODUCTION_PLAN:
            with self.subTest(framework_name=entry.framework_name):
                cfg = load_yaml_cfg(entry.smoke_config)
                dataset_py = getattr(cfg, "dataset_py", getattr(cfg.datasets.vla_data, "dataset_py", None))
                batch = next(iter(build_dataloader(cfg, dataset_py=dataset_py)))
                model = build_framework(cfg)
                output = model.forward(batch)

                self.assertEqual(batch[0]["action"].shape, (3, 6))
                self.assertTrue(torch.isfinite(output["action_loss"]))

    def test_predict_action_returns_batch_trajectory_shape(self) -> None:
        cfg = make_cfg()
        batch = next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
        model = build_framework(cfg)

        output = model.predict_action(batch)

        self.assertEqual(output["normalized_actions"].shape, (1, 3, 6))
        self.assertEqual(output["normalized_actions"].dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
