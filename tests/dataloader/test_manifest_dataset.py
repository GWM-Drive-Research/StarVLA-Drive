import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from starVLA.adapters import (
    Py123DWindowConfig,
    build_window_from_py123d_scene,
    write_manifest_from_py123d_scenes,
)
from starVLA.canonical import CameraFrame, CanonicalDrivingWindow, EgoState, FutureAgentTrajectory, TrajectoryTarget
from starVLA.canonical.coordinates import ego_to_world_points, world_to_ego_points, world_to_ego_poses
from starVLA.canonical.manifest import ManifestRecord, read_manifest, read_window, write_manifest, write_window
from starVLA.canonical.metrics import trajectory_ade, trajectory_fde
from starVLA.dataloader import build_dataloader
from starVLA.dataloader.manifest_collate import collate_driving_samples
from starVLA.dataloader.manifest_dataset import DrivingManifestDataset
from starVLA.dataloader.manifest_stats import compute_action_statistics


def make_window(image_path: str) -> CanonicalDrivingWindow:
    target = TrajectoryTarget(
        values=np.array(
            [
                [1.0, 0.0, 0.0, 2.0, 0.0, 1.0],
                [2.0, 0.5, 0.1, 2.0, 0.0, 1.0],
                [3.0, 1.0, 0.1, 2.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        mask=np.array([True, True, True]),
        dt_s=0.5,
    )
    return CanonicalDrivingWindow(
        dataset="unit",
        split="train",
        scene_id="scene-1",
        sample_id="sample-1",
        timestamp_ns=1_000,
        cameras=(CameraFrame(name="front", image_path=image_path),),
        ego=EgoState(pose_xy_yaw=np.array([10.0, 2.0, 0.0]), velocity_mps=2.0),
        target=target,
        navigation_text="follow the route",
    )


class DrivingPipelineTest(unittest.TestCase):
    def test_coordinate_transforms_round_trip_and_normalize_yaw(self) -> None:
        ego_pose = np.array([0.0, 0.0, np.pi / 2], dtype=np.float32)
        world_points = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)

        ego_points = world_to_ego_points(world_points, ego_pose)
        round_trip = ego_to_world_points(ego_points, ego_pose)
        ego_poses = world_to_ego_poses(np.array([[0.0, 1.0, np.pi]], dtype=np.float32), ego_pose)

        np.testing.assert_allclose(ego_points, np.array([[1.0, 0.0], [0.0, -1.0]]), atol=1e-6)
        np.testing.assert_allclose(round_trip, world_points, atol=1e-6)
        np.testing.assert_allclose(ego_poses[0], np.array([1.0, 0.0, np.pi / 2]), atol=1e-6)

    def test_basic_trajectory_metrics_respect_mask(self) -> None:
        pred = np.array([[0.0, 0.0], [3.0, 4.0], [10.0, 10.0]], dtype=np.float32)
        target = np.zeros((3, 2), dtype=np.float32)
        mask = np.array([True, True, False])

        self.assertAlmostEqual(trajectory_ade(pred, target, mask), 2.5)
        self.assertAlmostEqual(trajectory_fde(pred, target, mask), 5.0)

    def test_window_round_trip_and_manifest_dataset_pack_starvla_sample(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            image_path = root / "front.png"
            Image.fromarray(np.full((12, 20, 3), 128, dtype=np.uint8)).save(image_path)
            window = make_window(str(image_path))
            window_path = root / "windows" / "sample-1.json"
            manifest_path = root / "manifest.jsonl"

            write_window(window, window_path)
            loaded_window = read_window(window_path)
            write_manifest(
                [
                    ManifestRecord(
                        sample_id=window.sample_id,
                        dataset=window.dataset,
                        split=window.split,
                        scene_id=window.scene_id,
                        timestamp_ns=window.timestamp_ns,
                        window_path=str(window_path.relative_to(root)),
                        action_horizon=window.action_horizon,
                        action_dim=window.action_dim,
                    )
                ],
                manifest_path,
            )

            dataset = DrivingManifestDataset(manifest_path, window_root=root, image_size=(16, 16), include_state=True)
            sample = dataset[0]
            batch = collate_driving_samples([sample])
            stats = compute_action_statistics([sample["action"]])

        self.assertEqual(loaded_window.sample_id, window.sample_id)
        self.assertEqual(len(batch), 1)
        self.assertEqual(sample["image"][0].size, (16, 16))
        self.assertEqual(sample["lang"], "follow the route")
        self.assertEqual(sample["action"].shape, (3, 6))
        self.assertEqual(sample["state"].shape, (1, 3))
        self.assertEqual(sample["trainability_scope"], "trajectory_action")
        self.assertEqual(sample["world_targets"], {})
        self.assertEqual(stats["valid_count"], 18)
        np.testing.assert_allclose(stats["mean"][0], 2.0, atol=1e-6)

    def test_public_fixture_loads_through_manifest_dataset(self) -> None:
        fixture_root = Path("examples/nuScenes/fixtures/manifest_smoke")
        dataset = DrivingManifestDataset(
            fixture_root / "manifest.jsonl",
            window_root=fixture_root,
            image_size=(8, 8),
            include_state=True,
        )
        sample = dataset[0]

        self.assertEqual(sample["image"][0].size, (8, 8))
        self.assertEqual(sample["lang"], "follow the route")
        self.assertEqual(sample["action"].shape, (3, 6))
        self.assertEqual(sample["state"].shape, (1, 3))
        self.assertEqual(sample["trainability_scope"], "trajectory_action")

    def test_manifest_dataset_exposes_future_agents_for_planning_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            image_path = root / "front.png"
            Image.fromarray(np.full((12, 20, 3), 128, dtype=np.uint8)).save(image_path)
            base_window = make_window(str(image_path))
            window = CanonicalDrivingWindow(
                dataset=base_window.dataset,
                split=base_window.split,
                scene_id=base_window.scene_id,
                sample_id=base_window.sample_id,
                timestamp_ns=base_window.timestamp_ns,
                cameras=base_window.cameras,
                ego=base_window.ego,
                target=base_window.target,
                future_agents=FutureAgentTrajectory(
                    boxes_xy_yaw_lw=np.zeros((3, 1, 5), dtype=np.float32),
                    mask=np.ones((3, 1), dtype=bool),
                    classes=("vehicle.car",),
                    track_ids=("agent-1",),
                ),
            )
            window_path = root / "windows" / "sample-1.json"
            manifest_path = root / "manifest.jsonl"
            write_window(window, window_path)
            write_manifest(
                [
                    ManifestRecord(
                        sample_id=window.sample_id,
                        dataset=window.dataset,
                        split=window.split,
                        scene_id=window.scene_id,
                        timestamp_ns=window.timestamp_ns,
                        window_path=str(window_path.relative_to(root)),
                    )
                ],
                manifest_path,
            )

            sample = DrivingManifestDataset(manifest_path, window_root=root)[0]

        self.assertIn("future_agents", sample)
        self.assertEqual(sample["future_agents"]["boxes_xy_yaw_lw"].shape, (3, 1, 5))
        self.assertEqual(sample["future_agents"]["classes"], ("vehicle.car",))

    def test_manifest_dataset_exposes_pretraining_only_world_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            image_path = root / "front.png"
            Image.fromarray(np.full((8, 8, 3), 64, dtype=np.uint8)).save(image_path)
            base = make_window(str(image_path))
            window = CanonicalDrivingWindow(
                dataset=base.dataset,
                split=base.split,
                scene_id=base.scene_id,
                sample_id=base.sample_id,
                timestamp_ns=base.timestamp_ns,
                cameras=base.cameras,
                ego=base.ego,
                target=TrajectoryTarget(
                    values=np.zeros((1, 6), dtype=np.float32),
                    mask=np.array([False]),
                    dt_s=0.5,
                ),
                navigation_text=base.navigation_text,
                world_targets={"pretraining_task": "vqa", "question_text": "what is ahead?"},
                metadata={"trainability_scope": "pretraining_only"},
            )
            window_path = root / "windows" / "sample-1.json"
            manifest_path = root / "manifest.jsonl"
            write_window(window, window_path)
            write_manifest(
                [
                    ManifestRecord(
                        sample_id=window.sample_id,
                        dataset=window.dataset,
                        split=window.split,
                        scene_id=window.scene_id,
                        timestamp_ns=window.timestamp_ns,
                        window_path=str(window_path.relative_to(root)),
                        action_horizon=window.action_horizon,
                        action_dim=window.action_dim,
                    )
                ],
                manifest_path,
            )

            sample = DrivingManifestDataset(manifest_path, window_root=root)[0]

        self.assertEqual(sample["trainability_scope"], "pretraining_only")
        self.assertEqual(sample["pretraining_task"], "vqa")
        self.assertEqual(sample["world_targets"]["question_text"], "what is ahead?")
        self.assertEqual(sample["action_mask"].tolist(), [False])

    def test_build_dataloader_entrypoint_loads_manifest_dataset(self) -> None:
        cfg = SimpleNamespace(
            datasets=SimpleNamespace(
                vla_data=SimpleNamespace(
                    manifest_path="examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl",
                    window_root="examples/nuScenes/fixtures/manifest_smoke",
                    image_size=(8, 8),
                    include_state=True,
                    per_device_batch_size=1,
                    num_workers=0,
                )
            )
        )

        loader = build_dataloader(cfg, dataset_py="manifest_dataset")
        batch = next(iter(loader))

        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0]["action"].shape, (3, 6))
        self.assertEqual(batch[0]["state"].shape, (1, 3))

    def test_build_dataloader_accepts_access_tracked_list_image_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = SimpleNamespace(
                output_dir=tmp_dir,
                datasets=SimpleNamespace(
                    vla_data=SimpleNamespace(
                        manifest_path="examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl",
                        window_root="examples/nuScenes/fixtures/manifest_smoke",
                        image_size=FakeAccessTrackedList([8, 8]),
                        include_state=True,
                        per_device_batch_size=1,
                        num_workers=0,
                    )
                ),
            )

            loader = build_dataloader(cfg, dataset_py="manifest_dataset")
            batch = next(iter(loader))

        self.assertEqual(batch[0]["image"][0].size, (8, 8))
        self.assertEqual(batch[0]["action"].shape, (3, 6))

    def test_dataset_statistics_file_is_json_safe(self) -> None:
        fixture_root = Path("examples/nuScenes/fixtures/manifest_smoke")
        dataset = DrivingManifestDataset(
            fixture_root / "manifest.jsonl",
            window_root=fixture_root,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "dataset_statistics.json"
            dataset.save_dataset_statistics(output_path)
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["manifest_dataset"]["num_trajectories"], 1)
        self.assertEqual(payload["manifest_dataset"]["action"]["action_dim"], 6)
        self.assertIsInstance(payload["manifest_dataset"]["action"]["mean"], list)

    def test_action_statistics_does_not_load_or_select_cameras(self) -> None:
        fixture_root = Path("examples/nuScenes/fixtures/manifest_smoke")
        dataset = DrivingManifestDataset(
            fixture_root / "manifest.jsonl",
            window_root=fixture_root,
            camera_names=("missing_camera",),
        )

        stats = dataset.action_statistics()

        self.assertEqual(stats["action_dim"], 6)
        self.assertEqual(stats["num_transitions"], 3)
        with self.assertRaisesRegex(Exception, "missing cameras"):
            _ = dataset[0]

    def test_py123d_like_scene_exports_canonical_windows_and_manifest(self) -> None:
        scene = make_fake_py123d_scene()
        config = Py123DWindowConfig(action_horizon=3, camera_ids=("front",), navigation_text="go straight")

        window = build_window_from_py123d_scene(scene, config)
        np.testing.assert_allclose(window.target.values[:, 0], np.array([1.0, 2.0, 3.0]), atol=1e-6)

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir)
            count = write_manifest_from_py123d_scenes([scene], output_dir, config)
            records = read_manifest(output_dir / "manifest.jsonl")
            exported_window = read_window(output_dir / records[0].window_path)
            exported_image_exists = Path(output_dir / exported_window.cameras[0].image_path).exists()

        self.assertEqual(count, 1)
        self.assertEqual(records[0].dataset, "unit")
        self.assertEqual(exported_window.camera_names, ("front",))
        self.assertTrue(exported_image_exists)


class FakeAccessTrackedList:
    def __init__(self, values: list[int]) -> None:
        self._values = values

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"AccessTrackedConfig(datasets.vla_data.image_size, list_len={len(self)})"


class FakeTimestamp:
    def __init__(self, time_us: int) -> None:
        self.time_us = time_us
        self.time_ns = time_us * 1000


class FakePose:
    def __init__(self, x: float, y: float, yaw: float) -> None:
        self.x = x
        self.y = y
        self.yaw = yaw
        self.array = np.array([x, y, yaw], dtype=np.float64)
        self.transformation_matrix = np.eye(4, dtype=np.float64)
        self.transformation_matrix[0, 3] = x
        self.transformation_matrix[1, 3] = y


def make_fake_ego(iteration: int) -> SimpleNamespace:
    pose = FakePose(float(iteration), 0.0, 0.0)
    dynamic_state = SimpleNamespace(
        velocity_2d=SimpleNamespace(array=np.array([2.0, 0.0], dtype=np.float64)),
        acceleration_2d=SimpleNamespace(array=np.array([0.1, 0.0], dtype=np.float64)),
        angular_velocity=0.05,
    )
    return SimpleNamespace(
        timestamp=FakeTimestamp(1_000 + iteration * 500_000),
        ego_state_se2=SimpleNamespace(imu_se2=pose, dynamic_state_se2=dynamic_state),
    )


def make_fake_camera() -> SimpleNamespace:
    metadata = SimpleNamespace(
        camera_name="front",
        intrinsics=SimpleNamespace(camera_matrix=np.eye(3, dtype=np.float64)),
        camera_to_imu_se3=SimpleNamespace(transformation_matrix=np.eye(4, dtype=np.float64)),
    )
    return SimpleNamespace(
        image=np.full((8, 8, 3), 64, dtype=np.uint8),
        metadata=metadata,
        timestamp=FakeTimestamp(1_000),
        camera_to_global_se3=SimpleNamespace(transformation_matrix=np.eye(4, dtype=np.float64)),
    )


def make_fake_py123d_scene() -> SimpleNamespace:
    return SimpleNamespace(
        dataset="unit",
        split="train",
        log_name="scene-1",
        scene_uuid="sample-1",
        available_camera_ids=["front"],
        get_timestamp_at_iteration=lambda iteration: FakeTimestamp(1_000 + iteration * 500_000),
        get_ego_state_se3_at_iteration=make_fake_ego,
        get_camera_at_iteration=lambda iteration, camera_id, scale=None: make_fake_camera(),
    )


if __name__ == "__main__":
    unittest.main()
