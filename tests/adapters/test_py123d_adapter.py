import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from starVLA.adapters import (
    Py123DFrameSequenceScene,
    Py123DManifestConfig,
    Py123DWindowConfig,
    build_records_from_py123d_rows,
    build_window_from_py123d_scene,
    iter_py123d_frame_sequence_scenes,
    write_manifest_from_py123d_jsonl,
    write_manifest_from_py123d_scenes,
)
from starVLA.canonical import read_manifest, read_window


def make_fake_ego(x: float, y: float, yaw: float, velocity: float) -> SimpleNamespace:
    return SimpleNamespace(
        ego_state_se2=SimpleNamespace(
            imu_se2=SimpleNamespace(array=np.asarray([x, y, yaw], dtype=np.float32)),
            dynamic_state_se2=SimpleNamespace(
                velocity_2d=np.asarray([velocity, 0.0], dtype=np.float32),
                acceleration_2d=np.asarray([0.1, 0.0], dtype=np.float32),
                angular_velocity=0.01,
            ),
        )
    )


def make_fake_pose3(x: float, y: float, z: float, yaw: float) -> SimpleNamespace:
    return SimpleNamespace(
        x=x,
        y=y,
        z=z,
        yaw=yaw,
        array=np.asarray([x, y, z, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        transformation_matrix=np.asarray(
            [
                [np.cos(yaw), -np.sin(yaw), 0.0, x],
                [np.sin(yaw), np.cos(yaw), 0.0, y],
                [0.0, 0.0, 1.0, z],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
    )


def make_fake_py123d_frame(idx: int, image_path: str) -> SimpleNamespace:
    ego = SimpleNamespace(
        imu_se3=make_fake_pose3(float(idx), 0.0, 99.0, 0.1 * idx),
        center_se3=make_fake_pose3(float(idx), 0.0, 99.0, 0.1 * idx),
        dynamic_state_se3=SimpleNamespace(
            velocity_3d=np.asarray([2.0 + idx, 0.0, 0.0], dtype=np.float32),
            acceleration_3d=np.asarray([0.2, 0.0, 0.0], dtype=np.float32),
            angular_velocity=np.asarray([0.0, 0.0, 0.01], dtype=np.float32),
        ),
        timestamp=SimpleNamespace(time_ns=1_000 + idx),
    )
    camera = SimpleNamespace(
        relative_path=image_path,
        timestamp=SimpleNamespace(time_ns=1_000 + idx),
        metadata=SimpleNamespace(
            camera_name="front_camera",
            intrinsics=SimpleNamespace(camera_matrix=np.eye(3, dtype=np.float32)),
        ),
        camera_to_global_se3=make_fake_pose3(float(idx), 0.0, 99.0, 0.1 * idx),
        modality_id="front_camera",
    )
    return SimpleNamespace(
        timestamp=SimpleNamespace(time_ns=1_000 + idx),
        modalities=(ego, camera),
    )


class FakePy123DLogParser:
    def __init__(self, frames: tuple[SimpleNamespace, ...]) -> None:
        self._frames = frames

    def get_log_metadata(self) -> SimpleNamespace:
        return SimpleNamespace(dataset="pandaset", split="pandaset_train", log_name="001")

    def iter_modalities_sync(self):
        yield from self._frames


class FakePy123DScene:
    dataset = "nuscenes-mini"
    split = "mini_train"
    scene_id = "scene-1"
    scene_uuid = "sample-1"
    available_camera_ids = ("front",)

    def __init__(self) -> None:
        self._ego = [
            make_fake_ego(0.0, 0.0, 0.0, 2.0),
            make_fake_ego(1.0, 0.0, 0.0, 2.1),
            make_fake_ego(2.0, 0.1, 0.02, 2.2),
        ]

    def get_timestamp_at_iteration(self, iteration: int) -> SimpleNamespace:
        return SimpleNamespace(time_ns=1_000_000_000 + iteration * 500_000_000)

    def get_ego_state_se3_at_iteration(self, iteration: int) -> SimpleNamespace | None:
        if iteration >= len(self._ego):
            return None
        return self._ego[iteration]

    def get_camera_at_iteration(
        self,
        iteration: int,
        camera_id: str,
        scale: int | None = None,
    ) -> SimpleNamespace:
        del iteration, scale
        return SimpleNamespace(
            image=np.zeros((8, 8, 3), dtype=np.uint8),
            timestamp=SimpleNamespace(time_ns=1_000_000_000),
            metadata=SimpleNamespace(
                camera_name=str(camera_id),
                intrinsics=SimpleNamespace(camera_matrix=np.eye(3, dtype=np.float32)),
                camera_to_imu_se3=SimpleNamespace(transformation_matrix=np.eye(4, dtype=np.float32)),
            ),
        )


class Py123DAdapterTest(unittest.TestCase):
    def test_py123d_rows_convert_to_manifest_records(self) -> None:
        rows = [
            {
                "sample_id": "sample-1",
                "scene_id": "scene-1",
                "timestamp_ns": 100,
                "front_image": "images/front.jpg",
                "command": "go straight",
            }
        ]
        config = Py123DManifestConfig(
            dataset="nuscenes",
            split="mini_train",
            camera_path_columns={"front": "front_image"},
            metadata_columns=("command",),
            action_horizon=16,
            action_dim=6,
            path_prefix="/data/public/nuscenes",
        )

        records = build_records_from_py123d_rows(rows, config)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].sensor_paths["front"], "/data/public/nuscenes/images/front.jpg")
        self.assertEqual(records[0].metadata["command"], "go straight")

    def test_py123d_jsonl_manifest_conversion(self) -> None:
        row = {
            "sample_id": "sample-1",
            "scene_id": "scene-1",
            "timestamp_ns": 100,
            "front_image": "images/front.jpg",
        }
        config = Py123DManifestConfig(
            dataset="nuscenes",
            split="mini_train",
            camera_path_columns={"front": "front_image"},
            action_horizon=16,
            action_dim=6,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            input_path = Path(tmp_dir) / "py123d_rows.jsonl"
            output_path = Path(tmp_dir) / "manifest.jsonl"
            input_path.write_text(f"{json.dumps(row)}\n", encoding="utf-8")
            count = write_manifest_from_py123d_jsonl(input_path, output_path, config)
            loaded = read_manifest(output_path)

        self.assertEqual(count, 1)
        self.assertEqual(loaded[0].dataset, "nuscenes")
        self.assertEqual(loaded[0].action_horizon, 16)

    def test_py123d_scene_like_object_builds_canonical_window(self) -> None:
        window = build_window_from_py123d_scene(
            FakePy123DScene(),
            Py123DWindowConfig(action_horizon=2, action_dim=6, navigation_text="go straight"),
        )

        self.assertEqual(window.dataset, "nuscenes-mini")
        self.assertEqual(window.split, "mini_train")
        self.assertEqual(window.camera_names, ("front",))
        self.assertEqual(window.action_horizon, 2)
        self.assertTrue(window.target.mask.all())
        self.assertEqual(window.navigation_text, "go straight")

    def test_py123d_scene_like_object_writes_manifest_window_and_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            count = write_manifest_from_py123d_scenes(
                [FakePy123DScene()],
                root,
                Py123DWindowConfig(action_horizon=2, action_dim=6),
                overwrite=True,
            )
            records = read_manifest(root / "manifest.jsonl")
            window = read_window(root / records[0].window_path)

            self.assertEqual(count, 1)
            self.assertEqual(records[0].dataset, "nuscenes-mini")
            self.assertEqual(window.camera_names, ("front",))
            self.assertTrue((root / "images" / "sample-1_front.png").exists())

    def test_py123d_frame_sequence_scene_loads_images_and_uses_pose_yaw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            image_path = root / "001" / "camera" / "front_camera" / "00.jpg"
            image_path.parent.mkdir(parents=True)
            from PIL import Image

            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_path)
            relative = "001/camera/front_camera/00.jpg"
            scene = Py123DFrameSequenceScene(
                frames=(
                    make_fake_py123d_frame(0, relative),
                    make_fake_py123d_frame(1, relative),
                    make_fake_py123d_frame(2, relative),
                ),
                dataset="pandaset",
                split="pandaset_train",
                scene_id="001",
                sample_id="001_000000",
                data_root=root,
            )

            window = build_window_from_py123d_scene(
                scene,
                Py123DWindowConfig(action_horizon=2, action_dim=6),
            )

        self.assertEqual(window.dataset, "pandaset")
        self.assertEqual(window.camera_names, ("front_camera",))
        self.assertAlmostEqual(float(window.target.values[0, 2]), 0.1, places=5)
        self.assertNotEqual(float(window.target.values[0, 2]), 99.0)

    def test_iter_py123d_frame_sequence_scenes_builds_sliding_windows(self) -> None:
        frames = tuple(make_fake_py123d_frame(idx, "image.jpg") for idx in range(4))
        parser = FakePy123DLogParser(frames)

        scenes = list(
            iter_py123d_frame_sequence_scenes(
                parser,
                data_root=None,
                action_horizon=2,
                limit=2,
            )
        )

        self.assertEqual(len(scenes), 2)
        self.assertEqual(scenes[0].sample_id, "001_000000")
        self.assertEqual(scenes[1].sample_id, "001_000001")


if __name__ == "__main__":
    unittest.main()
