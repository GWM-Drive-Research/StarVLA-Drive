import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from starVLA.adapters import (
    Bench2DriveAdapterConfig,
    NavsimAdapterConfig,
    NuScenesAdapterConfig,
    WaymoE2EAdapterConfig,
    build_window_from_bench2drive_record,
    build_window_from_navsim_record,
    build_window_from_nuscenes_record,
    build_window_from_waymo_e2e_record,
    write_manifest_from_bench2drive_records,
    write_manifest_from_navsim_records,
    write_manifest_from_nuscenes_records,
    write_manifest_from_waymo_e2e_records,
)
from starVLA.canonical import read_manifest, read_window


def make_record(dataset: str) -> dict[str, object]:
    return {
        "dataset": dataset,
        "split": "mini_train",
        "scene_id": f"{dataset}-scene-1",
        "sample_id": f"{dataset}-sample-1",
        "timestamp_ns": 1_000_000,
        "camera_paths": {"front": "images/front.png"},
        "ego_pose_xy_yaw": [0.0, 0.0, 0.0],
        "velocity_mps": 2.0,
        "command": "follow the route",
        "route_polyline_xy": [[0.0, 0.0], [10.0, 0.0]],
        "future_trajectory": [
            [1.0, 0.0, 0.0, 2.0, 0.0, 1.0],
            [2.0, 0.1, 0.0, 2.0, 0.0, 1.0],
            [3.0, 0.2, 0.0, 2.0, 0.0, 1.0],
        ],
    }


class RecordAdaptersTest(unittest.TestCase):
    def test_dataset_record_adapters_build_canonical_windows(self) -> None:
        cases = [
            ("navsim", build_window_from_navsim_record, NavsimAdapterConfig(action_horizon=3)),
            ("nuscenes", build_window_from_nuscenes_record, NuScenesAdapterConfig(action_horizon=3)),
            ("waymo_e2e", build_window_from_waymo_e2e_record, WaymoE2EAdapterConfig(action_horizon=3)),
            ("bench2drive", build_window_from_bench2drive_record, Bench2DriveAdapterConfig(action_horizon=3)),
        ]

        for dataset, builder, config in cases:
            with self.subTest(dataset=dataset):
                window = builder(make_record(dataset), config)
                self.assertEqual(window.dataset, dataset)
                self.assertEqual(window.camera_names, ("front",))
                self.assertEqual(window.action_horizon, 3)
                self.assertEqual(window.navigation_text, "follow the route")
                self.assertIsNotNone(window.map_context)

    def test_dataset_record_adapters_write_manifest_windows(self) -> None:
        cases = [
            ("navsim", write_manifest_from_navsim_records, NavsimAdapterConfig(action_horizon=3)),
            ("nuscenes", write_manifest_from_nuscenes_records, NuScenesAdapterConfig(action_horizon=3)),
            ("waymo_e2e", write_manifest_from_waymo_e2e_records, WaymoE2EAdapterConfig(action_horizon=3)),
            ("bench2drive", write_manifest_from_bench2drive_records, Bench2DriveAdapterConfig(action_horizon=3)),
        ]

        for dataset, writer, config in cases:
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                image_dir = root / "images"
                image_dir.mkdir(parents=True)
                Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_dir / "front.png")

                count = writer([make_record(dataset)], root, config, overwrite=True)
                records = read_manifest(root / "manifest.jsonl")
                window = read_window(root / records[0].window_path)

                self.assertEqual(count, 1)
                self.assertEqual(records[0].dataset, dataset)
                self.assertEqual(window.dataset, dataset)


if __name__ == "__main__":
    unittest.main()
