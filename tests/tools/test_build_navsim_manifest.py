import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from starVLA.canonical import read_manifest, read_window
from starVLA.tools.build_navsim_manifest import build_navsim_manifest, build_navsim_manifest_with_stats
from starVLA.tools.validate_manifest import validate_manifest_path


class BuildNavsimManifestTest(unittest.TestCase):
    def test_builds_manifest_from_trainval_log_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            log_root = root / "navsim_logs" / "trainval"
            sensor_root = root / "sensor_blobs" / "trainval"
            image_dir = sensor_root / "log-1" / "CAM_F0"
            log_root.mkdir(parents=True)
            image_dir.mkdir(parents=True)
            for idx in range(4):
                (image_dir / f"{idx}.jpg").write_bytes(b"fake-jpeg")
            log_path = log_root / "log-1.pkl"
            rows = [
                {
                    "token": f"token-{idx}",
                    "frame_idx": idx,
                    "timestamp": 1000 + idx,
                    "log_name": "log-1",
                    "scene_token": "scene-1",
                    "scene_name": "scene-name",
                    "map_location": "test-map",
                    "roadblock_ids": ["rb-1"],
                    "ego2global_translation": np.asarray([float(idx), 0.0, 0.0], dtype=np.float32),
                    "ego2global_rotation": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    "ego_dynamic_state": [2.0, 0.0, 0.1, 0.0],
                    "driving_command": np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
                    "traffic_lights": [("tl-1", True)],
                    "anns": {
                        "gt_boxes": np.asarray([[2.0, 1.0, 0.0, 4.0, 2.0, 1.5, 0.1]], dtype=np.float32),
                        "gt_velocity_3d": np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
                        "gt_names": np.asarray(["vehicle"]),
                        "track_tokens": ["track-1"],
                    },
                    "cams": {
                        "CAM_F0": {
                            "data_path": f"log-1/CAM_F0/{idx}.jpg",
                            "cam_intrinsic": np.eye(3, dtype=np.float32),
                            "sensor2lidar_rotation": np.eye(3, dtype=np.float32),
                            "sensor2lidar_translation": np.asarray([1.0, 0.0, 1.5], dtype=np.float32),
                        }
                    },
                }
                for idx in range(4)
            ]
            log_path.write_bytes(pickle.dumps(rows))
            output = root / "out"

            count = build_navsim_manifest(
                log_root,
                sensor_root,
                output,
                log_files=(log_path,),
                action_horizon=3,
                action_dim=6,
                limit=1,
                overwrite=True,
            )
            records = read_manifest(output / "manifest.jsonl")
            window = read_window(output / records[0].window_path)
            validation = validate_manifest_path(output / "manifest.jsonl")

        self.assertEqual(count, 1)
        self.assertEqual(records[0].dataset, "navsim")
        self.assertEqual(window.dataset, "navsim")
        self.assertEqual(window.target.values.shape, (3, 6))
        self.assertTrue(window.target.mask.all())
        self.assertEqual(window.metadata["source_adapter"], "navsim_trainval_log")
        self.assertEqual(window.agents.classes, ("vehicle",))
        self.assertTrue(validation.ok, validation.issues)

    def test_skip_missing_sensors_is_explicit_and_counted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            log_root = root / "navsim_logs" / "trainval"
            sensor_root = root / "sensor_blobs" / "trainval"
            image_dir = sensor_root / "log-1" / "CAM_F0"
            log_root.mkdir(parents=True)
            image_dir.mkdir(parents=True)
            (image_dir / "1.jpg").write_bytes(b"fake-jpeg")
            log_path = log_root / "log-1.pkl"
            rows = [
                {
                    "token": f"token-{idx}",
                    "frame_idx": idx,
                    "timestamp": 1000 + idx,
                    "log_name": "log-1",
                    "scene_token": "scene-1",
                    "ego2global_translation": np.asarray([float(idx), 0.0, 0.0], dtype=np.float32),
                    "ego2global_rotation": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    "ego_dynamic_state": [2.0, 0.0, 0.1, 0.0],
                    "cams": {
                        "CAM_F0": {
                            "data_path": f"log-1/CAM_F0/{idx}.jpg",
                            "cam_intrinsic": np.eye(3, dtype=np.float32),
                            "sensor2lidar_rotation": np.eye(3, dtype=np.float32),
                            "sensor2lidar_translation": np.asarray([1.0, 0.0, 1.5], dtype=np.float32),
                        }
                    },
                }
                for idx in range(3)
            ]
            log_path.write_bytes(pickle.dumps(rows))
            output = root / "out"

            with self.assertRaises(FileNotFoundError):
                build_navsim_manifest(
                    log_root,
                    sensor_root,
                    output,
                    log_files=(log_path,),
                    action_horizon=1,
                    action_dim=6,
                    limit=1,
                    overwrite=True,
                )

            stats = build_navsim_manifest_with_stats(
                log_root,
                sensor_root,
                output,
                log_files=(log_path,),
                action_horizon=1,
                action_dim=6,
                limit=1,
                overwrite=True,
                skip_missing_sensors=True,
            )

        self.assertEqual(stats.records, 1)
        self.assertEqual(stats.skipped_missing_sensors, 1)


if __name__ == "__main__":
    unittest.main()
