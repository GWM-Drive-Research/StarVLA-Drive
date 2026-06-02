import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from starVLA.canonical import read_manifest, read_window
from starVLA.tools.build_nuplan_manifest import build_nuplan_manifest
from starVLA.tools.validate_manifest import validate_manifest_path


class BuildNuPlanManifestTest(unittest.TestCase):
    def test_builds_manifest_from_converted_pickle_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "nuplan-mini-sample"
            image_dir = root / "nuplan_data" / "nuplan-v1.1" / "sensor_blobs" / "log-1" / "CAM_F0"
            image_dir.mkdir(parents=True)
            image_path = image_dir / "frame.jpg"
            image_path.write_bytes(b"fake-jpeg")
            converted_dir = root / "converted_data"
            converted_dir.mkdir(parents=True)
            converted_pickle = converted_dir / "log-1.pkl"
            rows = [
                {
                    "token": "token-1",
                    "frame_idx": 7,
                    "scene_token": "scene-1",
                    "scene_file": "log-1.db",
                    "timestamp": 123,
                    "fut_valid_flag": True,
                    "map_location": "test-map",
                    "traffic_light": {"green"},
                    "ego2global_translation": [10.0, 20.0, 0.0],
                    "ego2global_rotation": [1.0, 0.0, 0.0, 0.0],
                    "gt_ego_lcf_feat": np.asarray([2.0, 0.0, 0.0, 0.1, 0.2, 4.0], dtype=np.float32),
                    "gt_ego_his_trajs": np.asarray([[0.0, 0.0], [-1.0, 0.0]], dtype=np.float32),
                    "gt_ego_fut_trajs": np.asarray([[1.0, 0.0], [2.0, 0.5], [3.0, 1.0]], dtype=np.float32),
                    "gt_ego_fut_masks": np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
                    "gt_ego_fut_cmd": np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
                    "gt_boxes": np.zeros((2, 7), dtype=np.float32),
                    "cams": {
                        "CAM_F0": {
                            "type": "CAM_F0",
                            "data_path": "./data/nuplan/dataset/nuplan-v1.1/sensor_blobs/log-1/CAM_F0/frame.jpg",
                            "cam_intrinsic": np.eye(3, dtype=np.float32),
                            "sensor2ego_translation": [1.0, 0.0, 1.5],
                            "sensor2ego_rotation": [1.0, 0.0, 0.0, 0.0],
                        }
                    },
                }
            ]
            converted_pickle.write_bytes(pickle.dumps(rows))
            output = Path(tmp_dir) / "out"

            count = build_nuplan_manifest(
                root,
                output,
                action_horizon=3,
                action_dim=6,
                limit=1,
                overwrite=True,
            )
            records = read_manifest(output / "manifest.jsonl")
            window = read_window(output / records[0].window_path)
            validation = validate_manifest_path(output / "manifest.jsonl")

        self.assertEqual(count, 1)
        self.assertEqual(records[0].dataset, "nuplan")
        self.assertEqual(window.dataset, "nuplan")
        self.assertEqual(window.target.values.shape, (3, 6))
        self.assertTrue(window.target.mask.all())
        self.assertEqual(window.metadata["source_adapter"], "nuplan_converted_pickle")
        self.assertTrue(validation.ok, validation.issues)


if __name__ == "__main__":
    unittest.main()
