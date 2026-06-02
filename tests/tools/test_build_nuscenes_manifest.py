import json
import tempfile
import unittest
from pathlib import Path

from starVLA.canonical import read_manifest, read_window
from starVLA.tools.build_nuscenes_manifest import build_nuscenes_manifest
from starVLA.tools.validate_manifest import validate_manifest_path


def write_json(path: Path, rows: list[dict]) -> None:
    path.write_text(json.dumps(rows), encoding="utf-8")


class BuildNuScenesManifestTest(unittest.TestCase):
    def test_builds_manifest_from_raw_nuscenes_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "nuscenes"
            version = root / "v1.0-mini"
            image_dir = root / "samples" / "CAM_FRONT"
            version.mkdir(parents=True)
            image_dir.mkdir(parents=True)
            for idx in range(3):
                (image_dir / f"{idx}.jpg").write_bytes(b"fake-jpeg")

            samples = [
                {
                    "token": f"sample-{idx}",
                    "timestamp": idx + 1,
                    "prev": f"sample-{idx - 1}" if idx else "",
                    "next": f"sample-{idx + 1}" if idx < 2 else "",
                    "scene_token": "scene-1",
                }
                for idx in range(3)
            ]
            sample_data = [
                {
                    "token": f"cam-{idx}",
                    "sample_token": f"sample-{idx}",
                    "ego_pose_token": f"pose-{idx}",
                    "calibrated_sensor_token": "calib-front",
                    "timestamp": idx + 1,
                    "filename": f"samples/CAM_FRONT/{idx}.jpg",
                    "fileformat": "jpg",
                    "is_key_frame": True,
                    "height": 8,
                    "width": 8,
                }
                for idx in range(3)
            ]
            poses = [
                {
                    "token": f"pose-{idx}",
                    "timestamp": idx + 1,
                    "translation": [float(idx), 0.0, 0.0],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                }
                for idx in range(3)
            ]
            write_json(version / "sample.json", samples)
            write_json(version / "sample_data.json", sample_data)
            write_json(version / "ego_pose.json", poses)
            write_json(
                version / "calibrated_sensor.json",
                [
                    {
                        "token": "calib-front",
                        "sensor_token": "sensor-front",
                        "translation": [0.0, 0.0, 0.0],
                        "rotation": [1.0, 0.0, 0.0, 0.0],
                        "camera_intrinsic": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    }
                ],
            )
            write_json(
                version / "sensor.json",
                [{"token": "sensor-front", "channel": "CAM_FRONT", "modality": "camera"}],
            )
            write_json(
                version / "category.json",
                [{"token": "category-car", "name": "vehicle.car"}],
            )
            write_json(
                version / "instance.json",
                [{"token": "instance-car", "category_token": "category-car"}],
            )
            write_json(
                version / "sample_annotation.json",
                [
                    {
                        "token": f"ann-{idx}",
                        "sample_token": f"sample-{idx}",
                        "instance_token": "instance-car",
                        "translation": [float(idx + 2), 0.0, 0.0],
                        "size": [2.0, 4.0, 1.5],
                        "rotation": [1.0, 0.0, 0.0, 0.0],
                    }
                    for idx in range(3)
                ],
            )
            output = Path(tmp_dir) / "out"

            count = build_nuscenes_manifest(root, output, action_horizon=2, limit=1, overwrite=True)
            records = read_manifest(output / "manifest.jsonl")
            window = read_window(output / records[0].window_path)
            validation = validate_manifest_path(output / "manifest.jsonl")

        self.assertEqual(count, 1)
        self.assertEqual(records[0].dataset, "nuscenes")
        self.assertIsNotNone(window.future_agents)
        assert window.future_agents is not None
        self.assertEqual(window.future_agents.classes, ("vehicle.car",))
        self.assertEqual(window.future_agents.track_ids, ("instance-car",))
        self.assertEqual(window.future_agents.boxes_xy_yaw_lw.shape, (2, 1, 5))
        self.assertTrue(window.future_agents.mask.all())
        self.assertTrue(validation.ok, validation.issues)


if __name__ == "__main__":
    unittest.main()
