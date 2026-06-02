import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from starVLA.canonical import DrivingSchemaError, read_manifest, read_window
from starVLA.tools.build_manifest_from_records import build_manifest_from_records, main
from starVLA.tools.validate_manifest import validate_manifest_path


def make_record(dataset: str, sample_id: str = "sample-1") -> dict[str, object]:
    return {
        "dataset": dataset,
        "split": "mini_train",
        "scene_id": f"{dataset}-scene-1",
        "sample_id": sample_id,
        "timestamp_ns": 1_000_000,
        "camera_paths": {"front": "images/front.png"},
        "ego_pose_xy_yaw": [0.0, 0.0, 0.0],
        "velocity_mps": 3.0,
        "command": "follow the route",
        "route_polyline_xy": [[0.0, 0.0], [8.0, 0.0]],
        "future_trajectory": [
            [1.0, 0.0, 0.0, 3.0, 0.0, 1.0],
            [2.0, 0.1, 0.0, 3.0, 0.0, 1.0],
            [3.0, 0.2, 0.0, 3.0, 0.0, 1.0],
        ],
    }


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(f"{json.dumps(row)}\n" for row in rows),
        encoding="utf-8",
    )


class BuildManifestFromRecordsTest(unittest.TestCase):
    def test_builds_trainable_manifest_for_each_native_dataset(self) -> None:
        cases = [
            ("navsim", "navsim"),
            ("nuscenes", "nuscenes"),
            ("waymo-e2e", "waymo_e2e"),
            ("bench2drive", "bench2drive"),
            ("pandaset", "pandaset"),
            ("av2", "argoverse2"),
            ("nuplan", "nuplan"),
            ("kitti-360", "kitti360"),
        ]

        for dataset_arg, expected_dataset in cases:
            with self.subTest(dataset=dataset_arg), tempfile.TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                image_dir = root / "manifest" / "images"
                image_dir.mkdir(parents=True)
                Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_dir / "front.png")
                input_jsonl = root / "records.jsonl"
                write_jsonl(input_jsonl, [make_record(expected_dataset)])

                count = build_manifest_from_records(
                    input_jsonl=input_jsonl,
                    output_dir=root / "manifest",
                    dataset=dataset_arg,
                    action_horizon=3,
                    action_dim=6,
                    overwrite=True,
                )
                records = read_manifest(root / "manifest" / "manifest.jsonl")
                window = read_window(root / "manifest" / records[0].window_path)
                validation = validate_manifest_path(root / "manifest" / "manifest.jsonl")

            self.assertEqual(count, 1)
            self.assertEqual(records[0].dataset, expected_dataset)
            self.assertEqual(window.dataset, expected_dataset)
            self.assertEqual(window.action_horizon, 3)
            self.assertTrue(validation.ok, validation.issues)

    def test_honors_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            image_dir = root / "manifest" / "images"
            image_dir.mkdir(parents=True)
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_dir / "front.png")
            input_jsonl = root / "records.jsonl"
            write_jsonl(input_jsonl, [make_record("navsim", "sample-1"), make_record("navsim", "sample-2")])

            count = build_manifest_from_records(
                input_jsonl=input_jsonl,
                output_dir=root / "manifest",
                dataset="navsim",
                action_horizon=3,
                limit=1,
                overwrite=True,
            )
            records = read_manifest(root / "manifest" / "manifest.jsonl")

        self.assertEqual(count, 1)
        self.assertEqual([record.sample_id for record in records], ["sample-1"])

    def test_rejects_unknown_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_jsonl = Path(tmp_dir) / "records.jsonl"
            write_jsonl(input_jsonl, [make_record("unknown")])

            with self.assertRaises(DrivingSchemaError):
                build_manifest_from_records(input_jsonl, Path(tmp_dir) / "manifest", dataset="unknown")

    def test_cli_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            image_dir = root / "manifest" / "images"
            image_dir.mkdir(parents=True)
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_dir / "front.png")
            input_jsonl = root / "records.jsonl"
            write_jsonl(input_jsonl, [make_record("navsim")])

            exit_code = main(
                [
                    "--dataset",
                    "navsim",
                    "--input-jsonl",
                    str(input_jsonl),
                    "--output-dir",
                    str(root / "manifest"),
                    "--action-horizon",
                    "3",
                    "--overwrite",
                ]
            )
            validation = validate_manifest_path(root / "manifest" / "manifest.jsonl")

        self.assertEqual(exit_code, 0)
        self.assertTrue(validation.ok, validation.issues)


if __name__ == "__main__":
    unittest.main()
