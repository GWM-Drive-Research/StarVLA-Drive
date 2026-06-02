import gzip
import json
import tarfile
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image

from starVLA.canonical import read_manifest, read_window
from starVLA.tools.build_bench2drive_manifest import build_bench2drive_manifest
from starVLA.tools.validate_manifest import validate_manifest_path


def _jpg_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (8, 8), color=(20, 40, 60)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _add_bytes(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, BytesIO(payload))


def _add_anno(tar: tarfile.TarFile, route: str, frame: int) -> None:
    row = {
        "x": float(frame),
        "y": 0.0,
        "theta": 0.0,
        "speed": float(frame),
        "acceleration": [float(frame), 0.0, 0.0],
        "command_near": 4,
        "command_far": 3,
        "next_command": 4,
        "x_target": 10.0,
        "y_target": 0.0,
    }
    payload = gzip.compress(json.dumps(row).encode("utf-8"))
    _add_bytes(tar, f"{route}/anno/{frame:05d}.json.gz", payload)


class BuildBench2DriveManifestTest(unittest.TestCase):
    def test_builds_manifest_from_bench2drive_route_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            archive = root / "RouteA.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for frame in range(5):
                    _add_anno(tar, "RouteA", frame)
                    _add_bytes(tar, f"RouteA/camera/rgb_front/{frame:05d}.jpg", _jpg_bytes())

            output = root / "out"
            count = build_bench2drive_manifest(
                archive,
                output,
                action_horizon=3,
                action_dim=6,
                limit=2,
                overwrite=True,
            )
            records = read_manifest(output / "manifest.jsonl")
            validation = validate_manifest_path(output / "manifest.jsonl")
            first_window = read_window(output / records[0].window_path)
            front_image_exists = (output / "images" / "front_00000.jpg").exists()

        self.assertEqual(count, 2)
        self.assertEqual(records[0].dataset, "bench2drive")
        self.assertTrue(front_image_exists)
        self.assertTrue(validation.ok, validation.issues)
        self.assertEqual(first_window.target.values.shape, (3, 6))
        self.assertEqual(first_window.target.values[:, 0].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(first_window.target.values[:, 5].tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(first_window.navigation_text, "bench2drive_command_4")


if __name__ == "__main__":
    unittest.main()
