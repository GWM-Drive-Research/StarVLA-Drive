import io
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from starVLA.canonical import read_manifest, read_window
from starVLA.tools.build_waymo_e2e_manifest import (
    _future_trajectory_from_states,
    _select_camera,
    build_waymo_e2e_manifest,
    main,
)
from starVLA.tools.validate_manifest import validate_manifest_path


def _image_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def _write_fake_tfrecord(path: Path, payloads: list[bytes]) -> None:
    with path.open("wb") as handle:
        for payload in payloads:
            handle.write(struct.pack("<Q", len(payload)))
            handle.write(struct.pack("<I", 0))
            handle.write(payload)
            handle.write(struct.pack("<I", 0))


def _fake_frame(payload: bytes) -> SimpleNamespace:
    index = int(payload.decode("utf-8"))
    return SimpleNamespace(
        frame=SimpleNamespace(
            context=SimpleNamespace(name=f"context/{index}"),
            timestamp_micros=1_000 + index,
            images=[
                SimpleNamespace(name=2, image=_image_bytes()),
                SimpleNamespace(name=1, image=_image_bytes()),
            ],
        ),
        future_states=SimpleNamespace(
            pos_x=[1.0, 2.0, 3.0],
            pos_y=[0.0, 0.2, 0.4],
            vel_x=[],
            vel_y=[],
            accel_x=[],
            accel_y=[],
        ),
        past_states=SimpleNamespace(
            pos_x=[-2.0, -1.0, 0.0],
            pos_y=[0.0, 0.0, 0.0],
            vel_x=[2.0, 2.0, 2.0],
            vel_y=[0.0, 0.0, 0.0],
            accel_x=[0.0, 0.0, 0.0],
            accel_y=[0.0, 0.0, 0.0],
        ),
    )


class BuildWaymoE2EManifestTest(unittest.TestCase):
    def test_future_trajectory_estimates_yaw_and_speed_without_future_velocity(self) -> None:
        states = SimpleNamespace(pos_x=[1.0, 2.0], pos_y=[0.0, 0.0], vel_x=[], vel_y=[], accel_x=[], accel_y=[])

        trajectory = _future_trajectory_from_states(states, action_horizon=2, action_dim=6, action_dt_s=0.5)

        self.assertEqual(len(trajectory), 2)
        self.assertEqual(trajectory[0][0:2], [1.0, 0.0])
        self.assertAlmostEqual(trajectory[0][2], 0.0)
        self.assertAlmostEqual(trajectory[0][3], 2.0)
        self.assertEqual(trajectory[0][5], 1.0)

    def test_select_camera_prefers_front_id_when_available(self) -> None:
        images = [SimpleNamespace(name=2, image=b"left"), SimpleNamespace(name=1, image=b"front")]

        selected = _select_camera(images, preferred_camera_id=1)

        self.assertEqual(selected.image, b"front")

    def test_builds_manifest_from_tfrecord_with_fake_e2ed_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tfrecord = root / "training.tfrecord-00000-of-00001"
            output = root / "manifest"
            _write_fake_tfrecord(tfrecord, [b"0", b"1"])

            count = build_waymo_e2e_manifest(
                tfrecord,
                output,
                action_horizon=3,
                action_dim=6,
                limit=1,
                overwrite=True,
                frame_parser=_fake_frame,
            )
            records = read_manifest(output / "manifest.jsonl")
            window = read_window(output / records[0].window_path)
            validation = validate_manifest_path(output / "manifest.jsonl")

        self.assertEqual(count, 1)
        self.assertTrue(validation.ok, validation.issues)
        self.assertEqual(records[0].dataset, "waymo_e2e")
        self.assertEqual(window.dataset, "waymo_e2e")
        self.assertEqual(window.cameras[0].name, "front")
        self.assertEqual(window.action_horizon, 3)
        self.assertEqual(int(window.target.mask.sum()), 3)
        self.assertEqual(window.metadata["context_name"], "context/0")
        self.assertEqual(window.metadata["source_adapter"], "waymo_e2e_tfrecord")

    def test_cli_requires_waymo_proto_when_no_test_parser_is_injected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tfrecord = root / "training.tfrecord-00000-of-00001"
            _write_fake_tfrecord(tfrecord, [b"0"])

            with patch(
                "starVLA.tools.build_waymo_e2e_manifest._load_e2ed_frame_parser",
                side_effect=RuntimeError("missing proto"),
            ), self.assertRaises(RuntimeError):
                main(["--tfrecord", str(tfrecord), "--output-dir", str(root / "manifest"), "--limit", "1"])


if __name__ == "__main__":
    unittest.main()
