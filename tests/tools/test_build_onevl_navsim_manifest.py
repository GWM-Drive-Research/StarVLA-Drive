import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from starVLA.canonical import read_manifest, read_window
from starVLA.tools.build_onevl_navsim_manifest import build_onevl_navsim_manifest, onevl_record_to_window
from starVLA.tools.validate_manifest import validate_manifest_path


def make_record(image_name: str = "front.jpg") -> dict[str, object]:
    return {
        "sample_id": "sample-1",
        "scene_id": "scene-1",
        "timestamp_ns": 123,
        "images": [image_name],
        "messages": [
            {
                "role": "user",
                "content": "<image> Command: MOVE FORWARD. Velocity: [3.5, 0.0]. Acceleration: [0.2, 0.0].",
            },
            {
                "role": "assistant",
                "content": (
                    "<|start-latent-vis|><|latent-vis|><|end-latent-vis|>"
                    "<|start-latent|><|latent|><|end-latent|>"
                    "<answer>[1.0, 2.0, 0.1], [3.0, 4.0, 0.2]</answer>"
                ),
            },
        ],
        "think_steps": "The vehicle should keep moving forward.",
        "future_image_tokens": "<|img_tok_1|><|img_tok_2|>",
    }


class BuildOneVLNavsimManifestTest(unittest.TestCase):
    def test_normalizes_ms_swift_record_to_canonical_window(self) -> None:
        window = onevl_record_to_window(
            make_record(),
            index=0,
            action_horizon=2,
            action_dim=3,
        )

        self.assertEqual(window.dataset, "onevl_navsim")
        self.assertEqual(window.sample_id, "sample-1")
        self.assertEqual(window.cameras[0].name, "CAM_F0")
        self.assertEqual(window.ego.velocity_mps, 3.5)
        self.assertEqual(window.ego.acceleration_mps2, 0.2)
        self.assertEqual(window.metadata["think_steps"], "The vehicle should keep moving forward.")
        self.assertEqual(window.world_targets["onevl_future_image_tokens"], "<|img_tok_1|><|img_tok_2|>")
        np.testing.assert_allclose(
            window.target.values,
            np.asarray([[1.0, 2.0, 0.1], [3.0, 4.0, 0.2]], dtype=np.float32),
        )

    def test_builds_manifest_and_round_trips_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            image_root = root / "images"
            image_root.mkdir()
            (image_root / "front.jpg").write_bytes(b"fake-jpeg")
            input_path = root / "onevl.jsonl"
            input_path.write_text(json.dumps(make_record()) + "\n", encoding="utf-8")
            output = root / "manifest"

            count = build_onevl_navsim_manifest(
                input_path,
                output,
                image_root=image_root,
                action_horizon=2,
                action_dim=3,
                overwrite=True,
            )
            records = read_manifest(output / "manifest.jsonl")
            window = read_window(output / records[0].window_path)
            validation = validate_manifest_path(output / "manifest.jsonl")

        self.assertEqual(count, 1)
        self.assertEqual(records[0].dataset, "onevl_navsim")
        self.assertEqual(records[0].action_horizon, 2)
        self.assertEqual(records[0].action_dim, 3)
        self.assertEqual(window.metadata["source_adapter"], "onevl_ms_swift_jsonl")
        self.assertTrue(validation.ok, validation.issues)


if __name__ == "__main__":
    unittest.main()
