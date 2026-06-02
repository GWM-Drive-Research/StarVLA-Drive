import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from starVLA.tools.onevl_upstream_inference import (
    build_onevl_inference_command,
    check_onevl_inference_inputs,
    convert_onevl_predictions_to_navsim_eval,
    convert_onevl_predictions_to_starvla,
    export_onevl_inference_set,
)


class OneVLUpstreamInferenceTest(unittest.TestCase):
    def test_exports_canonical_manifest_to_upstream_test_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "onevl_navsim_test.json"

            result = export_onevl_inference_set(
                "examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl",
                output_path,
                action_horizon=3,
                action_dim=3,
                image_base_path="examples/NAVSIM/fixtures/manifest_smoke",
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(result.records, 1)
        self.assertEqual(result.image_base_path, "examples/NAVSIM/fixtures/manifest_smoke")
        self.assertEqual(payload[0]["sample_id"], "navsim-sample-1")
        self.assertEqual(payload[0]["images"], ["images/front.ppm"])
        self.assertIn("<image> is the front view. Command:", payload[0]["messages"][0]["content"])
        self.assertIn("Output exactly 3 waypoints", payload[0]["messages"][0]["content"])
        self.assertEqual(payload[0]["GT"], "[1.00, 0.00, 0.00], [2.00, 0.10, 0.00], [3.00, 0.20, 0.00]")
        self.assertEqual(
            payload[0]["messages"][1]["content"],
            "[[1.00, 0.00, 0.00], [2.00, 0.10, 0.00], [3.00, 0.20, 0.00]]",
        )

    def test_builds_upstream_mlp_command_with_navsim_defaults(self) -> None:
        command = build_onevl_inference_command(
            repo_root=".",
            model_path="/models/onevl",
            test_set_path="outputs/test.json",
            output_path="outputs/pred.json",
            image_base_path="/data/navsim",
            device="cuda:0",
            python="python3",
            decoder_explain=True,
            visual_decoder_explain=True,
        )

        self.assertEqual(command.argv[0], "python3")
        self.assertIn("third_party/onevl/infer_onevl.py", command.argv[1])
        self.assertIn("--float_head_type", command.argv)
        self.assertIn("mlp", command.argv)
        self.assertIn("--answer_prefix", command.argv)
        self.assertIn("[", command.argv)
        self.assertIn("--decoder_explain", command.argv)
        self.assertIn("--visual_decoder_explain", command.argv)
        self.assertEqual(command.env["PYTHONPATH"].split(":")[0], "third_party/onevl")

    def test_converts_upstream_float_head_or_text_predictions_to_starvla(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            input_path = root / "pred.json"
            output_path = root / "starvla_predictions.json"
            input_path.write_text(
                json.dumps(
                    [
                        {
                            "messages": [{"content": [{"type": "image", "image": "images/a.jpg"}]}],
                            "GT": "[1.0, 0.0, 0.0]",
                            "float_pred": [[1.0, 2.0, 0.1], [3.0, 4.0, 0.2]],
                            "output_text": "bad text",
                            "latency": 4.0,
                        },
                        {
                            "messages": [{"content": [{"type": "image", "image": "images/b.jpg"}]}],
                            "GT": "[1.0, 0.0, 0.0]",
                            "output_text": "[5.0, 6.0, 0.3], [7.0, 8.0, 0.4]</answer>",
                            "latency": 5.0,
                        },
                    ]
                ),
                encoding="utf-8",
            )

            result = convert_onevl_predictions_to_starvla(input_path, output_path, action_dim=3)
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(result.records, 2)
        self.assertEqual(result.invalid, 0)
        np.testing.assert_allclose(payload["predictions"][0]["trajectory"], [[1.0, 2.0, 0.1], [3.0, 4.0, 0.2]])
        np.testing.assert_allclose(payload["predictions"][1]["trajectory"], [[5.0, 6.0, 0.3], [7.0, 8.0, 0.4]])
        self.assertEqual(payload["predictions"][0]["source"], "float_pred")
        self.assertEqual(payload["predictions"][1]["source"], "output_text")

    def test_converts_upstream_predictions_to_navsim_eval_reference_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ref_path = root / "ref.json"
            pred_path = root / "pred.json"
            output_path = root / "navsim_eval.json"
            ref_path.write_text(
                json.dumps(
                    {
                        "predictions": [
                            {
                                "id": "sample-a",
                                "messages": [
                                    {
                                        "content": [
                                            {"type": "text", "text": "prompt"},
                                            {"type": "image", "image": "file://images/a.jpg"},
                                        ]
                                    }
                                ],
                                "pre_traj": [],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            pred_path.write_text(
                json.dumps(
                    [
                        {
                            "messages": [{"content": [{"type": "image", "image": "images/a.jpg"}]}],
                            "float_pred": [[1.0, 2.0, 0.1], [3.0, 4.0, 0.2]],
                            "output_text": "ignored",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            result = convert_onevl_predictions_to_navsim_eval(
                pred_path,
                ref_path,
                output_path,
                prefer_float_head=True,
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(result.records, 1)
        self.assertEqual(result.invalid, 0)
        self.assertEqual(payload["predictions"][0]["id"], "sample-a")
        self.assertEqual(payload["predictions"][0]["pre_traj"], [[1.0, 2.0, 0.1], [3.0, 4.0, 0.2]])

    def test_converts_navsim_eval_with_absolute_image_root_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ref_path = root / "ref.json"
            pred_path = root / "pred.json"
            output_path = root / "navsim_eval.json"
            relative_image = "navsim_v1.1_all/dataset/sensor_blobs/test/scene/CAM_F0/frame.jpg"
            absolute_image = str(root / "image_root" / relative_image)
            ref_path.write_text(
                json.dumps(
                    {
                        "predictions": [
                            {
                                "id": "sample-a",
                                "messages": [
                                    {
                                        "content": [
                                            {"type": "image", "image": "older.jpg"},
                                            {"type": "image", "image": relative_image},
                                        ]
                                    }
                                ],
                                "pre_traj": [[0.0, 0.0, 0.0] for _ in range(8)],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            pred_path.write_text(
                json.dumps(
                    [
                        {
                            "messages": [{"content": [{"type": "image", "image": absolute_image}]}],
                            "float_pred": [[float(i), 2.0, 0.1] for i in range(8)],
                        }
                    ]
                ),
                encoding="utf-8",
            )

            result = convert_onevl_predictions_to_navsim_eval(pred_path, ref_path, output_path)
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(result.records, 1)
        self.assertEqual(result.invalid, 0)
        self.assertEqual(payload["predictions"][0]["pre_traj"][0], [0.0, 2.0, 0.1])

    def test_inference_preflight_passes_for_valid_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            self._write_fake_upstream_infer(root)
            model = root / "models" / "onevl"
            model.mkdir(parents=True)
            image_root = root / "images"
            image_root.mkdir()
            manifest = self._write_manifest_fixture(root, image_root)
            ref = root / "navsim_ref.json"
            ref.write_text(json.dumps({"predictions": []}), encoding="utf-8")

            payload = check_onevl_inference_inputs(
                repo_root=root,
                model_path=model,
                manifest_path=manifest,
                image_base_path=image_root,
                navsim_ref_json=ref,
                python="python3",
                action_horizon=3,
            )

        self.assertEqual(payload["status"], "passed")
        self.assertEqual(payload["manifest"]["valid_rows"], 1)
        self.assertEqual(payload["test_set"]["enabled"], False)
        self.assertEqual(payload["infer_help"]["ok"], True)
        self.assertEqual(payload["issues"], [])

    def test_inference_preflight_checks_upstream_test_set_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            self._write_fake_upstream_infer(root)
            model = root / "models" / "onevl"
            model.mkdir(parents=True)
            image_root = root / "images"
            image_root.mkdir()
            manifest = self._write_manifest_fixture(root, image_root)
            ref = root / "navsim_ref.json"
            ref.write_text(json.dumps({"predictions": []}), encoding="utf-8")
            test_set = root / "navsim_test.json"
            test_set.write_text(
                json.dumps([{"images": ["front.ppm"], "messages": [], "GT": "[1, 0, 0]"}]),
                encoding="utf-8",
            )

            payload = check_onevl_inference_inputs(
                repo_root=root,
                model_path=model,
                manifest_path=manifest,
                image_base_path=image_root,
                navsim_ref_json=ref,
                test_set_path=test_set,
                python="python3",
                action_horizon=3,
            )

        self.assertEqual(payload["status"], "passed")
        self.assertEqual(payload["test_set"]["enabled"], True)
        self.assertEqual(payload["test_set"]["valid_rows"], 1)

    def test_inference_preflight_blocks_missing_model_and_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            self._write_fake_upstream_infer(root)
            image_root = root / "images"
            image_root.mkdir()
            manifest = self._write_manifest_fixture(root, image_root)
            ref = root / "navsim_ref.json"
            ref.write_text("{}", encoding="utf-8")
            (image_root / "front.ppm").unlink()

            payload = check_onevl_inference_inputs(
                repo_root=root,
                model_path=root / "missing_model",
                manifest_path=manifest,
                image_base_path=image_root,
                navsim_ref_json=ref,
                test_set_path=root / "missing_test.json",
                python="python3",
            )

        self.assertEqual(payload["status"], "blocked")
        issue_text = "\n".join(payload["issues"])
        self.assertIn("missing model_path", issue_text)
        self.assertIn("missing test_set_path", issue_text)
        self.assertIn("invalid manifest rows", issue_text)
        self.assertIn("invalid navsim_ref_json", issue_text)

    @staticmethod
    def _write_fake_upstream_infer(root: Path) -> None:
        infer = root / "third_party" / "onevl" / "infer_onevl.py"
        infer.parent.mkdir(parents=True)
        infer.write_text(
            "import argparse\nparser=argparse.ArgumentParser(); parser.add_argument('--model_path'); parser.parse_args()\n",
            encoding="utf-8",
        )

    @staticmethod
    def _write_manifest_fixture(root: Path, image_root: Path) -> Path:
        window_dir = root / "windows"
        window_dir.mkdir()
        (image_root / "front.ppm").write_text("P3\n1 1\n255\n0 0 0\n", encoding="utf-8")
        window = {
            "dataset": "NAVSIM",
            "split": "mini",
            "scene_id": "scene",
            "sample_id": "sample",
            "timestamp_ns": 1,
            "cameras": [{"name": "CAM_F0", "image_path": str(image_root / "front.ppm")}],
            "ego": {
                "pose_xy_yaw": [0.0, 0.0, 0.0],
                "velocity_mps": 1.0,
                "acceleration_mps2": 0.0,
                "yaw_rate_rps": 0.0,
                "timestamp_ns": 1,
                "frame": "world",
            },
            "target": {
                "values": [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                "frame": "ego",
                "mask": [True, True, True],
            },
        }
        (window_dir / "sample.json").write_text(json.dumps(window), encoding="utf-8")
        manifest = root / "manifest.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "dataset": "NAVSIM",
                    "split": "mini",
                    "scene_id": "scene",
                    "sample_id": "sample",
                    "timestamp_ns": 1,
                    "window_path": str(window_dir / "sample.json"),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return manifest


if __name__ == "__main__":
    unittest.main()
