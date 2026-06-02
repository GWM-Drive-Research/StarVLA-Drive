import tempfile
import unittest
from pathlib import Path

import numpy as np

from starVLA.tools.build_p2_pretraining_manifest import build_p2_pretraining_manifest
from starVLA.tools.validate_manifest import validate_manifest_path
from starVLA.tools.visualize_window import render_window_preview


class ManifestToolsTest(unittest.TestCase):
    def test_validate_manifest_accepts_public_fixture(self) -> None:
        result = validate_manifest_path("examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl")

        self.assertTrue(result.ok, result.issues)
        self.assertEqual(result.records, 1)
        self.assertEqual(result.datasets, ("nuscenes",))
        self.assertEqual(result.splits, ("mini_train",))
        self.assertEqual(result.camera_names, ("front",))
        self.assertEqual(result.action_horizons, (3,))
        self.assertEqual(result.action_dims, (6,))
        self.assertEqual(result.trainability_scopes, ("trajectory_action",))
        self.assertEqual(result.valid_target_steps, 3)
        self.assertEqual(result.total_target_steps, 3)

    def test_validate_manifest_accepts_pretraining_only_without_action_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            candidate = root / "kitti_360_subset_chunk_gs_preprocessed"
            feature = candidate / "coord.npy"
            feature.parent.mkdir(parents=True)
            np.save(feature, np.arange(6, dtype=np.float32).reshape(2, 3))
            output = root / "manifest"
            build_p2_pretraining_manifest(
                dataset="kitti360",
                candidate_root=candidate,
                output_dir=output,
                overwrite=True,
            )

            result = validate_manifest_path(output / "manifest.jsonl")

        self.assertTrue(result.ok, result.issues)
        self.assertEqual(result.trainability_scopes, ("pretraining_only",))
        self.assertEqual(result.valid_target_steps, 0)
        self.assertEqual(result.total_target_steps, 1)

    def test_validate_manifest_reports_private_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "manifest.jsonl"
            path.write_text(
                '{"sample_id":"sample-1","dataset":"unit","split":"train","scene_id":"scene-1",'
                '"timestamp_ns":1,"window_path":"/mnt/private/window.json","sensor_paths":{}}\n',
                encoding="utf-8",
            )

            result = validate_manifest_path(path)

        self.assertFalse(result.ok)
        self.assertTrue(any("private path" in issue for issue in result.issues))

    def test_visualize_window_renders_public_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "preview.png"
            rendered = render_window_preview(
                "examples/nuScenes/fixtures/manifest_smoke/windows/sample-1.json",
                output_path,
            )

        self.assertEqual(rendered, output_path)


if __name__ == "__main__":
    unittest.main()
