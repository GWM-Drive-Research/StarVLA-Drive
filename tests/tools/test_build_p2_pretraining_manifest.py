import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from starVLA.canonical.manifest import read_manifest, read_window
from starVLA.tools.build_p2_pretraining_manifest import build_p2_pretraining_manifest, main


class BuildP2PretrainingManifestTest(unittest.TestCase):
    def test_argoverse2_vqa_archive_exports_pretraining_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            archive = root / "argoverse_train_shard_0000.tar"
            _write_vqa_archive(archive)
            output = root / "out"

            count = build_p2_pretraining_manifest(
                dataset="argoverse2",
                candidate_root=archive.parent,
                output_dir=output,
                limit=1,
                overwrite=True,
            )
            records = read_manifest(output / "manifest.jsonl")
            window = read_window(output / records[0].window_path)

        self.assertEqual(count, 1)
        self.assertEqual(records[0].metadata["trainability_scope"], "pretraining_only")
        self.assertEqual(window.metadata["trainability_scope"], "pretraining_only")
        self.assertFalse(window.metadata["trajectory_action_ready"])
        self.assertEqual(window.world_targets["pretraining_task"], "vqa")
        self.assertEqual(window.world_targets["question_text"], "What is visible?")
        self.assertEqual(window.target.mask.tolist(), [False])

    def test_kitti360_world_features_export_pretraining_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            candidate = root / "kitti_360_subset_chunk_gs_preprocessed"
            feature = candidate / "test" / "2013_05_28_drive_0000_sync" / "coord.npy"
            feature.parent.mkdir(parents=True)
            np.save(feature, np.arange(12, dtype=np.float32).reshape(4, 3))
            output = root / "out"

            count = build_p2_pretraining_manifest(
                dataset="kitti360",
                candidate_root=candidate,
                output_dir=output,
                limit=1,
                overwrite=True,
            )
            record = read_manifest(output / "manifest.jsonl")[0]
            window = read_window(output / record.window_path)

        self.assertEqual(count, 1)
        self.assertEqual(record.dataset, "kitti360")
        self.assertEqual(window.world_targets["pretraining_task"], "world_feature_summary")
        self.assertEqual(window.world_targets["feature_shape"], [4, 3])
        self.assertFalse(window.metadata["trajectory_action_ready"])

    def test_cli_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            archive = root / "argoverse_train_shard_0000.tar"
            _write_vqa_archive(archive)
            output = root / "out"

            exit_code = main(
                [
                    "--dataset",
                    "argoverse2",
                    "--candidate-root",
                    str(root),
                    "--output-dir",
                    str(output),
                    "--limit",
                    "1",
                    "--overwrite",
                ]
            )
            summary = json.loads((output / "build_summary.json").read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(summary["records"], 1)
        self.assertEqual(summary["trainability_scope"], "pretraining_only")


def _write_vqa_archive(path: Path) -> None:
    image_bytes = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), 96, dtype=np.uint8)).save(image_bytes, format="PNG")
    image_payload = image_bytes.getvalue()
    with tarfile.open(path, "w") as archive:
        _add_bytes(archive, "q000_question.txt", b"What is visible?")
        _add_bytes(archive, "q000_answer.txt", b"A road scene")
        _add_bytes(archive, "ring_front_center/q000.png", image_payload)


def _add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))


if __name__ == "__main__":
    unittest.main()
