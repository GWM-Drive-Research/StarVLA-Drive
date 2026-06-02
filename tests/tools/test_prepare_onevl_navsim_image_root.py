import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.prepare_onevl_navsim_image_root import prepare_onevl_navsim_image_root


class PrepareOneVLNavsimImageRootTest(unittest.TestCase):
    def test_creates_upstream_expected_sensor_blob_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "navsim"
            test_image = source / "test_sensor_blobs" / "test" / "scene-a" / "CAM_F0" / "frame.jpg"
            train_image = source / "trainval_sensor_blobs" / "trainval" / "scene-b" / "CAM_F0" / "frame.jpg"
            test_image.parent.mkdir(parents=True)
            train_image.parent.mkdir(parents=True)
            test_image.write_text("test", encoding="utf-8")
            train_image.write_text("train", encoding="utf-8")

            output = root / "onevl_image_root"
            payload = prepare_onevl_navsim_image_root(source_root=source, output_root=output)

            expected_test = output / "navsim_v1.1_all" / "dataset" / "sensor_blobs" / "test" / "scene-a" / "CAM_F0" / "frame.jpg"
            expected_train = output / "navsim_v1.1_all" / "dataset" / "sensor_blobs" / "trainval" / "scene-b" / "CAM_F0" / "frame.jpg"
            test_exists = expected_test.exists()
            train_exists = expected_train.exists()
            test_link = (output / "navsim_v1.1_all" / "dataset" / "sensor_blobs" / "test").is_symlink()

        self.assertEqual(payload["status"], "ready")
        self.assertEqual(payload["missing_sources"], [])
        self.assertTrue(test_exists)
        self.assertTrue(train_exists)
        self.assertTrue(test_link)

    def test_reports_missing_sources_without_creating_partial_ready_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "navsim"
            (source / "test_sensor_blobs" / "test").mkdir(parents=True)

            payload = prepare_onevl_navsim_image_root(source_root=source, output_root=root / "out")

        self.assertEqual(payload["status"], "blocked")
        self.assertIn("trainval_sensor_blobs/trainval", payload["missing_sources"])

    def test_writes_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "navsim"
            for rel in ("test_sensor_blobs/test", "trainval_sensor_blobs/trainval"):
                (source / rel).mkdir(parents=True)
            output_json = root / "report.json"

            payload = prepare_onevl_navsim_image_root(source_root=source, output_root=root / "out", output_json=output_json)
            written = json.loads(output_json.read_text(encoding="utf-8"))

        self.assertEqual(payload["format"], "starvla_onevl_navsim_image_root_v1")
        self.assertEqual(written["status"], "ready")


if __name__ == "__main__":
    unittest.main()
