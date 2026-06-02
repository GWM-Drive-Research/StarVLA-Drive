import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.prepare_navsim_openscene_layout import (
    NavsimOpenSceneLayoutConfig,
    main,
    prepare_navsim_openscene_layout,
)


def _mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _make_extracted_navsim_root(root: Path) -> None:
    for relative_path in (
        "test_navsim_logs/test",
        "test_sensor_blobs/test",
        "navhard_two_stage/sensor_blobs",
        "navhard_two_stage/synthetic_scene_pickles",
        "trainval_navsim_logs/trainval",
        "trainval_sensor_blobs/trainval",
    ):
        _mkdir(root / relative_path)


class PrepareNavsimOpenSceneLayoutTest(unittest.TestCase):
    def test_creates_symlink_layout_for_official_navsim_devkit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "source"
            output = root / "openscene"
            _make_extracted_navsim_root(source)

            report = prepare_navsim_openscene_layout(
                NavsimOpenSceneLayoutConfig(source_root=source, output_root=output)
            )

            self.assertEqual(report["format"], "starvla_navsim_openscene_layout_v1")
            self.assertEqual(report["status"], "ready")
            self.assertEqual(report["issues"], [])
            self.assertEqual(report["environment"]["OPENSCENE_DATA_ROOT"], str(output))
            self.assertTrue((output / "navsim_logs" / "test").is_symlink())
            self.assertEqual(
                (output / "navsim_logs" / "test").resolve(),
                (source / "test_navsim_logs" / "test").resolve(),
            )
            self.assertTrue((output / "sensor_blobs" / "test").is_symlink())
            self.assertTrue((output / "navhard_two_stage").is_symlink())

    def test_missing_required_sources_block_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "source"
            output = root / "openscene"
            _mkdir(source / "test_navsim_logs" / "test")

            report = prepare_navsim_openscene_layout(
                NavsimOpenSceneLayoutConfig(source_root=source, output_root=output)
            )

        self.assertEqual(report["status"], "blocked")
        self.assertIn("missing_required_source:test_sensors", report["issues"])
        self.assertIn("missing_required_source:navhard_two_stage", report["issues"])

    def test_existing_non_symlink_output_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "source"
            output = root / "openscene"
            _make_extracted_navsim_root(source)
            _mkdir(output / "navsim_logs" / "test")

            report = prepare_navsim_openscene_layout(
                NavsimOpenSceneLayoutConfig(source_root=source, output_root=output)
            )

        self.assertEqual(report["status"], "blocked")
        self.assertIn("output_path_exists_not_symlink:", " ".join(report["issues"]))

    def test_cli_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "source"
            output = root / "openscene"
            report_path = root / "layout.json"
            _make_extracted_navsim_root(source)

            exit_code = main(
                [
                    "--source-root",
                    str(source),
                    "--output-root",
                    str(output),
                    "--output",
                    str(report_path),
                ]
            )
            payload = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "ready")


if __name__ == "__main__":
    unittest.main()
