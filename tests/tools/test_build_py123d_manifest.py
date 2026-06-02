import tempfile
import unittest
from pathlib import Path

from starVLA.canonical import DrivingSchemaError
from starVLA.tools.build_py123d_manifest import build_py123d_manifest


class BuildPy123DManifestTest(unittest.TestCase):
    def test_rejects_missing_data_root_before_importing_py123d(self) -> None:
        with self.assertRaises(FileNotFoundError):
            build_py123d_manifest(
                dataset="pandaset",
                data_root="/definitely/missing/pandaset",
                output_dir="/tmp/out",
                split="train",
            )

    def test_rejects_unsupported_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            with self.assertRaises(DrivingSchemaError):
                build_py123d_manifest(
                    dataset="kitti360",
                    data_root=root,
                    output_dir=root / "out",
                    split="train",
                )

    def test_rejects_non_positive_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            with self.assertRaises(DrivingSchemaError):
                build_py123d_manifest(
                    dataset="pandaset",
                    data_root=root,
                    output_dir=root / "out",
                    split="train",
                    limit=0,
                )


if __name__ == "__main__":
    unittest.main()
