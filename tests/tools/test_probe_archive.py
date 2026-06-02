import io
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from starVLA.tools.probe_archive import ArchiveProbeError, main, probe_tar_archive


def _write_tar(path: Path) -> None:
    with tarfile.open(path, "w:gz") as archive:
        directory = tarfile.TarInfo("route")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)

        payload = b"{}"
        member = tarfile.TarInfo("route/measurements.json")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))


class ProbeArchiveTest(unittest.TestCase):
    def test_probe_tar_archive_reads_members_without_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            archive_path = Path(tmp_dir) / "route.tar.gz"
            _write_tar(archive_path)

            summary = probe_tar_archive(archive_path, limit=10)

        self.assertEqual(summary["regular_files"], 1)
        self.assertEqual(summary["directories"], 1)
        self.assertEqual(summary["scanned_members"], 2)
        self.assertEqual(summary["members"][0]["kind"], "directory")
        self.assertEqual(summary["members"][1]["name"], "route/measurements.json")

    def test_rejects_negative_limit(self) -> None:
        with self.assertRaises(ArchiveProbeError):
            probe_tar_archive("unused.tar.gz", limit=-1)

    def test_cli_prints_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            archive_path = Path(tmp_dir) / "route.tar.gz"
            _write_tar(archive_path)

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = main([str(archive_path), "--limit", "1"])

        self.assertEqual(exit_code, 0)
        self.assertIn('"scanned_members": 1', stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
