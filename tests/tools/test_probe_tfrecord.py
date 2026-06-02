import io
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from starVLA.tools.probe_tfrecord import TfrecordProbeError, iter_tfrecord_record_probes, main, probe_tfrecord


def _write_fake_tfrecord(path: Path, payloads: list[bytes]) -> None:
    with path.open("wb") as handle:
        for payload in payloads:
            handle.write(struct.pack("<Q", len(payload)))
            handle.write(struct.pack("<I", 0))
            handle.write(payload)
            handle.write(struct.pack("<I", 0))


class ProbeTfrecordTest(unittest.TestCase):
    def test_probe_reads_record_boundaries_and_fingerprints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "sample.tfrecord"
            _write_fake_tfrecord(path, [b"first-record", b"second-record"])

            summary = probe_tfrecord(path, limit=2, prefix_bytes=4)

        self.assertEqual(summary["scanned_records"], 2)
        self.assertEqual(summary["records"][0]["index"], 0)
        self.assertEqual(summary["records"][0]["offset"], 0)
        self.assertEqual(summary["records"][0]["length"], len(b"first-record"))
        self.assertEqual(summary["records"][0]["prefix_hex"], b"firs".hex())
        self.assertTrue(summary["records"][0]["sha256_16"])

    def test_limit_caps_scanned_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "sample.tfrecord"
            _write_fake_tfrecord(path, [b"one", b"two"])

            records = list(iter_tfrecord_record_probes(path, limit=1))

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].length, 3)

    def test_rejects_truncated_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "bad.tfrecord"
            path.write_bytes(struct.pack("<Q", 10) + struct.pack("<I", 0) + b"short")

            with self.assertRaises(TfrecordProbeError):
                list(iter_tfrecord_record_probes(path))

    def test_cli_prints_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "sample.tfrecord"
            _write_fake_tfrecord(path, [b"payload"])

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = main([str(path), "--limit", "1"])

        self.assertEqual(exit_code, 0)
        self.assertIn('"scanned_records": 1', stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
