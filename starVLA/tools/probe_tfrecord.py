"""Dependency-light TFRecord shard probe.

This utility intentionally does not parse dataset-specific protocol buffers.
It only verifies TFRecord framing and records compact fingerprints that are safe
to keep in public run logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Iterator


class TfrecordProbeError(ValueError):
    """Raised when a TFRecord file is truncated or malformed."""


@dataclass(frozen=True)
class TfrecordRecordProbe:
    index: int
    offset: int
    length: int
    length_crc: int
    data_crc: int
    sha256_16: str
    prefix_hex: str


def _read_exact(handle: BinaryIO, size: int, *, path: Path, offset: int) -> bytes:
    payload = handle.read(size)
    if len(payload) != size:
        raise TfrecordProbeError(
            f"Truncated TFRecord {path} at offset {offset}: expected {size} bytes, got {len(payload)}"
        )
    return payload


def _iter_tfrecord_entries(
    path: str | Path,
    *,
    limit: int | None = None,
) -> Iterator[tuple[int, int, int, int, bytes, int]]:
    if limit is not None and limit < 0:
        raise TfrecordProbeError("limit must be non-negative")

    record_path = Path(path)
    with record_path.open("rb") as handle:
        index = 0
        while limit is None or index < limit:
            offset = handle.tell()
            header = handle.read(12)
            if not header:
                break
            if len(header) != 12:
                raise TfrecordProbeError(
                    f"Truncated TFRecord {record_path} at offset {offset}: incomplete record header"
                )
            length = struct.unpack("<Q", header[:8])[0]
            length_crc = struct.unpack("<I", header[8:12])[0]
            payload = _read_exact(handle, length, path=record_path, offset=handle.tell())
            data_crc_offset = handle.tell()
            data_crc = struct.unpack("<I", _read_exact(handle, 4, path=record_path, offset=data_crc_offset))[0]
            yield index, offset, length, length_crc, payload, data_crc
            index += 1


def iter_tfrecord_payloads(path: str | Path, *, limit: int | None = None) -> Iterator[bytes]:
    """Yield raw TFRecord payloads without TensorFlow."""

    for _index, _offset, _length, _length_crc, payload, _data_crc in _iter_tfrecord_entries(path, limit=limit):
        yield payload


def iter_tfrecord_record_probes(
    path: str | Path,
    *,
    limit: int | None = None,
    prefix_bytes: int = 32,
) -> Iterator[TfrecordRecordProbe]:
    """Yield TFRecord record boundary summaries.

    The CRC fields are exposed as stored integers but not validated. TFRecord
    uses CRC32C, which is not available in Python's standard library.
    """

    if prefix_bytes < 0:
        raise TfrecordProbeError("prefix_bytes must be non-negative")

    for index, offset, length, length_crc, payload, data_crc in _iter_tfrecord_entries(path, limit=limit):
        yield TfrecordRecordProbe(
            index=index,
            offset=offset,
            length=length,
            length_crc=length_crc,
            data_crc=data_crc,
            sha256_16=hashlib.sha256(payload).hexdigest()[:16],
            prefix_hex=payload[:prefix_bytes].hex(),
        )


def probe_tfrecord(path: str | Path, *, limit: int = 3, prefix_bytes: int = 32) -> dict[str, object]:
    record_path = Path(path)
    records = list(iter_tfrecord_record_probes(record_path, limit=limit, prefix_bytes=prefix_bytes))
    return {
        "path": str(record_path),
        "size_bytes": record_path.stat().st_size,
        "scanned_records": len(records),
        "records": [asdict(record) for record in records],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe TFRecord framing without TensorFlow.")
    parser.add_argument("path", help="TFRecord path to inspect.")
    parser.add_argument("--limit", type=int, default=3, help="Maximum records to read.")
    parser.add_argument("--prefix-bytes", type=int, default=32, help="Hex prefix bytes to include per record.")
    args = parser.parse_args(argv)

    print(json.dumps(probe_tfrecord(args.path, limit=args.limit, prefix_bytes=args.prefix_bytes), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
