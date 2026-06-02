"""Dependency-light archive probe for route/package datasets."""

from __future__ import annotations

import argparse
import json
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path


class ArchiveProbeError(ValueError):
    """Raised when an archive cannot be inspected safely."""


@dataclass(frozen=True)
class ArchiveMemberProbe:
    index: int
    name: str
    size: int
    kind: str


def probe_tar_archive(path: str | Path, *, limit: int = 80) -> dict[str, object]:
    if limit < 0:
        raise ArchiveProbeError("limit must be non-negative")

    archive_path = Path(path)
    members: list[ArchiveMemberProbe] = []
    regular_files = 0
    directories = 0
    total_uncompressed_size = 0
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            for idx, member in enumerate(archive):
                if member.isfile():
                    regular_files += 1
                    total_uncompressed_size += int(member.size)
                    kind = "file"
                elif member.isdir():
                    directories += 1
                    kind = "directory"
                else:
                    kind = "other"
                if len(members) < limit:
                    members.append(
                        ArchiveMemberProbe(
                            index=idx,
                            name=member.name,
                            size=int(member.size),
                            kind=kind,
                        )
                    )
    except tarfile.TarError as exc:
        raise ArchiveProbeError(f"Cannot inspect tar archive {archive_path}: {exc}") from exc

    return {
        "path": str(archive_path),
        "size_bytes": archive_path.stat().st_size,
        "regular_files": regular_files,
        "directories": directories,
        "total_uncompressed_size": total_uncompressed_size,
        "scanned_members": len(members),
        "members": [asdict(member) for member in members],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe tar/tar.gz archive members without extraction.")
    parser.add_argument("path", help="Archive path to inspect.")
    parser.add_argument("--limit", type=int, default=80, help="Maximum member rows to include.")
    args = parser.parse_args(argv)

    print(json.dumps(probe_tar_archive(args.path, limit=args.limit), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
