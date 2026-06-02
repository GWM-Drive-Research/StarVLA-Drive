"""Synchronize source-only upstream checkouts into reproducible run snapshots."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from starVLA.model.framework.reproductions.upstream_nuscenes_recipes import COLAVLA_NUSCENES_RECIPE


PRIVATE_PATH_MARKERS = frozenset(
    {
        "/mnt/data",
        "/mnt/workspace",
        "/nfs/",
        "private-dataset-root",
        "private-user-home",
    }
)
EXCLUDED_DIR_NAMES = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        "ckpts",
        "data",
        "outputs",
        "results",
        "results_planning",
        "wandb",
        "work_dirs",
    }
)
EXCLUDED_SUFFIXES = frozenset(
    {
        ".bin",
        ".ckpt",
        ".npy",
        ".npz",
        ".pkl",
        ".pth",
        ".pt",
        ".safetensors",
        ".tar",
        ".zip",
    }
)


@dataclass(frozen=True)
class SourceSyncResult:
    """Summary of a source-only upstream sync."""

    algorithm: str
    source_dir: Path
    destination_dir: Path
    files_copied: int
    dirs_created: int
    skipped: dict[str, int]
    manifest_path: Path


@dataclass(frozen=True)
class PrivatePathViolation:
    """A source file contains a private absolute path marker."""

    relative_path: str
    marker: str
    line_number: int


def _relative_to(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _git_value(path: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()


def _source_metadata(path: Path) -> dict[str, str]:
    metadata_path = path / "STARVLA_SOURCE.json"
    if not metadata_path.exists():
        return {}
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {str(key): str(value) for key, value in payload.items()}


def _skip_reason(path: Path, source_dir: Path, max_file_size_bytes: int) -> str:
    relative_parts = path.relative_to(source_dir).parts
    if any(part in EXCLUDED_DIR_NAMES for part in relative_parts):
        return "excluded_dir"
    if path.is_symlink():
        target = os.readlink(path)
        if os.path.isabs(target):
            return "absolute_symlink"
    if path.is_file():
        if path.suffix in EXCLUDED_SUFFIXES:
            return "excluded_suffix"
        if path.stat().st_size > max_file_size_bytes:
            return "too_large"
    return ""


def _iter_source_files(source_dir: Path, max_file_size_bytes: int) -> Iterable[tuple[Path, str]]:
    for root, dirs, files in os.walk(source_dir):
        root_path = Path(root)
        kept_dirs = []
        for dirname in dirs:
            dir_path = root_path / dirname
            reason = _skip_reason(dir_path, source_dir, max_file_size_bytes)
            if reason:
                yield dir_path, reason
            else:
                kept_dirs.append(dirname)
        dirs[:] = kept_dirs
        for filename in files:
            path = root_path / filename
            yield path, _skip_reason(path, source_dir, max_file_size_bytes)


def _scan_private_path_markers(path: Path, source_dir: Path) -> list[PrivatePathViolation]:
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return []

    violations: list[PrivatePathViolation] = []
    relative_path = _relative_to(path, source_dir)
    for line_number, line in enumerate(content.splitlines(), start=1):
        for marker in sorted(PRIVATE_PATH_MARKERS):
            if marker in line:
                violations.append(
                    PrivatePathViolation(
                        relative_path=relative_path,
                        marker=marker,
                        line_number=line_number,
                    )
                )
    return violations


def sync_upstream_source(
    *,
    algorithm: str,
    source_root: str | Path,
    destination_root: str | Path,
    clean: bool = False,
    max_file_size_bytes: int = 20 * 1024 * 1024,
) -> SourceSyncResult:
    """Copy a source-only upstream checkout into ``destination_root``.

    The destination keeps the same relative layout expected by the StarVLA
    upstream recipe, for example ``third_party/colavla`` under the code root.
    """

    if algorithm != "colavla":
        raise ValueError(f"unsupported upstream algorithm: {algorithm}")
    recipe = COLAVLA_NUSCENES_RECIPE
    source_root = Path(source_root)
    destination_root = Path(destination_root)
    source_dir = source_root / recipe.upstream_root
    destination_dir = destination_root / recipe.upstream_root
    if not source_dir.exists():
        raise FileNotFoundError(source_dir)

    if clean and destination_dir.exists():
        shutil.rmtree(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    files_copied = 0
    dirs_created = 1
    skipped: dict[str, int] = {}
    private_path_violations: list[PrivatePathViolation] = []
    for source_file, reason in _iter_source_files(source_dir, max_file_size_bytes):
        if reason:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        file_private_path_violations = _scan_private_path_markers(source_file, source_dir)
        private_path_violations.extend(file_private_path_violations)
        if file_private_path_violations:
            continue
        relative = source_file.relative_to(source_dir)
        destination_file = destination_dir / relative
        if not destination_file.parent.exists():
            destination_file.parent.mkdir(parents=True, exist_ok=True)
            dirs_created += 1
        if source_file.is_symlink():
            if destination_file.exists() or destination_file.is_symlink():
                destination_file.unlink()
            destination_file.symlink_to(os.readlink(source_file))
        else:
            shutil.copy2(source_file, destination_file)
        files_copied += 1

    missing_paths = [
        _relative_to(path, destination_root)
        for path in recipe.missing_paths(destination_root)
    ]
    manifest_path = destination_root / "starvla_upstream_source_manifest.json"
    metadata = _source_metadata(source_dir)
    source_revision = metadata.get("upstream_revision", "") or _git_value(source_dir, "rev-parse", "HEAD")
    source_remote = metadata.get("upstream_repo_url", "") or _git_value(source_dir, "remote", "get-url", "origin")
    manifest = {
        "algorithm": algorithm,
        "upstream_root": recipe.upstream_root,
        "upstream_repo_url": recipe.upstream_repo_url,
        "source_dir": str(source_dir),
        "destination_dir": str(destination_dir),
        "source_revision": source_revision,
        "source_remote": source_remote,
        "files_copied": files_copied,
        "dirs_created": dirs_created,
        "skipped": dict(sorted(skipped.items())),
        "private_path_violations": [
            {
                "relative_path": violation.relative_path,
                "marker": violation.marker,
                "line_number": violation.line_number,
            }
            for violation in private_path_violations[:50]
        ],
        "missing_required_paths": missing_paths,
        "excluded_dir_names": sorted(EXCLUDED_DIR_NAMES),
        "excluded_suffixes": sorted(EXCLUDED_SUFFIXES),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if private_path_violations:
        preview = ", ".join(
            f"{item.relative_path}:{item.line_number}:{item.marker}"
            for item in private_path_violations[:5]
        )
        raise RuntimeError(f"source contains private absolute path markers: {preview}")
    if missing_paths:
        raise RuntimeError(f"synced checkout is missing required paths: {missing_paths}")

    return SourceSyncResult(
        algorithm=algorithm,
        source_dir=source_dir,
        destination_dir=destination_dir,
        files_copied=files_copied,
        dirs_created=dirs_created,
        skipped=dict(sorted(skipped.items())),
        manifest_path=manifest_path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("colavla",), default="colavla")
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--destination-root", required=True)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--max-file-size-bytes", type=int, default=20 * 1024 * 1024)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = sync_upstream_source(
        algorithm=args.algorithm,
        source_root=args.source_root,
        destination_root=args.destination_root,
        clean=args.clean,
        max_file_size_bytes=args.max_file_size_bytes,
    )
    print(
        json.dumps(
            {
                "algorithm": result.algorithm,
                "destination_dir": str(result.destination_dir),
                "files_copied": result.files_copied,
                "manifest_path": str(result.manifest_path),
                "skipped": result.skipped,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
