"""Audit source-only upstream checkouts vendored under ``third_party``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from starVLA.model.framework.reproductions.upstream_nuscenes_recipes import COLAVLA_NUSCENES_RECIPE
from starVLA.tools.sync_upstream_source import (
    EXCLUDED_DIR_NAMES,
    EXCLUDED_SUFFIXES,
    PRIVATE_PATH_MARKERS,
    _iter_source_files,
    _scan_private_path_markers,
    _source_metadata,
)


EXPECTED_SOURCE_EXPORT_POLICY = "code_only_no_data_no_checkpoints"
REQUIRED_SOURCE_METADATA_KEYS = (
    "algorithm",
    "license",
    "source_export_policy",
    "upstream_repo_url",
    "upstream_revision",
)


def _issue(kind: str, message: str, path: str = "") -> dict[str, str]:
    return {"kind": kind, "message": message, "path": path}


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _metadata_issues(metadata: dict[str, str]) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    for key in REQUIRED_SOURCE_METADATA_KEYS:
        if not metadata.get(key):
            issues.append(_issue("metadata_missing", f"missing STARVLA_SOURCE.json field: {key}"))

    expected_values = {
        "algorithm": COLAVLA_NUSCENES_RECIPE.algorithm,
        "upstream_repo_url": COLAVLA_NUSCENES_RECIPE.upstream_repo_url,
        "source_export_policy": EXPECTED_SOURCE_EXPORT_POLICY,
    }
    for key, expected in expected_values.items():
        actual = metadata.get(key)
        if actual and actual != expected:
            issues.append(
                _issue(
                    "metadata_mismatch",
                    f"{key}={actual!r} does not match expected {expected!r}",
                )
            )
    return issues


def _forbidden_artifact_issue(path: Path, source_dir: Path) -> dict[str, str] | None:
    relative_parts = path.relative_to(source_dir).parts
    if any(part in EXCLUDED_DIR_NAMES for part in relative_parts):
        return _issue(
            "forbidden_artifact",
            "source checkout contains generated data/checkpoint/output directory",
            _relative(path, source_dir),
        )
    if path.is_file() and path.suffix in EXCLUDED_SUFFIXES:
        return _issue(
            "forbidden_artifact",
            "source checkout contains generated binary or checkpoint artifact",
            _relative(path, source_dir),
        )
    return None


def audit_upstream_source(
    *,
    algorithm: str,
    source_root: str | Path,
    max_file_size_bytes: int = 20 * 1024 * 1024,
) -> dict[str, object]:
    """Return a JSON-safe source-only audit report for one upstream checkout."""

    if algorithm != "colavla":
        raise ValueError(f"unsupported upstream algorithm: {algorithm}")

    recipe = COLAVLA_NUSCENES_RECIPE
    root = Path(source_root)
    source_dir = root / recipe.upstream_root
    if not source_dir.exists():
        raise FileNotFoundError(source_dir)

    metadata = _source_metadata(source_dir)
    missing_required_paths = [
        _relative(path, root)
        for path in recipe.missing_paths(root)
    ]
    issues = _metadata_issues(metadata)
    for path in missing_required_paths:
        issues.append(_issue("missing_required_path", "recipe required path is absent", path))

    files_scanned = 0
    skipped: dict[str, int] = {}
    private_path_violations: list[dict[str, object]] = []
    for source_file, skip_reason in _iter_source_files(source_dir, max_file_size_bytes):
        forbidden_issue = _forbidden_artifact_issue(source_file, source_dir)
        if forbidden_issue is not None:
            issues.append(forbidden_issue)
        if skip_reason:
            skipped[skip_reason] = skipped.get(skip_reason, 0) + 1
            continue
        if source_file.is_file():
            files_scanned += 1
            for violation in _scan_private_path_markers(source_file, source_dir):
                row = {
                    "relative_path": violation.relative_path,
                    "marker": violation.marker,
                    "line_number": violation.line_number,
                }
                private_path_violations.append(row)
                issues.append(
                    _issue(
                        "private_path_marker",
                        f"source file contains private path marker {violation.marker!r}",
                        violation.relative_path,
                    )
                )

    status = "pass" if not issues else "fail"
    return {
        "algorithm": algorithm,
        "status": status,
        "upstream_root": recipe.upstream_root,
        "source_dir": str(source_dir),
        "metadata": metadata,
        "missing_required_paths": missing_required_paths,
        "private_path_violations": private_path_violations,
        "issues": issues,
        "files_scanned": files_scanned,
        "skipped": dict(sorted(skipped.items())),
        "private_path_markers": sorted(PRIVATE_PATH_MARKERS),
        "forbidden_dir_names": sorted(EXCLUDED_DIR_NAMES),
        "forbidden_suffixes": sorted(EXCLUDED_SUFFIXES),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("colavla",), default="colavla")
    parser.add_argument("--source-root", default=".")
    parser.add_argument("--output-json")
    parser.add_argument("--max-file-size-bytes", type=int, default=20 * 1024 * 1024)
    parser.add_argument("--strict", action="store_true", help="return non-zero when the audit fails")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = audit_upstream_source(
        algorithm=args.algorithm,
        source_root=args.source_root,
        max_file_size_bytes=args.max_file_size_bytes,
    )
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output_json:
        Path(args.output_json).write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    if args.strict and report["status"] != "pass":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
