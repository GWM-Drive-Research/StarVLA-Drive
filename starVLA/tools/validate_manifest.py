"""Validate canonical StarVLA manifest files."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from starVLA.canonical import DrivingSchemaError, read_manifest, read_window, validate_manifest_record

PRIVATE_PATH_MARKERS = ("/mnt/", "/cpfs/", "/nfs/", "/Users/")


@dataclass(frozen=True)
class ManifestValidationResult:
    manifest_path: str
    records: int
    issues: tuple[str, ...]
    datasets: tuple[str, ...] = ()
    splits: tuple[str, ...] = ()
    camera_names: tuple[str, ...] = ()
    action_horizons: tuple[int, ...] = ()
    action_dims: tuple[int, ...] = ()
    trainability_scopes: tuple[str, ...] = ()
    valid_target_steps: int = 0
    total_target_steps: int = 0

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, object]:
        return {
            "manifest_path": self.manifest_path,
            "records": self.records,
            "issues": list(self.issues),
            "ok": self.ok,
            "datasets": list(self.datasets),
            "splits": list(self.splits),
            "camera_names": list(self.camera_names),
            "action_horizons": list(self.action_horizons),
            "action_dims": list(self.action_dims),
            "trainability_scopes": list(self.trainability_scopes),
            "valid_target_steps": self.valid_target_steps,
            "total_target_steps": self.total_target_steps,
        }


def _is_private_path(path: str) -> bool:
    return any(marker in path for marker in PRIVATE_PATH_MARKERS)


def _resolve(path: str, root: Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return root / candidate


def validate_manifest_path(path: str | Path) -> ManifestValidationResult:
    manifest_path = Path(path)
    root = manifest_path.parent
    issues: list[str] = []
    datasets: set[str] = set()
    splits: set[str] = set()
    camera_names: set[str] = set()
    action_horizons: set[int] = set()
    action_dims: set[int] = set()
    trainability_scopes: set[str] = set()
    valid_target_steps = 0
    total_target_steps = 0

    try:
        records = read_manifest(manifest_path)
    except (OSError, DrivingSchemaError) as exc:
        return ManifestValidationResult(str(manifest_path), 0, (str(exc),))

    if not records:
        issues.append("manifest has no records")

    for row_idx, record in enumerate(records):
        for issue in validate_manifest_record(record):
            issues.append(f"record[{row_idx}].{issue.field}: {issue.message}")
        datasets.add(record.dataset)
        splits.add(record.split)
        trainability_scopes.add(str(record.metadata.get("trainability_scope", "trajectory_action")))
        if record.action_horizon is not None:
            action_horizons.add(record.action_horizon)
        if record.action_dim is not None:
            action_dims.add(record.action_dim)
        for label, artifact_path in (("window_path", record.window_path), *record.sensor_paths.items()):
            if artifact_path is None:
                continue
            if _is_private_path(str(artifact_path)):
                issues.append(f"record[{row_idx}].{label}: private path {artifact_path}")

        if record.window_path is None:
            continue
        window_path = _resolve(record.window_path, root)
        if not window_path.exists():
            issues.append(f"record[{row_idx}].window_path missing: {window_path}")
            continue
        try:
            window = read_window(window_path)
        except DrivingSchemaError as exc:
            issues.append(f"record[{row_idx}].window invalid: {exc}")
            continue
        action_horizons.add(window.action_horizon)
        action_dims.add(window.action_dim)
        trainability_scope = str(
            window.metadata.get("trainability_scope", record.metadata.get("trainability_scope", "trajectory_action"))
        )
        trainability_scopes.add(trainability_scope)
        valid_target_steps += int(window.target.mask.sum())
        total_target_steps += int(window.target.mask.shape[0])
        if not window.target.mask.any() and trainability_scope != "pretraining_only":
            issues.append(f"record[{row_idx}].target.mask has no valid steps")
        for camera in window.cameras:
            camera_names.add(camera.name)
            if camera.image_path is None:
                continue
            if _is_private_path(camera.image_path):
                issues.append(f"record[{row_idx}].camera[{camera.name}] private path {camera.image_path}")
            image_path = _resolve(camera.image_path, root)
            if not image_path.exists():
                issues.append(f"record[{row_idx}].camera[{camera.name}] missing image: {image_path}")

    return ManifestValidationResult(
        str(manifest_path),
        len(records),
        tuple(issues),
        datasets=tuple(sorted(datasets)),
        splits=tuple(sorted(splits)),
        camera_names=tuple(sorted(camera_names)),
        action_horizons=tuple(sorted(action_horizons)),
        action_dims=tuple(sorted(action_dims)),
        trainability_scopes=tuple(sorted(trainability_scopes)),
        valid_target_steps=valid_target_steps,
        total_target_steps=total_target_steps,
    )


def validate_many(paths: Iterable[str | Path]) -> list[ManifestValidationResult]:
    return [validate_manifest_path(path) for path in paths]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate StarVLA canonical manifest files.")
    parser.add_argument("manifest", nargs="+", help="Manifest JSONL path(s).")
    args = parser.parse_args(argv)

    results = validate_many(args.manifest)
    print(json.dumps([result.to_dict() for result in results], indent=2, sort_keys=True))
    return 0 if all(result.ok for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
