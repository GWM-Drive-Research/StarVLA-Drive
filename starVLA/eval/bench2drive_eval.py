"""Bench2Drive fixture schema and control-export validation helpers."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from deployment.request import TrajectoryResponse
from deployment.trajectory_to_control import trajectory_to_control
from starVLA.canonical import read_manifest, read_window
from starVLA.eval.metrics import iter_targets, resolve_window_path

BENCH2DRIVE_CONTROL_JSONL_FORMAT = "starvla_bench2drive_control_jsonl_v1"


@dataclass(frozen=True)
class Bench2DriveControlExportConfig:
    """Metadata for a fixture-safe Bench2Drive control export."""

    model_name: str = "starvla_smoke"

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name must be non-empty")


def validate_bench2drive_manifest_actions(manifest_path: str | Path) -> dict[str, object]:
    records = 0
    action_dim: int | None = None
    issues: list[str] = []
    for record, target, mask in iter_targets(manifest_path):
        records += 1
        action_dim = int(target.shape[1])
        if record.dataset != "bench2drive":
            issues.append(f"{record.sample_id}: expected dataset bench2drive, got {record.dataset}")
        if target.ndim != 2 or target.shape[1] < 6:
            issues.append(f"{record.sample_id}: expected trajectory shape [T, >=6], got {target.shape}")
        if not mask.any():
            issues.append(f"{record.sample_id}: action mask has no valid steps")
    return {
        "benchmark": "bench2drive",
        "metric_scope": "fixture_action_schema",
        "records": records,
        "action_dim": action_dim or 0,
        "issues": issues,
        "ok": not issues,
    }


def iter_bench2drive_control_rows(
    manifest_path: str | Path,
    config: Bench2DriveControlExportConfig | None = None,
) -> Iterable[dict[str, Any]]:
    """Yield deterministic CARLA-control rows from canonical trajectories."""

    export_config = config or Bench2DriveControlExportConfig()
    manifest = Path(manifest_path)
    for record in read_manifest(manifest):
        if record.dataset != "bench2drive":
            raise ValueError(f"{record.sample_id}: expected dataset bench2drive, got {record.dataset}")
        window = read_window(resolve_window_path(record, manifest))
        response = TrajectoryResponse(
            sample_id=record.sample_id,
            trajectory=window.target.values,
            mask=window.target.mask,
            dt_s=window.target.dt_s,
            model_name=export_config.model_name,
        )
        command = trajectory_to_control(response, current_speed_mps=window.ego.velocity_mps)
        route_id = str(window.metadata.get("route") or record.metadata.get("route") or record.scene_id)
        yield {
            "format": BENCH2DRIVE_CONTROL_JSONL_FORMAT,
            "dataset": "bench2drive",
            "scene_id": record.scene_id,
            "sample_id": record.sample_id,
            "timestamp_ns": record.timestamp_ns,
            "route_id": route_id,
            "route_command": window.navigation_text,
            "model_name": export_config.model_name,
            "control": {
                "steer": command.steer,
                "throttle": command.throttle,
                "brake": command.brake,
                "target_speed_mps": command.target_speed_mps,
                "limited": command.limited,
            },
            "trajectory": {
                "frame": window.target.frame,
                "dt_s": window.target.dt_s,
                "values": window.target.values.tolist(),
                "mask": window.target.mask.tolist(),
            },
        }


def export_bench2drive_control_jsonl(
    manifest_path: str | Path,
    output_path: str | Path,
    config: Bench2DriveControlExportConfig | None = None,
    *,
    overwrite: bool = True,
) -> int:
    """Write deterministic control rows for a Bench2Drive closed-loop bridge."""

    rows = list(iter_bench2drive_control_rows(manifest_path, config))
    output = Path(output_path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Bench2Drive control export already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)


def validate_bench2drive_control_jsonl(path: str | Path) -> dict[str, Any]:
    """Validate the SDK-free Bench2Drive control export shape."""

    control_path = Path(path)
    records = 0
    issues: list[str] = []
    with control_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            records += 1
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                issues.append(f"{control_path}:{line_no}: invalid JSON: {exc}")
                continue
            issues.extend(_control_row_issues(row, line_no))
    return {
        "benchmark": "bench2drive",
        "metric_scope": "closed_loop_control_export_schema",
        "format": BENCH2DRIVE_CONTROL_JSONL_FORMAT,
        "records": records,
        "issues": issues,
        "ok": records > 0 and not issues,
    }


def _control_row_issues(row: Mapping[str, Any], line_no: int) -> list[str]:
    issues: list[str] = []
    if row.get("format") != BENCH2DRIVE_CONTROL_JSONL_FORMAT:
        issues.append(f"line {line_no}: invalid format")
    if row.get("dataset") != "bench2drive":
        issues.append(f"line {line_no}: expected dataset bench2drive")
    for field_name in ("sample_id", "scene_id", "route_id"):
        if not str(row.get(field_name, "")).strip():
            issues.append(f"line {line_no}: missing {field_name}")
    control = row.get("control")
    if not isinstance(control, Mapping):
        issues.append(f"line {line_no}: missing control object")
        return issues
    for name in ("steer", "throttle", "brake", "target_speed_mps"):
        if name not in control:
            issues.append(f"line {line_no}: missing control.{name}")
    for name in ("steer", "throttle", "brake"):
        if name in control:
            value = float(control[name])
            low = -1.0 if name == "steer" else 0.0
            if value < low or value > 1.0:
                issues.append(f"line {line_no}: control.{name} out of range")
    if "target_speed_mps" in control and float(control["target_speed_mps"]) < 0.0:
        issues.append(f"line {line_no}: control.target_speed_mps must be non-negative")
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate or export Bench2Drive StarVLA artifacts.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_manifest = subparsers.add_parser("validate-manifest-actions")
    validate_manifest.add_argument("manifest")

    export_control = subparsers.add_parser("export-control-jsonl")
    export_control.add_argument("manifest")
    export_control.add_argument("--output", required=True)
    export_control.add_argument("--model-name", default="starvla_smoke")

    validate_control = subparsers.add_parser("validate-control-jsonl")
    validate_control.add_argument("path")

    args = parser.parse_args(argv)
    if args.command == "validate-manifest-actions":
        payload = validate_bench2drive_manifest_actions(args.manifest)
    elif args.command == "export-control-jsonl":
        count = export_bench2drive_control_jsonl(
            args.manifest,
            args.output,
            Bench2DriveControlExportConfig(model_name=args.model_name),
        )
        payload = {"output": args.output, "records": count, "status": "pass" if count > 0 else "fail"}
    else:
        payload = validate_bench2drive_control_jsonl(args.path)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
