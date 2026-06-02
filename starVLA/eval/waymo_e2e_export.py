"""Waymo E2E prediction export smoke helpers.

The public smoke format mirrors the Waymo E2ED challenge proto structure while
remaining JSON-based and SDK-free. A later optional writer can turn the same
rows into official protobuf bytes when the Waymo SDK is present.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from starVLA.canonical import ManifestRecord, read_manifest, read_window
from starVLA.eval.metrics import resolve_window_path

WAYMO_E2E_SUBMISSION_TYPE = "E2ED_SUBMISSION"
WAYMO_E2E_JSONL_FORMAT = "starvla_waymo_e2ed_prediction_jsonl_v1"
WAYMO_E2E_JSON_FORMAT = "starvla_waymo_e2ed_submission_json_v1"
WAYMO_E2E_WAYPOINTS = 20
WAYMO_E2E_WAYPOINT_DT_S = 0.25


@dataclass(frozen=True)
class WaymoE2EExportConfig:
    """Metadata required for a Waymo E2ED challenge-shaped submission smoke."""

    account_name: str = ""
    unique_method_name: str = "starvla_smoke"
    authors: tuple[str, ...] = ("StarVLA",)
    affiliation: str = ""
    description: str = "StarVLA-Drive fixture export smoke; not an official score claim."
    method_link: str = ""
    uses_public_model_pretraining: bool = True
    public_model_names: tuple[str, ...] = ()
    num_model_parameters: str = "0"
    prediction_horizon: int = WAYMO_E2E_WAYPOINTS
    prediction_dt_s: float = WAYMO_E2E_WAYPOINT_DT_S

    def __post_init__(self) -> None:
        if self.prediction_horizon <= 0:
            raise ValueError("prediction_horizon must be positive")
        if self.prediction_dt_s <= 0:
            raise ValueError("prediction_dt_s must be positive")
        if not self.unique_method_name.strip():
            raise ValueError("unique_method_name must be non-empty")
        object.__setattr__(self, "authors", tuple(self.authors))
        object.__setattr__(self, "public_model_names", tuple(self.public_model_names))


def resample_waymo_e2e_trajectory(
    trajectory: Iterable[Iterable[float]],
    *,
    source_dt_s: float,
    target_horizon: int = WAYMO_E2E_WAYPOINTS,
    target_dt_s: float = WAYMO_E2E_WAYPOINT_DT_S,
) -> dict[str, Any]:
    """Return 20-step 4Hz Waymo E2ED-style `pos_x`/`pos_y` waypoints.

    Canonical trajectory labels can use shorter horizons or coarser time steps.
    The export smoke anchors the ego pose at `(0, 0)`, interpolates inside the
    provided horizon, and linearly extrapolates past the last canonical target.
    """

    if source_dt_s <= 0 or target_dt_s <= 0 or target_horizon <= 0:
        raise ValueError("source_dt_s, target_dt_s, and target_horizon must be positive")
    values = np.asarray(list(trajectory), dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 2:
        raise ValueError("trajectory must have shape [T, D>=2] and at least one step")

    xy = values[:, :2]
    source_times = np.arange(1, xy.shape[0] + 1, dtype=np.float32) * float(source_dt_s)
    anchor_times = np.concatenate([np.array([0.0], dtype=np.float32), source_times])
    anchor_x = np.concatenate([np.array([0.0], dtype=np.float32), xy[:, 0]])
    anchor_y = np.concatenate([np.array([0.0], dtype=np.float32), xy[:, 1]])
    target_times = np.arange(1, target_horizon + 1, dtype=np.float32) * float(target_dt_s)

    pos_x = _interp_extrapolate(anchor_times, anchor_x, target_times)
    pos_y = _interp_extrapolate(anchor_times, anchor_y, target_times)
    return {
        "pos_x": _round_float_list(pos_x),
        "pos_y": _round_float_list(pos_y),
        "waypoint_count": int(target_horizon),
        "waypoint_dt_s": float(target_dt_s),
        "coordinate_frame": "ego_at_current_frame",
    }


def export_waymo_e2e_predictions(
    manifest_path: str | Path,
    output_path: str | Path,
    config: WaymoE2EExportConfig | None = None,
    *,
    overwrite: bool = True,
) -> int:
    """Write challenge-shaped Waymo E2E prediction rows as JSONL."""

    rows = list(iter_waymo_e2e_prediction_rows(manifest_path, config or WaymoE2EExportConfig()))
    output = Path(output_path)
    _prepare_output_path(output, overwrite=overwrite)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)


def export_waymo_e2e_submission_json(
    manifest_path: str | Path,
    output_path: str | Path,
    config: WaymoE2EExportConfig | None = None,
    *,
    overwrite: bool = True,
) -> int:
    """Write one SDK-free JSON package that mirrors Waymo E2ED submission fields."""

    export_config = config or WaymoE2EExportConfig()
    rows = list(iter_waymo_e2e_prediction_rows(manifest_path, export_config))
    payload = {
        "format": WAYMO_E2E_JSON_FORMAT,
        "submission_type": WAYMO_E2E_SUBMISSION_TYPE,
        "account_name": export_config.account_name,
        "unique_method_name": export_config.unique_method_name,
        "authors": list(export_config.authors),
        "affiliation": export_config.affiliation,
        "description": export_config.description,
        "method_link": export_config.method_link,
        "uses_public_model_pretraining": export_config.uses_public_model_pretraining,
        "public_model_names": list(export_config.public_model_names),
        "num_model_parameters": export_config.num_model_parameters,
        "prediction_waypoint_count": export_config.prediction_horizon,
        "prediction_waypoint_dt_s": export_config.prediction_dt_s,
        "predictions": rows,
    }

    output = Path(output_path)
    _prepare_output_path(output, overwrite=overwrite)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return len(rows)


def export_waymo_e2e_submission_proto(
    manifest_path: str | Path,
    output_path: str | Path,
    config: WaymoE2EExportConfig | None = None,
    *,
    overwrite: bool = True,
    sdk_path: str | Path | None = None,
    submission_module: Any | None = None,
) -> int:
    """Write official Waymo E2ED submission protobuf bytes when the SDK is available."""

    export_config = config or WaymoE2EExportConfig()
    rows = list(iter_waymo_e2e_prediction_rows(manifest_path, export_config))
    module = submission_module or load_waymo_e2e_submission_module(sdk_path)
    submission = build_waymo_e2e_submission_proto(rows, export_config, module)
    output = Path(output_path)
    _prepare_output_path(output, overwrite=overwrite)
    output.write_bytes(submission.SerializeToString())
    return len(rows)


def load_waymo_e2e_submission_module(sdk_path: str | Path | None = None) -> Any:
    """Load Waymo's generated E2ED submission proto module."""

    if sdk_path is not None:
        sdk = str(Path(sdk_path))
        if sdk not in sys.path:
            sys.path.insert(0, sdk)
    try:
        return importlib.import_module("waymo_open_dataset.protos.end_to_end_driving_submission_pb2")
    except Exception as exc:  # pragma: no cover - depends on optional external SDK.
        raise RuntimeError(
            "Waymo E2ED submission proto import failed. Install waymo-open-dataset or pass "
            "--sdk-path pointing to waymo_open_dataset/protos/end_to_end_driving_submission_pb2.py."
        ) from exc


def build_waymo_e2e_submission_proto(
    rows: Iterable[Mapping[str, Any]],
    config: WaymoE2EExportConfig,
    submission_module: Any,
) -> Any:
    """Create a Waymo `E2EDChallengeSubmission` message from prediction rows."""

    submission = submission_module.E2EDChallengeSubmission()
    submission.submission_type = _submission_type_value(submission)
    submission.account_name = config.account_name
    submission.unique_method_name = config.unique_method_name
    submission.authors.extend(config.authors)
    submission.affiliation = config.affiliation
    submission.description = config.description
    submission.method_link = config.method_link
    submission.uses_public_model_pretraining = config.uses_public_model_pretraining
    submission.public_model_names.extend(config.public_model_names)
    submission.num_model_parameters = config.num_model_parameters

    count = 0
    for row in rows:
        prediction = submission.predictions.add()
        prediction.frame_name = str(row["frame_name"])
        trajectory = row["trajectory"]
        prediction.trajectory.pos_x.extend(float(value) for value in trajectory["pos_x"])
        prediction.trajectory.pos_y.extend(float(value) for value in trajectory["pos_y"])
        count += 1
    if count == 0:
        raise ValueError("Waymo E2E protobuf submission requires at least one prediction")
    return submission


def iter_waymo_e2e_prediction_rows(
    manifest_path: str | Path,
    config: WaymoE2EExportConfig,
) -> Iterable[dict[str, Any]]:
    manifest = Path(manifest_path)
    for record in read_manifest(manifest):
        window = read_window(resolve_window_path(record, manifest))
        valid = np.asarray(window.target.mask, dtype=np.bool_)
        target = np.asarray(window.target.values, dtype=np.float32)[valid]
        trajectory = resample_waymo_e2e_trajectory(
            target,
            source_dt_s=window.target.dt_s,
            target_horizon=config.prediction_horizon,
            target_dt_s=config.prediction_dt_s,
        )
        yield {
            "format": WAYMO_E2E_JSONL_FORMAT,
            "submission_type": WAYMO_E2E_SUBMISSION_TYPE,
            "dataset": record.dataset,
            "split": record.split,
            "scene_id": record.scene_id,
            "sample_id": record.sample_id,
            "frame_name": _waymo_frame_name(record, window.metadata),
            "timestamp_micros": int(record.timestamp_ns // 1000),
            "trajectory": trajectory,
            "source": {
                "manifest": str(manifest),
                "window_path": record.window_path,
                "target_frame": window.target.frame,
                "target_dt_s": window.target.dt_s,
                "target_horizon": window.target.horizon,
            },
        }


def validate_waymo_e2e_prediction_jsonl(path: str | Path) -> dict[str, Any]:
    """Validate the SDK-free JSONL export shape before any RFS/challenge claim."""

    issues: list[str] = []
    frame_names: set[str] = set()
    records = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            records += 1
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                issues.append(f"line {line_no}: invalid JSON: {exc}")
                continue
            _validate_prediction_row(row, line_no=line_no, issues=issues)
            frame_name = row.get("frame_name")
            if isinstance(frame_name, str):
                if frame_name in frame_names:
                    issues.append(f"line {line_no}: duplicate frame_name {frame_name}")
                frame_names.add(frame_name)
    if records == 0:
        issues.append("prediction file contains no records")
    return {"ok": not issues, "records": records, "issues": issues}


def validate_waymo_e2e_submission_json(path: str | Path) -> dict[str, Any]:
    """Validate the SDK-free submission JSON package."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    issues: list[str] = []
    if payload.get("format") != WAYMO_E2E_JSON_FORMAT:
        issues.append("submission format mismatch")
    if payload.get("submission_type") != WAYMO_E2E_SUBMISSION_TYPE:
        issues.append("submission_type must be E2ED_SUBMISSION")
    predictions = payload.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        issues.append("predictions must be a non-empty list")
        predictions = []
    for index, row in enumerate(predictions, start=1):
        _validate_prediction_row(row, line_no=index, issues=issues)
    return {"ok": not issues, "records": len(predictions), "issues": issues}


def validate_waymo_e2e_submission_proto(
    path: str | Path,
    *,
    sdk_path: str | Path | None = None,
    submission_module: Any | None = None,
) -> dict[str, Any]:
    """Validate official protobuf bytes without invoking challenge scoring."""

    module = submission_module or load_waymo_e2e_submission_module(sdk_path)
    submission = module.E2EDChallengeSubmission()
    submission.ParseFromString(Path(path).read_bytes())
    issues: list[str] = []
    if submission.submission_type != _submission_type_value(submission):
        issues.append("submission_type must be E2ED_SUBMISSION")
    if not submission.unique_method_name:
        issues.append("unique_method_name must be non-empty")
    predictions = list(submission.predictions)
    if not predictions:
        issues.append("predictions must be non-empty")
    for index, prediction in enumerate(predictions, start=1):
        row = {
            "submission_type": WAYMO_E2E_SUBMISSION_TYPE,
            "frame_name": prediction.frame_name,
            "trajectory": {
                "pos_x": list(prediction.trajectory.pos_x),
                "pos_y": list(prediction.trajectory.pos_y),
            },
        }
        _validate_prediction_row(row, line_no=index, issues=issues)
    return {"ok": not issues, "records": len(predictions), "issues": issues}


def _validate_prediction_row(row: Mapping[str, Any], *, line_no: int, issues: list[str]) -> None:
    if row.get("submission_type") != WAYMO_E2E_SUBMISSION_TYPE:
        issues.append(f"line {line_no}: submission_type must be E2ED_SUBMISSION")
    if not isinstance(row.get("frame_name"), str) or not row["frame_name"].strip():
        issues.append(f"line {line_no}: frame_name must be a non-empty string")
    trajectory = row.get("trajectory")
    if not isinstance(trajectory, Mapping):
        issues.append(f"line {line_no}: trajectory must be an object")
        return
    pos_x = trajectory.get("pos_x")
    pos_y = trajectory.get("pos_y")
    if not isinstance(pos_x, list) or not isinstance(pos_y, list):
        issues.append(f"line {line_no}: trajectory.pos_x and pos_y must be lists")
        return
    if len(pos_x) != WAYMO_E2E_WAYPOINTS or len(pos_y) != WAYMO_E2E_WAYPOINTS:
        issues.append(f"line {line_no}: trajectory must contain {WAYMO_E2E_WAYPOINTS} waypoints")
    if not _all_finite(pos_x) or not _all_finite(pos_y):
        issues.append(f"line {line_no}: trajectory coordinates must be finite")


def _interp_extrapolate(times: np.ndarray, values: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    interpolated = np.interp(target_times, times, values)
    after = target_times > times[-1]
    if after.any():
        if len(times) >= 2 and times[-1] > times[-2]:
            velocity = (values[-1] - values[-2]) / (times[-1] - times[-2])
        else:
            velocity = 0.0
        interpolated[after] = values[-1] + velocity * (target_times[after] - times[-1])
    return interpolated.astype(np.float32)


def _round_float_list(values: np.ndarray) -> list[float]:
    return [round(float(value), 6) for value in values.tolist()]


def _all_finite(values: Iterable[Any]) -> bool:
    try:
        array = np.asarray(list(values), dtype=np.float32)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(array).all())


def _waymo_frame_name(record: ManifestRecord, window_metadata: Mapping[str, Any]) -> str:
    for value in (
        window_metadata.get("context_name"),
        record.metadata.get("context_name"),
        record.scene_id,
    ):
        if value is not None and str(value).strip():
            return str(value)
    return record.sample_id


def _submission_type_value(submission: Any) -> int:
    value = getattr(submission, "E2ED_SUBMISSION", None)
    if value is not None:
        return int(value)
    enum_type = type(submission)
    value = getattr(enum_type, "E2ED_SUBMISSION", None)
    if value is not None:
        return int(value)
    raise AttributeError("Waymo E2EDChallengeSubmission is missing E2ED_SUBMISSION enum value")


def _prepare_output_path(path: Path, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Waymo export already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Waymo E2E prediction smoke artifacts.")
    parser.add_argument("--manifest", required=True, help="Canonical Waymo E2E manifest.jsonl.")
    parser.add_argument("--output", required=True, help="Output JSONL, JSON, or protobuf path.")
    parser.add_argument("--format", choices=("jsonl", "json", "pb"), default="jsonl")
    parser.add_argument("--sdk-path", help="Optional directory containing the waymo_open_dataset package.")
    parser.add_argument("--account-name", default=os.environ.get("WAYMO_ACCOUNT_NAME", ""))
    parser.add_argument("--method-name", default="starvla_smoke")
    parser.add_argument("--author", action="append", default=[])
    parser.add_argument("--affiliation", default="")
    parser.add_argument("--description", default="StarVLA-Drive export smoke; not an official score claim.")
    parser.add_argument("--method-link", default="")
    parser.add_argument("--public-model-name", action="append", default=[])
    parser.add_argument("--num-model-parameters", default="0")
    parser.add_argument("--no-public-model-pretraining", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    config = WaymoE2EExportConfig(
        account_name=args.account_name,
        unique_method_name=args.method_name,
        authors=tuple(args.author) or ("StarVLA",),
        affiliation=args.affiliation,
        description=args.description,
        method_link=args.method_link,
        uses_public_model_pretraining=not args.no_public_model_pretraining,
        public_model_names=tuple(args.public_model_name),
        num_model_parameters=args.num_model_parameters,
    )
    if args.format == "pb":
        count = export_waymo_e2e_submission_proto(
            args.manifest,
            args.output,
            config,
            overwrite=args.overwrite,
            sdk_path=args.sdk_path,
        )
        validation = validate_waymo_e2e_submission_proto(args.output, sdk_path=args.sdk_path)
    elif args.format == "json":
        count = export_waymo_e2e_submission_json(args.manifest, args.output, config, overwrite=args.overwrite)
        validation = validate_waymo_e2e_submission_json(args.output)
    else:
        count = export_waymo_e2e_predictions(args.manifest, args.output, config, overwrite=args.overwrite)
        validation = validate_waymo_e2e_prediction_jsonl(args.output)
    if not validation["ok"]:
        raise ValueError(f"Waymo export validation failed: {validation['issues']}")
    print(json.dumps({"output": args.output, "records": count, "validation": validation}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
