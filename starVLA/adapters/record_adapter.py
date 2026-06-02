"""Small mapping-record adapter shared by public dataset smoke fixtures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from starVLA.canonical import (
    CameraFrame,
    CanonicalDrivingWindow,
    DrivingSchemaError,
    EgoState,
    ManifestRecord,
    MapContext,
    TrajectoryTarget,
    write_manifest,
    write_window,
)


@dataclass(frozen=True)
class RecordWindowConfig:
    dataset: str
    split: str
    source_adapter: str
    action_horizon: int = 16
    action_dim: int = 6
    action_dt_s: float = 0.5

    def __post_init__(self) -> None:
        if not self.dataset.strip():
            raise DrivingSchemaError("dataset must be a non-empty string")
        if not self.split.strip():
            raise DrivingSchemaError("split must be a non-empty string")
        if not self.source_adapter.strip():
            raise DrivingSchemaError("source_adapter must be a non-empty string")
        if self.action_horizon <= 0:
            raise DrivingSchemaError("action_horizon must be positive")
        if self.action_dim <= 0:
            raise DrivingSchemaError("action_dim must be positive")
        if self.action_dt_s <= 0:
            raise DrivingSchemaError("action_dt_s must be positive")


def _required_str(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if value is None or not str(value).strip():
        raise DrivingSchemaError(f"record.{key} must be a non-empty string")
    return str(value)


def _timestamp_ns(record: Mapping[str, Any]) -> int:
    if "timestamp_ns" in record:
        return int(record["timestamp_ns"])
    if "timestamp_us" in record:
        return int(record["timestamp_us"]) * 1000
    return 0


def _camera_frames(record: Mapping[str, Any]) -> tuple[CameraFrame, ...]:
    camera_paths = record.get("camera_paths") or record.get("sensor_paths")
    if not isinstance(camera_paths, Mapping) or not camera_paths:
        raise DrivingSchemaError("record.camera_paths must contain at least one camera")

    intrinsics = record.get("camera_intrinsics", {})
    extrinsics = record.get("camera_extrinsics", {})
    frames: list[CameraFrame] = []
    for name, image_path in camera_paths.items():
        frames.append(
            CameraFrame(
                name=str(name),
                image_path=str(image_path),
                timestamp_ns=_timestamp_ns(record),
                intrinsics=np.asarray(intrinsics[name], dtype=np.float32) if name in intrinsics else None,
                extrinsics=np.asarray(extrinsics[name], dtype=np.float32) if name in extrinsics else None,
            )
        )
    return tuple(frames)


def _ego_state(record: Mapping[str, Any]) -> EgoState:
    pose = np.asarray(record.get("ego_pose_xy_yaw", (0.0, 0.0, 0.0)), dtype=np.float32)
    return EgoState(
        pose_xy_yaw=pose,
        velocity_mps=float(record.get("velocity_mps", 0.0)),
        acceleration_mps2=float(record.get("acceleration_mps2", 0.0)),
        yaw_rate_rps=float(record.get("yaw_rate_rps", 0.0)),
        frame=str(record.get("ego_frame", "world")),
        timestamp_ns=_timestamp_ns(record),
    )


def _trajectory(record: Mapping[str, Any], config: RecordWindowConfig) -> TrajectoryTarget:
    raw_values = np.asarray(record.get("future_trajectory"), dtype=np.float32)
    if raw_values.ndim != 2:
        raise DrivingSchemaError("record.future_trajectory must have shape [T, D]")

    values = np.zeros((config.action_horizon, config.action_dim), dtype=np.float32)
    horizon = min(config.action_horizon, raw_values.shape[0])
    dim = min(config.action_dim, raw_values.shape[1])
    values[:horizon, :dim] = raw_values[:horizon, :dim]

    if record.get("action_mask") is None:
        mask = np.zeros((config.action_horizon,), dtype=np.bool_)
        mask[:horizon] = True
    else:
        raw_mask = np.asarray(record["action_mask"], dtype=np.bool_)
        mask = np.zeros((config.action_horizon,), dtype=np.bool_)
        mask[: min(config.action_horizon, raw_mask.shape[0])] = raw_mask[: config.action_horizon]

    return TrajectoryTarget(
        values=values,
        mask=mask,
        frame=str(record.get("target_frame", "ego")),
        dt_s=float(record.get("action_dt_s", config.action_dt_s)),
    )


def _map_context(record: Mapping[str, Any]) -> MapContext | None:
    route = record.get("route_polyline_xy")
    if route is None:
        return None
    return MapContext(
        route_polyline_xy=np.asarray(route, dtype=np.float32),
        lane_polylines_xy=tuple(np.asarray(lane, dtype=np.float32) for lane in record.get("lane_polylines_xy", ())),
        traffic_light_states=record.get("traffic_light_states", {}),
        speed_limit_mps=record.get("speed_limit_mps"),
        frame=str(record.get("map_frame", "ego")),
    )


def build_window_from_record(record: Mapping[str, Any], config: RecordWindowConfig) -> CanonicalDrivingWindow:
    """Convert a small public smoke record into a canonical window."""
    metadata = {
        "source_adapter": config.source_adapter,
        **dict(record.get("metadata", {})),
    }
    command = str(record.get("navigation_text") or record.get("command") or "")
    if record.get("command") is not None:
        metadata["command"] = str(record["command"])

    return CanonicalDrivingWindow(
        dataset=str(record.get("dataset") or config.dataset),
        split=str(record.get("split") or config.split),
        scene_id=_required_str(record, "scene_id"),
        sample_id=_required_str(record, "sample_id"),
        timestamp_ns=_timestamp_ns(record),
        cameras=_camera_frames(record),
        ego=_ego_state(record),
        target=_trajectory(record, config),
        navigation_text=command,
        ego_history_xy_yaw=np.asarray(record["ego_history_xy_yaw"], dtype=np.float32)
        if record.get("ego_history_xy_yaw") is not None
        else None,
        map_context=_map_context(record),
        metadata=metadata,
    )


def write_manifest_from_records(
    records: Iterable[Mapping[str, Any]],
    output_dir: str | Path,
    config: RecordWindowConfig,
    *,
    overwrite: bool = False,
) -> int:
    """Write smoke records as canonical windows plus a manifest."""
    root = Path(output_dir)
    window_dir = root / "windows"
    manifest_records: list[ManifestRecord] = []
    for record in records:
        window = build_window_from_record(record, config)
        window_path = window_dir / f"{window.sample_id}.json"
        write_window(window, window_path, overwrite=overwrite)
        manifest_records.append(
            ManifestRecord(
                sample_id=window.sample_id,
                dataset=window.dataset,
                split=window.split,
                scene_id=window.scene_id,
                timestamp_ns=window.timestamp_ns,
                window_path=str(window_path.relative_to(root)),
                sensor_paths={camera.name: camera.image_path or "" for camera in window.cameras},
                metadata={"source_adapter": config.source_adapter},
                action_horizon=window.action_horizon,
                action_dim=window.action_dim,
            )
        )
    return write_manifest(manifest_records, root / "manifest.jsonl", overwrite=overwrite)
