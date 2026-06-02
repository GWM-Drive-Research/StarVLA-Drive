"""JSON/JSONL manifest helpers for canonical driving windows."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from starVLA.canonical.schema import (
    AgentState,
    CameraFrame,
    CanonicalDrivingWindow,
    DrivingSchemaError,
    EgoState,
    FutureAgentTrajectory,
    MapContext,
    TrajectoryTarget,
)

WINDOW_SCHEMA_VERSION = "starvla-driving-window-v1"


@dataclass(frozen=True)
class ManifestRecord:
    """Serializable pointer to a canonical driving sample.

    A manifest record should point to data artifacts instead of embedding heavy
    arrays. This keeps public examples lightweight and lets private DWC paths be
    supplied through local config without entering committed code.
    """

    sample_id: str
    dataset: str
    split: str
    scene_id: str
    timestamp_ns: int
    window_path: str | None = None
    sensor_paths: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    action_horizon: int | None = None
    action_dim: int | None = None

    def __post_init__(self) -> None:
        for field_name in ("sample_id", "dataset", "split", "scene_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise DrivingSchemaError(f"manifest.{field_name} must be a non-empty string")
        if self.timestamp_ns < 0:
            raise DrivingSchemaError("manifest.timestamp_ns must be non-negative")
        if self.action_horizon is not None and self.action_horizon <= 0:
            raise DrivingSchemaError("manifest.action_horizon must be positive when present")
        if self.action_dim is not None and self.action_dim <= 0:
            raise DrivingSchemaError("manifest.action_dim must be positive when present")
        object.__setattr__(self, "sensor_paths", dict(self.sensor_paths))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "sample_id": self.sample_id,
            "dataset": self.dataset,
            "split": self.split,
            "scene_id": self.scene_id,
            "timestamp_ns": self.timestamp_ns,
            "sensor_paths": dict(self.sensor_paths),
            "metadata": dict(self.metadata),
        }
        if self.window_path is not None:
            payload["window_path"] = self.window_path
        if self.action_horizon is not None:
            payload["action_horizon"] = self.action_horizon
        if self.action_dim is not None:
            payload["action_dim"] = self.action_dim
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ManifestRecord":
        required = ("sample_id", "dataset", "split", "scene_id", "timestamp_ns")
        missing = [key for key in required if key not in payload]
        if missing:
            raise DrivingSchemaError(f"manifest record missing required fields: {missing}")
        return cls(
            sample_id=str(payload["sample_id"]),
            dataset=str(payload["dataset"]),
            split=str(payload["split"]),
            scene_id=str(payload["scene_id"]),
            timestamp_ns=int(payload["timestamp_ns"]),
            window_path=payload.get("window_path"),
            sensor_paths=payload.get("sensor_paths", {}),
            metadata=payload.get("metadata", {}),
            action_horizon=payload.get("action_horizon"),
            action_dim=payload.get("action_dim"),
        )


def write_manifest(records: Iterable[ManifestRecord], path: str | Path, *, overwrite: bool = False) -> int:
    """Write manifest records as JSONL and return the number of rows."""
    manifest_path = Path(path)
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Manifest already exists: {manifest_path}")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    count = 0
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
            count += 1
    os.replace(tmp_path, manifest_path)
    return count


def read_manifest(path: str | Path) -> list[ManifestRecord]:
    """Read a JSONL manifest into validated records."""
    records: list[ManifestRecord] = []
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DrivingSchemaError(f"Invalid JSON in {manifest_path}:{line_no}: {exc}") from exc
            try:
                records.append(ManifestRecord.from_dict(payload))
            except DrivingSchemaError as exc:
                raise DrivingSchemaError(f"Invalid manifest record in {manifest_path}:{line_no}: {exc}") from exc
    return records


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    return value


def _optional_array(value: np.ndarray | None) -> Any:
    if value is None:
        return None
    return value.tolist()


def _camera_to_dict(camera: CameraFrame) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": camera.name,
        "image_path": camera.image_path,
        "timestamp_ns": camera.timestamp_ns,
        "intrinsics": _optional_array(camera.intrinsics),
        "extrinsics": _optional_array(camera.extrinsics),
        "metadata": _jsonable(camera.metadata),
    }
    if camera.image_path is None and camera.image is not None:
        payload["image"] = camera.image.tolist()
    return {key: value for key, value in payload.items() if value is not None}


def _camera_from_dict(payload: Mapping[str, Any]) -> CameraFrame:
    return CameraFrame(
        name=str(payload["name"]),
        image_path=payload.get("image_path"),
        image=np.asarray(payload["image"], dtype=np.uint8) if "image" in payload else None,
        timestamp_ns=int(payload["timestamp_ns"]) if payload.get("timestamp_ns") is not None else None,
        intrinsics=np.asarray(payload["intrinsics"], dtype=np.float32) if "intrinsics" in payload else None,
        extrinsics=np.asarray(payload["extrinsics"], dtype=np.float32) if "extrinsics" in payload else None,
        metadata=payload.get("metadata", {}),
    )


def _ego_to_dict(ego: EgoState) -> dict[str, Any]:
    return {
        "pose_xy_yaw": ego.pose_xy_yaw.tolist(),
        "velocity_mps": ego.velocity_mps,
        "acceleration_mps2": ego.acceleration_mps2,
        "yaw_rate_rps": ego.yaw_rate_rps,
        "frame": ego.frame,
        "timestamp_ns": ego.timestamp_ns,
    }


def _ego_from_dict(payload: Mapping[str, Any]) -> EgoState:
    return EgoState(
        pose_xy_yaw=np.asarray(payload["pose_xy_yaw"], dtype=np.float32),
        velocity_mps=float(payload["velocity_mps"]),
        acceleration_mps2=float(payload.get("acceleration_mps2", 0.0)),
        yaw_rate_rps=float(payload.get("yaw_rate_rps", 0.0)),
        frame=str(payload.get("frame", "world")),
        timestamp_ns=int(payload["timestamp_ns"]) if payload.get("timestamp_ns") is not None else None,
    )


def _target_to_dict(target: TrajectoryTarget) -> dict[str, Any]:
    return {
        "values": target.values.tolist(),
        "mask": target.mask.tolist(),
        "frame": target.frame,
        "dt_s": target.dt_s,
        "dimensions": list(target.dimensions),
    }


def _target_from_dict(payload: Mapping[str, Any]) -> TrajectoryTarget:
    return TrajectoryTarget(
        values=np.asarray(payload["values"], dtype=np.float32),
        mask=np.asarray(payload["mask"], dtype=np.bool_),
        frame=str(payload.get("frame", "ego")),
        dt_s=float(payload.get("dt_s", 0.5)),
        dimensions=tuple(str(item) for item in payload.get("dimensions", ())),
    )


def _map_to_dict(context: MapContext) -> dict[str, Any]:
    return {
        "route_polyline_xy": context.route_polyline_xy.tolist(),
        "lane_polylines_xy": [lane.tolist() for lane in context.lane_polylines_xy],
        "traffic_light_states": dict(context.traffic_light_states),
        "speed_limit_mps": context.speed_limit_mps,
        "frame": context.frame,
    }


def _map_from_dict(payload: Mapping[str, Any]) -> MapContext:
    return MapContext(
        route_polyline_xy=np.asarray(payload["route_polyline_xy"], dtype=np.float32),
        lane_polylines_xy=tuple(
            np.asarray(lane, dtype=np.float32) for lane in payload.get("lane_polylines_xy", ())
        ),
        traffic_light_states=payload.get("traffic_light_states", {}),
        speed_limit_mps=float(payload["speed_limit_mps"]) if payload.get("speed_limit_mps") is not None else None,
        frame=str(payload.get("frame", "ego")),
    )


def _agents_to_dict(agents: AgentState) -> dict[str, Any]:
    return {
        "boxes_xy_yaw_lw": agents.boxes_xy_yaw_lw.tolist(),
        "velocities_xy": agents.velocities_xy.tolist(),
        "classes": list(agents.classes),
        "track_ids": list(agents.track_ids),
        "frame": agents.frame,
    }


def _agents_from_dict(payload: Mapping[str, Any]) -> AgentState:
    boxes = np.asarray(payload["boxes_xy_yaw_lw"], dtype=np.float32)
    velocities = np.asarray(payload["velocities_xy"], dtype=np.float32)
    if boxes.ndim == 1 and boxes.size == 0:
        boxes = boxes.reshape((0, 5))
    if velocities.ndim == 1 and velocities.size == 0:
        velocities = velocities.reshape((0, 2))
    return AgentState(
        boxes_xy_yaw_lw=boxes,
        velocities_xy=velocities,
        classes=tuple(str(item) for item in payload.get("classes", ())),
        track_ids=tuple(str(item) for item in payload.get("track_ids", ())),
        frame=str(payload.get("frame", "ego")),
    )


def _future_agents_to_dict(future_agents: FutureAgentTrajectory) -> dict[str, Any]:
    return {
        "boxes_xy_yaw_lw": future_agents.boxes_xy_yaw_lw.tolist(),
        "mask": future_agents.mask.tolist(),
        "classes": list(future_agents.classes),
        "track_ids": list(future_agents.track_ids),
        "velocities_xy": future_agents.velocities_xy.tolist(),
        "frame": future_agents.frame,
        "dt_s": future_agents.dt_s,
    }


def _future_agents_from_dict(payload: Mapping[str, Any]) -> FutureAgentTrajectory:
    boxes = np.asarray(payload["boxes_xy_yaw_lw"], dtype=np.float32)
    mask = np.asarray(payload["mask"], dtype=np.bool_)
    velocities = (
        np.asarray(payload["velocities_xy"], dtype=np.float32)
        if payload.get("velocities_xy") is not None
        else None
    )
    if boxes.ndim == 2 and boxes.size == 0 and mask.ndim == 2:
        boxes = boxes.reshape((mask.shape[0], mask.shape[1], 5))
    if velocities is not None and velocities.ndim == 2 and velocities.size == 0 and mask.ndim == 2:
        velocities = velocities.reshape((mask.shape[0], mask.shape[1], 2))
    return FutureAgentTrajectory(
        boxes_xy_yaw_lw=boxes,
        mask=mask,
        classes=tuple(str(item) for item in payload.get("classes", ())),
        track_ids=tuple(str(item) for item in payload.get("track_ids", ())),
        velocities_xy=velocities,
        frame=str(payload.get("frame", "ego")),
        dt_s=float(payload.get("dt_s", 0.5)),
    )


def window_to_dict(window: CanonicalDrivingWindow) -> dict[str, Any]:
    """Convert a canonical window into a JSON-serializable dictionary."""
    payload: dict[str, Any] = {
        "schema_version": WINDOW_SCHEMA_VERSION,
        "dataset": window.dataset,
        "split": window.split,
        "scene_id": window.scene_id,
        "sample_id": window.sample_id,
        "timestamp_ns": window.timestamp_ns,
        "cameras": [_camera_to_dict(camera) for camera in window.cameras],
        "ego": _ego_to_dict(window.ego),
        "target": _target_to_dict(window.target),
        "navigation_text": window.navigation_text,
        "ego_history_xy_yaw": _optional_array(window.ego_history_xy_yaw),
        "map_context": _map_to_dict(window.map_context) if window.map_context is not None else None,
        "agents": _agents_to_dict(window.agents) if window.agents is not None else None,
        "future_agents": _future_agents_to_dict(window.future_agents) if window.future_agents is not None else None,
        "world_targets": _jsonable(window.world_targets),
        "metadata": _jsonable(window.metadata),
    }
    return {key: value for key, value in payload.items() if value is not None}


def window_from_dict(payload: Mapping[str, Any]) -> CanonicalDrivingWindow:
    """Validate and hydrate a canonical window from a JSON dictionary."""
    required = ("dataset", "split", "scene_id", "sample_id", "timestamp_ns", "cameras", "ego", "target")
    missing = [key for key in required if key not in payload]
    if missing:
        raise DrivingSchemaError(f"window missing required fields: {missing}")

    schema_version = payload.get("schema_version", WINDOW_SCHEMA_VERSION)
    if schema_version != WINDOW_SCHEMA_VERSION:
        raise DrivingSchemaError(f"Unsupported window schema_version: {schema_version}")

    cameras = tuple(_camera_from_dict(camera) for camera in payload["cameras"])
    return CanonicalDrivingWindow(
        dataset=str(payload["dataset"]),
        split=str(payload["split"]),
        scene_id=str(payload["scene_id"]),
        sample_id=str(payload["sample_id"]),
        timestamp_ns=int(payload["timestamp_ns"]),
        cameras=cameras,
        ego=_ego_from_dict(payload["ego"]),
        target=_target_from_dict(payload["target"]),
        navigation_text=str(payload.get("navigation_text", "")),
        ego_history_xy_yaw=np.asarray(payload["ego_history_xy_yaw"], dtype=np.float32)
        if payload.get("ego_history_xy_yaw") is not None
        else None,
        map_context=_map_from_dict(payload["map_context"]) if payload.get("map_context") is not None else None,
        agents=_agents_from_dict(payload["agents"]) if payload.get("agents") is not None else None,
        future_agents=_future_agents_from_dict(payload["future_agents"])
        if payload.get("future_agents") is not None
        else None,
        world_targets=payload.get("world_targets", {}),
        metadata=payload.get("metadata", {}),
    )


def write_window(window: CanonicalDrivingWindow, path: str | Path, *, overwrite: bool = False) -> None:
    """Write one canonical driving window as compact JSON."""
    window_path = Path(path)
    if window_path.exists() and not overwrite:
        raise FileExistsError(f"Window already exists: {window_path}")
    window_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = window_path.with_suffix(window_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(window_to_dict(window), handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, window_path)


def read_window(path: str | Path) -> CanonicalDrivingWindow:
    """Read one canonical driving window JSON file."""
    window_path = Path(path)
    try:
        payload = json.loads(window_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DrivingSchemaError(f"Invalid window JSON in {window_path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise DrivingSchemaError(f"Expected object window in {window_path}")
    try:
        return window_from_dict(payload)
    except DrivingSchemaError as exc:
        raise DrivingSchemaError(f"Invalid window in {window_path}: {exc}") from exc
