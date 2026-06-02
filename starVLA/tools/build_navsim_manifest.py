"""Build StarVLA canonical manifests from NAVSIM/OpenScene trainval logs.

The official NAVSIM `navhard_two_stage` synthetic scene pickles are evaluation
inputs and do not carry future ego labels. This builder targets trainval log
pickles instead, where consecutive frames provide supervised future ego poses
and camera paths. It stays dependency-light and avoids importing navsim or
nuplan-devkit in the training runtime.
"""

from __future__ import annotations

import argparse
import math
import pickle
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from starVLA.canonical import (
    AgentState,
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
from starVLA.canonical.coordinates import world_to_ego_poses

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class NavsimManifestBuildStats:
    """Counters reported by the NAVSIM manifest builder."""

    records: int
    skipped_missing_sensors: int = 0


def _safe_id(value: object) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(value).strip()).strip("_")
    return cleaned or "unknown"


def _target_dimensions(action_dim: int) -> tuple[str, ...]:
    base = ("x", "y", "yaw", "velocity", "acceleration", "valid")
    if action_dim <= len(base):
        return base[:action_dim]
    return base + tuple(f"extra_{idx}" for idx in range(action_dim - len(base)))


def _yaw_from_quaternion(rotation: Sequence[float] | np.ndarray | None) -> float:
    if rotation is None or len(rotation) != 4:
        return 0.0
    w, x, y, z = [float(value) for value in rotation]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _pose_xy_yaw(row: Mapping[str, Any]) -> np.ndarray:
    translation = np.asarray(row.get("ego2global_translation"), dtype=np.float32)
    if translation.shape[0] < 2:
        raise DrivingSchemaError("NAVSIM row missing ego2global_translation")
    return np.asarray(
        [float(translation[0]), float(translation[1]), _yaw_from_quaternion(row.get("ego2global_rotation"))],
        dtype=np.float32,
    )


def _extrinsics_from_camera(camera: Mapping[str, Any]) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    rotation = camera.get("sensor2lidar_rotation")
    translation = camera.get("sensor2lidar_translation")
    if rotation is not None:
        matrix[:3, :3] = np.asarray(rotation, dtype=np.float32)
    if translation is not None:
        matrix[:3, 3] = np.asarray(translation, dtype=np.float32)[:3]
    return matrix


def _load_log(path: Path) -> list[Mapping[str, Any]]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, list):
        raise DrivingSchemaError(f"NAVSIM log pickle must contain a frame list: {path}")
    rows: list[Mapping[str, Any]] = []
    for index, row in enumerate(payload):
        if not isinstance(row, Mapping):
            raise DrivingSchemaError(f"NAVSIM row {index} must be a mapping: {path}")
        rows.append(row)
    return rows


def _resolve_sensor_path(sensor_root: Path, raw_path: object) -> Path:
    raw = str(raw_path)
    candidates = [Path(raw), sensor_root / raw.lstrip("./")]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"NAVSIM camera path not found for {raw_path!r} under {sensor_root}")


def _select_camera(row: Mapping[str, Any], camera_channel: str) -> Mapping[str, Any]:
    cameras = row.get("cams")
    if not isinstance(cameras, Mapping) or not cameras:
        raise DrivingSchemaError("NAVSIM row missing cams mapping")
    camera = cameras.get(camera_channel)
    if camera is None:
        camera = next(iter(cameras.values()))
    if not isinstance(camera, Mapping):
        raise DrivingSchemaError(f"NAVSIM camera entry must be a mapping: {camera_channel}")
    return camera


def _trajectory_values(
    future_ego: np.ndarray,
    *,
    action_horizon: int,
    action_dim: int,
    action_dt_s: float,
) -> np.ndarray:
    values = np.zeros((action_horizon, action_dim), dtype=np.float32)
    previous_speed = 0.0
    for index, pose in enumerate(future_ego[:action_horizon]):
        if index == 0:
            dx = float(pose[0])
            dy = float(pose[1])
        else:
            dx = float(future_ego[index, 0] - future_ego[index - 1, 0])
            dy = float(future_ego[index, 1] - future_ego[index - 1, 1])
        speed = math.hypot(dx, dy) / action_dt_s
        acceleration = (speed - previous_speed) / action_dt_s if index else 0.0
        previous_speed = speed
        row = np.asarray([pose[0], pose[1], pose[2], speed, acceleration, 1.0], dtype=np.float32)
        values[index, : min(action_dim, row.shape[0])] = row[:action_dim]
    return values


def _command_text(row: Mapping[str, Any]) -> str:
    command = np.asarray(row.get("driving_command", ()), dtype=np.float32)
    if command.ndim == 1 and command.size:
        return f"follow route command {int(np.argmax(command))}"
    return "follow the route"


def _map_context(row: Mapping[str, Any], future_ego: np.ndarray) -> MapContext:
    traffic_lights = {}
    for index, light in enumerate(row.get("traffic_lights", ()) or ()):
        if isinstance(light, tuple | list) and len(light) >= 2:
            traffic_lights[str(light[0])] = str(light[1])
        else:
            traffic_lights[f"light_{index}"] = str(light)
    return MapContext(
        route_polyline_xy=np.concatenate((np.zeros((1, 2), dtype=np.float32), future_ego[:, :2]), axis=0),
        traffic_light_states=traffic_lights,
        frame="ego",
    )


def _agents(row: Mapping[str, Any]) -> AgentState | None:
    anns = row.get("anns")
    if not isinstance(anns, Mapping):
        return None
    boxes = np.asarray(anns.get("gt_boxes", ()), dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[0] == 0 or boxes.shape[1] < 5:
        return None
    velocities_raw = np.asarray(anns.get("gt_velocity_3d", np.zeros((boxes.shape[0], 3))), dtype=np.float32)
    velocities = np.zeros((boxes.shape[0], 2), dtype=np.float32)
    if velocities_raw.ndim == 2 and velocities_raw.shape[0] == boxes.shape[0]:
        velocities[:, : min(2, velocities_raw.shape[1])] = velocities_raw[:, :2]
    classes_raw = anns.get("gt_names", ("unknown",) * boxes.shape[0])
    classes = tuple(str(item) for item in list(classes_raw)[: boxes.shape[0]])
    if len(classes) < boxes.shape[0]:
        classes = classes + ("unknown",) * (boxes.shape[0] - len(classes))
    track_raw = anns.get("track_tokens", ())
    track_ids = tuple(str(item) for item in list(track_raw)[: boxes.shape[0]])
    if len(track_ids) != boxes.shape[0]:
        track_ids = ()
    boxes_xy_yaw_lw = np.stack(
        (
            boxes[:, 0],
            boxes[:, 1],
            boxes[:, 6] if boxes.shape[1] > 6 else np.zeros((boxes.shape[0],), dtype=np.float32),
            boxes[:, 3] if boxes.shape[1] > 3 else np.ones((boxes.shape[0],), dtype=np.float32),
            boxes[:, 4] if boxes.shape[1] > 4 else np.ones((boxes.shape[0],), dtype=np.float32),
        ),
        axis=1,
    ).astype(np.float32)
    return AgentState(
        boxes_xy_yaw_lw=boxes_xy_yaw_lw,
        velocities_xy=velocities,
        classes=classes,
        track_ids=track_ids,
        frame="ego",
    )


def _window_from_log_row(
    rows: Sequence[Mapping[str, Any]],
    index: int,
    *,
    log_path: Path,
    sensor_root: Path,
    output_dir: Path,
    camera_channel: str,
    split: str,
    action_horizon: int,
    action_dim: int,
    action_dt_s: float,
    overwrite: bool,
) -> CanonicalDrivingWindow | None:
    if index + action_horizon >= len(rows):
        return None
    row = rows[index]
    future_rows = rows[index + 1 : index + 1 + action_horizon]
    current_pose = _pose_xy_yaw(row)
    future_world = np.stack([_pose_xy_yaw(future) for future in future_rows])
    future_ego = world_to_ego_poses(future_world, current_pose).astype(np.float32)

    camera = _select_camera(row, camera_channel)
    source_image = _resolve_sensor_path(sensor_root, camera.get("data_path"))
    sample_id = _safe_id(row.get("token", f"{log_path.stem}_{index}"))
    scene_id = _safe_id(row.get("scene_token") or row.get("scene_name") or log_path.stem)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    suffix = source_image.suffix or ".jpg"
    image_path = image_dir / f"{sample_id}_{camera_channel}{suffix}"
    if image_path.exists() and not overwrite:
        raise FileExistsError(f"NAVSIM image already exists: {image_path}")
    shutil.copyfile(source_image, image_path)

    dynamic_state = row.get("ego_dynamic_state")
    if dynamic_state is None:
        dynamic_state = ()
    velocity = float(dynamic_state[0]) if len(dynamic_state) >= 1 else 0.0
    yaw_rate = float(dynamic_state[1]) if len(dynamic_state) >= 2 else 0.0
    acceleration = (
        float(math.hypot(float(dynamic_state[2]), float(dynamic_state[3])))
        if len(dynamic_state) >= 4
        else 0.0
    )
    return CanonicalDrivingWindow(
        dataset="navsim",
        split=split,
        scene_id=scene_id,
        sample_id=sample_id,
        timestamp_ns=int(row.get("timestamp", 0)) * 1000,
        cameras=(
            CameraFrame(
                name=str(camera_channel).lower(),
                image_path=str(image_path.relative_to(output_dir)),
                timestamp_ns=int(row.get("timestamp", 0)) * 1000,
                intrinsics=np.asarray(camera.get("cam_intrinsic", np.eye(3)), dtype=np.float32),
                extrinsics=_extrinsics_from_camera(camera),
                metadata={"source_channel": camera_channel},
            ),
        ),
        ego=EgoState(
            pose_xy_yaw=current_pose,
            velocity_mps=velocity,
            acceleration_mps2=acceleration,
            yaw_rate_rps=yaw_rate,
            frame="world",
            timestamp_ns=int(row.get("timestamp", 0)) * 1000,
        ),
        target=TrajectoryTarget(
            values=_trajectory_values(
                future_ego,
                action_horizon=action_horizon,
                action_dim=action_dim,
                action_dt_s=action_dt_s,
            ),
            mask=np.ones((action_horizon,), dtype=np.bool_),
            frame="ego",
            dt_s=action_dt_s,
            dimensions=_target_dimensions(action_dim),
        ),
        navigation_text=_command_text(row),
        map_context=_map_context(row, future_ego),
        agents=_agents(row),
        world_targets={
            "occupancy_path": str(row.get("occ_gt_final_path", "")),
            "flow_path": str(row.get("flow_gt_final_path", "")),
        },
        metadata={
            "source_adapter": "navsim_trainval_log",
            "source_log": log_path.name,
            "frame_idx": int(row.get("frame_idx", index)),
            "log_name": str(row.get("log_name", log_path.stem)),
            "scene_name": str(row.get("scene_name", "")),
            "map_location": str(row.get("map_location", "")),
            "camera_channel": camera_channel,
        },
    )


def build_navsim_manifest(
    log_root: str | Path,
    sensor_root: str | Path,
    output_dir: str | Path,
    *,
    log_files: Sequence[str | Path] = (),
    split: str = "trainval",
    camera_channel: str = "CAM_F0",
    action_horizon: int = 6,
    action_dim: int = 6,
    action_dt_s: float = 0.5,
    limit: int = 4,
    overwrite: bool = False,
    skip_missing_sensors: bool = False,
) -> int:
    """Build a tiny canonical NAVSIM trainval manifest."""

    stats = build_navsim_manifest_with_stats(
        log_root,
        sensor_root,
        output_dir,
        log_files=log_files,
        split=split,
        camera_channel=camera_channel,
        action_horizon=action_horizon,
        action_dim=action_dim,
        action_dt_s=action_dt_s,
        limit=limit,
        overwrite=overwrite,
        skip_missing_sensors=skip_missing_sensors,
    )
    return stats.records


def build_navsim_manifest_with_stats(
    log_root: str | Path,
    sensor_root: str | Path,
    output_dir: str | Path,
    *,
    log_files: Sequence[str | Path] = (),
    split: str = "trainval",
    camera_channel: str = "CAM_F0",
    action_horizon: int = 6,
    action_dim: int = 6,
    action_dt_s: float = 0.5,
    limit: int = 4,
    overwrite: bool = False,
    skip_missing_sensors: bool = False,
) -> NavsimManifestBuildStats:
    """Build a canonical NAVSIM trainval manifest and return skip counters."""

    if action_horizon <= 0 or action_dim <= 0 or action_dt_s <= 0 or limit <= 0:
        raise ValueError("action_horizon, action_dim, action_dt_s, and limit must be positive")
    logs = [Path(path) for path in log_files] if log_files else sorted(Path(log_root).glob("*.pkl"))
    if not logs:
        raise FileNotFoundError(f"No NAVSIM log pickles found under {log_root}")

    output = Path(output_dir)
    window_dir = output / "windows"
    records: list[ManifestRecord] = []
    skipped_missing_sensors = 0
    for log_path in logs:
        rows = _load_log(log_path)
        for index in range(len(rows)):
            if len(records) >= limit:
                break
            try:
                window = _window_from_log_row(
                    rows,
                    index,
                    log_path=log_path,
                    sensor_root=Path(sensor_root),
                    output_dir=output,
                    camera_channel=camera_channel,
                    split=split,
                    action_horizon=action_horizon,
                    action_dim=action_dim,
                    action_dt_s=action_dt_s,
                    overwrite=overwrite,
                )
            except FileNotFoundError:
                if not skip_missing_sensors:
                    raise
                skipped_missing_sensors += 1
                continue
            if window is None:
                continue
            window_path = window_dir / f"{window.sample_id}.json"
            write_window(window, window_path, overwrite=overwrite)
            records.append(
                ManifestRecord(
                    sample_id=window.sample_id,
                    dataset=window.dataset,
                    split=window.split,
                    scene_id=window.scene_id,
                    timestamp_ns=window.timestamp_ns,
                    window_path=str(window_path.relative_to(output)),
                    sensor_paths={camera.name: camera.image_path or "" for camera in window.cameras},
                    metadata={"source_adapter": "navsim_trainval_log"},
                    action_horizon=window.action_horizon,
                    action_dim=window.action_dim,
                )
            )
        if len(records) >= limit:
            break
    record_count = write_manifest(records, output / "manifest.jsonl", overwrite=overwrite)
    return NavsimManifestBuildStats(
        records=record_count,
        skipped_missing_sensors=skipped_missing_sensors,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a StarVLA manifest from NAVSIM/OpenScene trainval logs.")
    parser.add_argument("--log-root", required=True)
    parser.add_argument("--sensor-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--log-file", action="append", default=[])
    parser.add_argument("--split", default="trainval")
    parser.add_argument("--camera-channel", default="CAM_F0")
    parser.add_argument("--action-horizon", type=int, default=6)
    parser.add_argument("--action-dim", type=int, default=6)
    parser.add_argument("--action-dt-s", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-missing-sensors",
        action="store_true",
        help="Skip rows whose camera image is absent; intended for sparse NAVSIM sensor-blob packages.",
    )
    args = parser.parse_args(argv)
    stats = build_navsim_manifest_with_stats(
        args.log_root,
        args.sensor_root,
        args.output_dir,
        log_files=tuple(args.log_file),
        split=args.split,
        camera_channel=args.camera_channel,
        action_horizon=args.action_horizon,
        action_dim=args.action_dim,
        action_dt_s=args.action_dt_s,
        limit=args.limit,
        overwrite=args.overwrite,
        skip_missing_sensors=args.skip_missing_sensors,
    )
    print(f"Wrote {stats.records} NAVSIM windows to {Path(args.output_dir) / 'manifest.jsonl'}")
    if stats.skipped_missing_sensors:
        print(f"Skipped {stats.skipped_missing_sensors} NAVSIM rows with missing sensor files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
