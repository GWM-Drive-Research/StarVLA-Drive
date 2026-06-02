"""Build StarVLA canonical manifests from nuPlan converted pickle samples.

This builder targets the lightweight converted nuPlan format commonly used in
planning datasets: a pickle list where each row contains camera metadata,
`gt_ego_fut_trajs`, and `gt_ego_fut_masks`. It is intentionally dependency-light
and does not require nuplan-devkit or py123d.
"""

from __future__ import annotations

import argparse
import math
import pickle
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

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

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_DATA_PREFIXES = (
    "data/nuplan/dataset/",
    "./data/nuplan/dataset/",
)


def _safe_id(value: object) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(value).strip()).strip("_")
    return cleaned or "unknown"


def _target_dimensions(action_dim: int) -> tuple[str, ...]:
    base = ("x", "y", "yaw", "velocity", "acceleration", "valid")
    if action_dim <= len(base):
        return base[:action_dim]
    return base + tuple(f"extra_{idx}" for idx in range(action_dim - len(base)))


def _heading_from_xy(points_xy: np.ndarray, index: int) -> float:
    if points_xy.shape[0] == 1:
        return 0.0
    if index == 0:
        dx = float(points_xy[0, 0])
        dy = float(points_xy[0, 1])
    else:
        dx = float(points_xy[index, 0] - points_xy[index - 1, 0])
        dy = float(points_xy[index, 1] - points_xy[index - 1, 1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    return math.atan2(dy, dx)


def _trajectory_values(
    points_xy: np.ndarray,
    *,
    action_horizon: int,
    action_dim: int,
    action_dt_s: float,
) -> np.ndarray:
    values = np.zeros((action_horizon, action_dim), dtype=np.float32)
    steps = min(action_horizon, points_xy.shape[0])
    previous_speed = 0.0
    for index in range(steps):
        if index == 0:
            dx = float(points_xy[index, 0])
            dy = float(points_xy[index, 1])
        else:
            dx = float(points_xy[index, 0] - points_xy[index - 1, 0])
            dy = float(points_xy[index, 1] - points_xy[index - 1, 1])
        speed = math.hypot(dx, dy) / action_dt_s
        acceleration = (speed - previous_speed) / action_dt_s if index else 0.0
        previous_speed = speed
        row = np.asarray(
            [
                float(points_xy[index, 0]),
                float(points_xy[index, 1]),
                _heading_from_xy(points_xy, index),
                speed,
                acceleration,
                1.0,
            ],
            dtype=np.float32,
        )
        values[index, : min(action_dim, row.shape[0])] = row[:action_dim]
    return values


def _history_xy_yaw(history_xy: Any) -> np.ndarray | None:
    points = np.asarray(history_xy, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 2:
        return None
    history = np.zeros((points.shape[0], 3), dtype=np.float32)
    history[:, :2] = points[:, :2]
    for index in range(points.shape[0]):
        history[index, 2] = _heading_from_xy(points[:, :2], index)
    return history


def _yaw_from_quaternion(rotation: Sequence[float] | None) -> float:
    if rotation is None or len(rotation) != 4:
        return 0.0
    w, x, y, z = [float(value) for value in rotation]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotation_matrix_from_quaternion(rotation: Sequence[float] | None) -> np.ndarray:
    if rotation is None or len(rotation) != 4:
        return np.eye(3, dtype=np.float32)
    w, x, y, z = [float(value) for value in rotation]
    return np.asarray(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float32,
    )


def _transform_matrix(translation: Sequence[float] | None, rotation: Sequence[float] | None) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = _rotation_matrix_from_quaternion(rotation)
    if translation is not None:
        matrix[:3, 3] = np.asarray(translation[:3], dtype=np.float32)
    return matrix


def _load_pickle(path: Path) -> list[Mapping[str, Any]]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, list):
        raise DrivingSchemaError(f"nuPlan converted pickle must contain a list: {path}")
    rows: list[Mapping[str, Any]] = []
    for index, row in enumerate(payload):
        if not isinstance(row, Mapping):
            raise DrivingSchemaError(f"nuPlan row {index} must be a mapping: {path}")
        rows.append(row)
    return rows


def _find_converted_pickles(data_root: Path) -> list[Path]:
    candidates = sorted((data_root / "converted_data").glob("*.pkl"))
    if candidates:
        return candidates
    return sorted((data_root / "annotations").glob("*_infos.pkl"))


def _resolve_data_path(data_root: Path, raw_path: object) -> Path:
    raw = str(raw_path)
    stripped = raw[2:] if raw.startswith("./") else raw
    candidates = [Path(raw), data_root / stripped]
    for prefix in _DATA_PREFIXES:
        if raw.startswith(prefix):
            candidates.append(data_root / "nuplan_data" / raw[len(prefix) :])
        if stripped.startswith(prefix):
            candidates.append(data_root / "nuplan_data" / stripped[len(prefix) :])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"nuPlan sensor path not found for {raw_path!r} under {data_root}")


def _select_camera(row: Mapping[str, Any], camera_channel: str) -> Mapping[str, Any]:
    cameras = row.get("cams")
    if not isinstance(cameras, Mapping) or not cameras:
        raise DrivingSchemaError("nuPlan row missing cams mapping")
    camera = cameras.get(camera_channel)
    if camera is None:
        camera = next(iter(cameras.values()))
    if not isinstance(camera, Mapping):
        raise DrivingSchemaError(f"nuPlan camera entry must be a mapping: {camera_channel}")
    return camera


def _future_mask(row: Mapping[str, Any], *, action_horizon: int) -> np.ndarray:
    raw_mask = np.asarray(row.get("gt_ego_fut_masks"), dtype=np.bool_)
    mask = np.zeros((action_horizon,), dtype=np.bool_)
    if raw_mask.ndim == 1:
        mask[: min(action_horizon, raw_mask.shape[0])] = raw_mask[:action_horizon]
    return mask


def _command_text(row: Mapping[str, Any]) -> str:
    command = np.asarray(row.get("gt_ego_fut_cmd", ()), dtype=np.float32)
    if command.ndim == 1 and command.size:
        return f"follow route command {int(np.argmax(command))}"
    return "follow the route"


def _record_agent_count(row: Mapping[str, Any]) -> int:
    boxes = np.asarray(row.get("gt_boxes", ()))
    return int(boxes.shape[0]) if boxes.ndim >= 1 else 0


def _build_window(
    row: Mapping[str, Any],
    *,
    data_root: Path,
    output_dir: Path,
    source_pickle: Path,
    camera_channel: str,
    split: str,
    action_horizon: int,
    action_dim: int,
    action_dt_s: float,
    overwrite: bool,
) -> CanonicalDrivingWindow | None:
    if not bool(row.get("fut_valid_flag", True)):
        return None
    future_xy = np.asarray(row.get("gt_ego_fut_trajs"), dtype=np.float32)
    if future_xy.ndim != 2 or future_xy.shape[0] == 0 or future_xy.shape[1] < 2:
        return None
    mask = _future_mask(row, action_horizon=action_horizon)
    if not bool(mask.any()):
        return None

    camera = _select_camera(row, camera_channel)
    source_image = _resolve_data_path(data_root, camera.get("data_path"))
    sample_id = _safe_id(row.get("token", f"frame_{row.get('frame_idx', 0)}"))
    scene_id = _safe_id(row.get("scene_token") or row.get("scene_file") or source_pickle.stem)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    suffix = source_image.suffix or ".jpg"
    image_path = image_dir / f"{sample_id}_{camera_channel}{suffix}"
    if image_path.exists() and not overwrite:
        raise FileExistsError(f"nuPlan image already exists: {image_path}")
    shutil.copyfile(source_image, image_path)

    pose_translation = row.get("ego2global_translation")
    if pose_translation is None:
        pose_translation = (0.0, 0.0, 0.0)
    pose_rotation = row.get("ego2global_rotation")
    pose = np.asarray(
        [float(pose_translation[0]), float(pose_translation[1]), _yaw_from_quaternion(pose_rotation)],
        dtype=np.float32,
    )
    lcf_feat = np.asarray(row.get("gt_ego_lcf_feat", ()), dtype=np.float32)
    velocity = float(np.linalg.norm(lcf_feat[:2])) if lcf_feat.shape[0] >= 2 else 0.0
    acceleration = float(np.linalg.norm(lcf_feat[3:5])) if lcf_feat.shape[0] >= 5 else 0.0

    target_values = _trajectory_values(
        future_xy[:, :2],
        action_horizon=action_horizon,
        action_dim=action_dim,
        action_dt_s=action_dt_s,
    )
    camera_name = str(camera.get("type") or camera_channel).lower()
    return CanonicalDrivingWindow(
        dataset="nuplan",
        split=split,
        scene_id=scene_id,
        sample_id=sample_id,
        timestamp_ns=int(row.get("timestamp", 0)) * 1000,
        cameras=(
            CameraFrame(
                name=camera_name,
                image_path=str(image_path.relative_to(output_dir)),
                timestamp_ns=int(row.get("timestamp", 0)) * 1000,
                intrinsics=np.asarray(camera.get("cam_intrinsic", np.eye(3)), dtype=np.float32),
                extrinsics=_transform_matrix(camera.get("sensor2ego_translation"), camera.get("sensor2ego_rotation")),
                metadata={"source_channel": camera_channel},
            ),
        ),
        ego=EgoState(
            pose_xy_yaw=pose,
            velocity_mps=velocity,
            acceleration_mps2=acceleration,
            frame="world",
            timestamp_ns=int(row.get("timestamp", 0)) * 1000,
        ),
        target=TrajectoryTarget(
            values=target_values,
            mask=mask,
            frame="ego",
            dt_s=action_dt_s,
            dimensions=_target_dimensions(action_dim),
        ),
        navigation_text=_command_text(row),
        ego_history_xy_yaw=_history_xy_yaw(row.get("gt_ego_his_trajs")),
        map_context=MapContext(
            route_polyline_xy=np.concatenate((np.zeros((1, 2), dtype=np.float32), future_xy[:, :2]), axis=0),
            traffic_light_states={"state": ",".join(sorted(str(item) for item in row.get("traffic_light", ())))},
            frame="ego",
        ),
        metadata={
            "source_adapter": "nuplan_converted_pickle",
            "source_pickle": source_pickle.name,
            "frame_idx": int(row.get("frame_idx", -1)),
            "scene_file": str(row.get("scene_file", "")),
            "map_location": str(row.get("map_location", "")),
            "camera_channel": camera_channel,
            "agent_count": _record_agent_count(row),
        },
    )


def _iter_rows(converted_pickles: Iterable[Path]) -> Iterable[tuple[Path, Mapping[str, Any]]]:
    for converted_pickle in converted_pickles:
        for row in _load_pickle(converted_pickle):
            yield converted_pickle, row


def build_nuplan_manifest(
    data_root: str | Path,
    output_dir: str | Path,
    *,
    converted_pickle: str | Path | None = None,
    split: str = "mini_train",
    camera_channel: str = "CAM_F0",
    action_horizon: int = 6,
    action_dim: int = 6,
    action_dt_s: float = 0.5,
    limit: int = 4,
    overwrite: bool = False,
) -> int:
    """Build a tiny canonical nuPlan manifest from converted planning rows."""

    if action_horizon <= 0 or action_dim <= 0 or action_dt_s <= 0 or limit <= 0:
        raise ValueError("action_horizon, action_dim, action_dt_s, and limit must be positive")
    root = Path(data_root)
    output = Path(output_dir)
    converted_pickles = [Path(converted_pickle)] if converted_pickle is not None else _find_converted_pickles(root)
    if not converted_pickles:
        raise FileNotFoundError(f"No nuPlan converted pickle found under {root}")

    window_dir = output / "windows"
    records: list[ManifestRecord] = []
    for source_pickle, row in _iter_rows(converted_pickles):
        if len(records) >= limit:
            break
        window = _build_window(
            row,
            data_root=root,
            output_dir=output,
            source_pickle=source_pickle,
            camera_channel=camera_channel,
            split=split,
            action_horizon=action_horizon,
            action_dim=action_dim,
            action_dt_s=action_dt_s,
            overwrite=overwrite,
        )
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
                metadata={"source_adapter": "nuplan_converted_pickle"},
                action_horizon=window.action_horizon,
                action_dim=window.action_dim,
            )
        )
    return write_manifest(records, output / "manifest.jsonl", overwrite=overwrite)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a StarVLA manifest from nuPlan converted pickle rows.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--converted-pickle")
    parser.add_argument("--split", default="mini_train")
    parser.add_argument("--camera-channel", default="CAM_F0")
    parser.add_argument("--action-horizon", type=int, default=6)
    parser.add_argument("--action-dim", type=int, default=6)
    parser.add_argument("--action-dt-s", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    count = build_nuplan_manifest(
        args.data_root,
        args.output_dir,
        converted_pickle=args.converted_pickle,
        split=args.split,
        camera_channel=args.camera_channel,
        action_horizon=args.action_horizon,
        action_dim=args.action_dim,
        action_dt_s=args.action_dt_s,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(f"Wrote {count} nuPlan windows to {Path(args.output_dir) / 'manifest.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
