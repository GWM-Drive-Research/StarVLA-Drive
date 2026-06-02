"""Build StarVLA canonical manifests from raw nuScenes tables.

This tool is intentionally small and dependency-light. It reads official
nuScenes JSON tables directly, copies selected camera images into an output
directory, and writes relative-path `CanonicalDrivingWindow + manifest`
artifacts. It is suitable for DWC tiny real-data gates before larger py123d or
official-devkit conversion jobs are wired.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from starVLA.canonical import (
    AgentState,
    CameraFrame,
    CanonicalDrivingWindow,
    EgoState,
    FutureAgentTrajectory,
    TrajectoryTarget,
    write_manifest,
    write_window,
)
from starVLA.canonical.coordinates import world_to_ego_poses
from starVLA.canonical.manifest import ManifestRecord


def _load_table(version_root: Path, name: str) -> list[dict[str, Any]]:
    path = version_root / f"{name}.json"
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise ValueError(f"nuScenes table must be a list: {path}")
    return rows


def _load_optional_table(version_root: Path, name: str) -> list[dict[str, Any]]:
    path = version_root / f"{name}.json"
    if not path.exists():
        return []
    return _load_table(version_root, name)


def _yaw_from_quaternion(q: list[float]) -> float:
    w, x, y, z = [float(v) for v in q]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotation_matrix_from_quaternion(q: list[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.asarray(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float32,
    )


def _transform_matrix(translation: list[float], rotation: list[float]) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = _rotation_matrix_from_quaternion(rotation)
    matrix[:3, 3] = np.asarray(translation, dtype=np.float32)
    return matrix


def _pose_xy_yaw(ego_pose: dict[str, Any]) -> np.ndarray:
    translation = ego_pose["translation"]
    return np.asarray([translation[0], translation[1], _yaw_from_quaternion(ego_pose["rotation"])], dtype=np.float32)


def _camera_name(channel: str) -> str:
    return channel.lower()


def _target_dimensions(action_dim: int) -> tuple[str, ...]:
    base = ("x", "y", "yaw", "velocity", "acceleration", "valid")
    if action_dim <= len(base):
        return base[:action_dim]
    return base + tuple(f"extra_{idx}" for idx in range(action_dim - len(base)))


class NuScenesRawIndex:
    def __init__(self, data_root: str | Path, version: str) -> None:
        self.data_root = Path(data_root)
        self.version_root = self.data_root / version
        self.samples = _load_table(self.version_root, "sample")
        self.sample_by_token = {row["token"]: row for row in self.samples}
        scene_path = self.version_root / "scene.json"
        self.scene_by_token = (
            {row["token"]: row for row in _load_table(self.version_root, "scene")} if scene_path.exists() else {}
        )
        self.ego_pose_by_token = {row["token"]: row for row in _load_table(self.version_root, "ego_pose")}
        self.calib_by_token = {row["token"]: row for row in _load_table(self.version_root, "calibrated_sensor")}
        self.sensor_by_token = {row["token"]: row for row in _load_table(self.version_root, "sensor")}
        self.instance_by_token = {row["token"]: row for row in _load_optional_table(self.version_root, "instance")}
        self.category_by_token = {row["token"]: row for row in _load_optional_table(self.version_root, "category")}
        self.sample_data_by_sample: dict[str, list[dict[str, Any]]] = {}
        for row in _load_table(self.version_root, "sample_data"):
            self.sample_data_by_sample.setdefault(row["sample_token"], []).append(row)
        self.annotations_by_sample: dict[str, list[dict[str, Any]]] = {}
        for row in _load_optional_table(self.version_root, "sample_annotation"):
            self.annotations_by_sample.setdefault(row["sample_token"], []).append(row)

    def camera_data(self, sample_token: str, camera_channel: str) -> dict[str, Any] | None:
        for row in self.sample_data_by_sample.get(sample_token, []):
            calib = self.calib_by_token[row["calibrated_sensor_token"]]
            sensor = self.sensor_by_token[calib["sensor_token"]]
            if sensor["channel"] == camera_channel and row["is_key_frame"]:
                return row
        return None

    def future_poses(self, sample: dict[str, Any], camera_channel: str, horizon: int) -> list[np.ndarray]:
        return [
            _pose_xy_yaw(self.ego_pose_by_token[camera["ego_pose_token"]])
            for _, camera in self.future_samples_with_camera(sample, camera_channel, horizon)
        ]

    def future_samples_with_camera(
        self,
        sample: dict[str, Any],
        camera_channel: str,
        horizon: int,
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        samples: list[tuple[dict[str, Any], dict[str, Any]]] = []
        next_token = sample.get("next") or ""
        while next_token and len(samples) < horizon:
            future_sample = self.sample_by_token[next_token]
            camera = self.camera_data(future_sample["token"], camera_channel)
            if camera is not None:
                samples.append((future_sample, camera))
            next_token = future_sample.get("next") or ""
        return samples

    def annotations(self, sample_token: str) -> list[dict[str, Any]]:
        return self.annotations_by_sample.get(sample_token, [])

    @property
    def has_annotations(self) -> bool:
        return bool(self.annotations_by_sample)

    def category_name(self, annotation: dict[str, Any]) -> str:
        instance = self.instance_by_token.get(str(annotation.get("instance_token", "")), {})
        category = self.category_by_token.get(str(instance.get("category_token", "")), {})
        return str(category.get("name") or annotation.get("category_name") or "unknown")

    def scene_name(self, scene_token: str) -> str | None:
        scene = self.scene_by_token.get(scene_token)
        if scene is None:
            return None
        name = scene.get("name")
        return str(name) if name is not None else None


def _official_split_scene_names(split: str) -> set[str]:
    try:
        from nuscenes.utils.splits import create_splits_scenes
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Filtering official nuScenes train/val scene splits requires `nuscenes-devkit`. "
            "Install it or omit --filter-scene-split to build every sample in the version."
        ) from exc

    splits = create_splits_scenes()
    if split not in splits:
        raise ValueError(f"Unknown official nuScenes split `{split}`. Available splits: {sorted(splits)}")
    return set(str(name) for name in splits[split])


def _build_window(
    index: NuScenesRawIndex,
    sample: dict[str, Any],
    *,
    camera_channel: str,
    output_dir: Path,
    action_horizon: int,
    action_dim: int,
    split: str,
) -> CanonicalDrivingWindow | None:
    camera = index.camera_data(sample["token"], camera_channel)
    if camera is None:
        return None
    ego_pose = index.ego_pose_by_token[camera["ego_pose_token"]]
    current_pose = _pose_xy_yaw(ego_pose)
    future_poses = index.future_poses(sample, camera_channel, action_horizon)
    if not future_poses:
        return None
    future_samples = index.future_samples_with_camera(sample, camera_channel, action_horizon)

    source_image = index.data_root / camera["filename"]
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"{sample['token']}_{camera_channel}.jpg"
    shutil.copyfile(source_image, image_path)

    target = np.zeros((action_horizon, action_dim), dtype=np.float32)
    mask = np.zeros((action_horizon,), dtype=np.bool_)
    future_ego = world_to_ego_poses(np.stack(future_poses), current_pose)
    for idx, pose in enumerate(future_ego[:action_horizon]):
        row = np.asarray([pose[0], pose[1], pose[2], 0.0, 0.0, 1.0], dtype=np.float32)
        target[idx, : min(action_dim, row.shape[0])] = row[:action_dim]
        mask[idx] = True

    calib = index.calib_by_token[camera["calibrated_sensor_token"]]
    intrinsics = np.asarray(calib.get("camera_intrinsic") or np.eye(3), dtype=np.float32)
    extrinsics = _transform_matrix(calib["translation"], calib["rotation"])
    return CanonicalDrivingWindow(
        dataset="nuscenes",
        split=split,
        scene_id=str(sample["scene_token"]),
        sample_id=str(sample["token"]),
        timestamp_ns=int(sample["timestamp"]) * 1000,
        cameras=(
            CameraFrame(
                name=_camera_name(camera_channel),
                image_path=str(image_path.relative_to(output_dir)),
                timestamp_ns=int(camera["timestamp"]) * 1000,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
            ),
        ),
        ego=EgoState(
            pose_xy_yaw=current_pose,
            velocity_mps=0.0,
            frame="world",
            timestamp_ns=int(camera["timestamp"]) * 1000,
        ),
        target=TrajectoryTarget(
            values=target,
            mask=mask,
            frame="ego",
            dt_s=0.5,
            dimensions=_target_dimensions(action_dim),
        ),
        navigation_text="follow the route",
        agents=_current_agents(index, sample, current_pose),
        future_agents=_future_agents(index, future_samples, current_pose, action_horizon),
        metadata={"source_adapter": "nuscenes_raw", "camera_channel": camera_channel},
    )


def _annotation_box_xy_yaw_lw(annotation: dict[str, Any], ego_pose_xy_yaw: np.ndarray) -> np.ndarray:
    translation = annotation["translation"]
    size = annotation.get("size", [0.0, 0.0, 0.0])
    world_pose = np.asarray(
        [translation[0], translation[1], _yaw_from_quaternion(annotation["rotation"])],
        dtype=np.float32,
    )
    ego_pose = world_to_ego_poses(world_pose[None, :], ego_pose_xy_yaw)[0]
    width = float(size[0]) if len(size) > 0 else 0.0
    length = float(size[1]) if len(size) > 1 else width
    return np.asarray([ego_pose[0], ego_pose[1], ego_pose[2], length, width], dtype=np.float32)


def _current_agents(
    index: NuScenesRawIndex,
    sample: dict[str, Any],
    current_pose: np.ndarray,
) -> AgentState | None:
    if not index.has_annotations:
        return None
    annotations = index.annotations(str(sample["token"]))
    boxes = np.zeros((len(annotations), 5), dtype=np.float32)
    velocities = np.zeros((len(annotations), 2), dtype=np.float32)
    classes: list[str] = []
    track_ids: list[str] = []
    for idx, annotation in enumerate(annotations):
        boxes[idx] = _annotation_box_xy_yaw_lw(annotation, current_pose)
        classes.append(index.category_name(annotation))
        track_ids.append(str(annotation.get("instance_token", annotation.get("token", idx))))
    return AgentState(
        boxes_xy_yaw_lw=boxes,
        velocities_xy=velocities,
        classes=tuple(classes),
        track_ids=tuple(track_ids),
        frame="ego",
    )


def _future_agents(
    index: NuScenesRawIndex,
    future_samples: list[tuple[dict[str, Any], dict[str, Any]]],
    current_pose: np.ndarray,
    action_horizon: int,
) -> FutureAgentTrajectory | None:
    if not index.has_annotations:
        return None
    track_order: list[str] = []
    class_by_track: dict[str, str] = {}
    annotations_by_step: list[list[dict[str, Any]]] = []
    for sample, _ in future_samples[:action_horizon]:
        annotations = index.annotations(str(sample["token"]))
        annotations_by_step.append(annotations)
        for annotation in annotations:
            track_id = str(annotation.get("instance_token", annotation.get("token", "")))
            if track_id not in class_by_track:
                class_by_track[track_id] = index.category_name(annotation)
                track_order.append(track_id)
    boxes = np.zeros((action_horizon, len(track_order), 5), dtype=np.float32)
    velocities = np.zeros((action_horizon, len(track_order), 2), dtype=np.float32)
    mask = np.zeros((action_horizon, len(track_order)), dtype=np.bool_)
    track_index = {track_id: idx for idx, track_id in enumerate(track_order)}
    for step, annotations in enumerate(annotations_by_step):
        for annotation in annotations:
            track_id = str(annotation.get("instance_token", annotation.get("token", "")))
            agent_idx = track_index[track_id]
            boxes[step, agent_idx] = _annotation_box_xy_yaw_lw(annotation, current_pose)
            mask[step, agent_idx] = True
    return FutureAgentTrajectory(
        boxes_xy_yaw_lw=boxes,
        mask=mask,
        classes=tuple(class_by_track[track_id] for track_id in track_order),
        track_ids=tuple(track_order),
        velocities_xy=velocities,
        frame="ego",
        dt_s=0.5,
    )


def build_nuscenes_manifest(
    data_root: str | Path,
    output_dir: str | Path,
    *,
    version: str = "v1.0-mini",
    split: str = "mini_train",
    camera_channel: str = "CAM_FRONT",
    action_horizon: int = 6,
    action_dim: int = 6,
    limit: int = 4,
    filter_scene_split: bool = False,
    overwrite: bool = False,
) -> int:
    if action_horizon <= 0 or action_dim <= 0 or limit <= 0:
        raise ValueError("action_horizon, action_dim, and limit must be positive")
    index = NuScenesRawIndex(data_root, version)
    output = Path(output_dir)
    window_dir = output / "windows"
    records: list[ManifestRecord] = []
    split_scene_names = _official_split_scene_names(split) if filter_scene_split else None
    for sample in index.samples:
        if len(records) >= limit:
            break
        if split_scene_names is not None and index.scene_name(str(sample["scene_token"])) not in split_scene_names:
            continue
        window = _build_window(
            index,
            sample,
            camera_channel=camera_channel,
            output_dir=output,
            action_horizon=action_horizon,
            action_dim=action_dim,
            split=split,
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
                metadata={"source_adapter": "nuscenes_raw"},
                action_horizon=window.action_horizon,
                action_dim=window.action_dim,
            )
        )
    return write_manifest(records, output / "manifest.jsonl", overwrite=overwrite)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a StarVLA manifest from raw nuScenes tables.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--split", default="mini_train")
    parser.add_argument("--camera-channel", default="CAM_FRONT")
    parser.add_argument("--action-horizon", type=int, default=6)
    parser.add_argument("--action-dim", type=int, default=6)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument(
        "--filter-scene-split",
        action="store_true",
        help="Filter samples by the official nuScenes scene split from nuscenes-devkit.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    count = build_nuscenes_manifest(
        args.data_root,
        args.output_dir,
        version=args.version,
        split=args.split,
        camera_channel=args.camera_channel,
        action_horizon=args.action_horizon,
        action_dim=args.action_dim,
        limit=args.limit,
        filter_scene_split=args.filter_scene_split,
        overwrite=args.overwrite,
    )
    print(f"Wrote {count} nuScenes windows to {Path(args.output_dir) / 'manifest.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
