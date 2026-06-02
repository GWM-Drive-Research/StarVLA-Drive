"""py123d export adapter for StarVLA-Drive manifests.

py123d is treated as an upstream data access/conversion layer. This module
does not import py123d directly; it accepts rows exported by py123d or by a
thin environment-local reader and converts them into public StarVLA manifest
records. Keeping this boundary small prevents private DWC paths and py123d
runtime details from leaking into training code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

import numpy as np
from PIL import Image

from starVLA.canonical import (
    CameraFrame,
    CanonicalDrivingWindow,
    EgoState,
    ManifestRecord,
    TrajectoryTarget,
    write_manifest,
    write_window,
)
from starVLA.canonical.coordinates import world_to_ego_poses
from starVLA.canonical.schema import DrivingSchemaError


@dataclass(frozen=True)
class Py123DManifestConfig:
    """Column mapping for py123d-exported rows."""

    dataset: str
    split: str
    sample_id_column: str = "sample_id"
    scene_id_column: str = "scene_id"
    timestamp_ns_column: str = "timestamp_ns"
    window_path_column: str | None = None
    camera_path_columns: Mapping[str, str] = field(default_factory=dict)
    metadata_columns: tuple[str, ...] = ()
    action_horizon: int | None = None
    action_dim: int | None = None
    path_prefix: str | None = None

    def __post_init__(self) -> None:
        if not self.dataset.strip():
            raise DrivingSchemaError("dataset must be a non-empty string")
        if not self.split.strip():
            raise DrivingSchemaError("split must be a non-empty string")
        if self.action_horizon is not None and self.action_horizon <= 0:
            raise DrivingSchemaError("action_horizon must be positive when present")
        if self.action_dim is not None and self.action_dim <= 0:
            raise DrivingSchemaError("action_dim must be positive when present")
        object.__setattr__(self, "camera_path_columns", dict(self.camera_path_columns))
        object.__setattr__(self, "metadata_columns", tuple(self.metadata_columns))


@dataclass(frozen=True)
class Py123DWindowConfig:
    """Window export settings for py123d `SceneAPI`-like objects."""

    dataset: str | None = None
    split: str | None = None
    camera_ids: tuple[Any, ...] | None = None
    action_horizon: int = 16
    action_dim: int = 6
    action_dt_s: float | None = None
    navigation_text: str = ""
    image_format: str = "png"
    camera_scale: int | None = None

    def __post_init__(self) -> None:
        if self.dataset is not None and not self.dataset.strip():
            raise DrivingSchemaError("dataset must be a non-empty string when provided")
        if self.split is not None and not self.split.strip():
            raise DrivingSchemaError("split must be a non-empty string when provided")
        if self.action_horizon <= 0:
            raise DrivingSchemaError("action_horizon must be positive")
        if self.action_dim <= 0:
            raise DrivingSchemaError("action_dim must be positive")
        if self.action_dt_s is not None and self.action_dt_s <= 0:
            raise DrivingSchemaError("action_dt_s must be positive when provided")
        if not self.image_format.strip():
            raise DrivingSchemaError("image_format must be a non-empty string")
        object.__setattr__(self, "camera_ids", tuple(self.camera_ids) if self.camera_ids is not None else None)


def _require_column(row: Mapping[str, Any], column: str) -> Any:
    if column not in row:
        raise DrivingSchemaError(f"py123d row missing required column: {column}")
    value = row[column]
    if value is None:
        raise DrivingSchemaError(f"py123d row column is null: {column}")
    return value


def _format_path(value: Any, path_prefix: str | None) -> str:
    path = str(value)
    if not path_prefix or not path or Path(path).is_absolute():
        return path
    return str(Path(path_prefix) / path)


def _safe_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return getattr(obj, name, default)


def _first_attr(obj: Any, names: tuple[str, ...]) -> Any:
    for name in names:
        value = _safe_attr(obj, name)
        if value is not None:
            return value
    return None


def _timestamp_ns(timestamp: Any) -> int:
    if timestamp is None:
        return 0
    if _safe_attr(timestamp, "time_ns") is not None:
        return int(timestamp.time_ns)
    if _safe_attr(timestamp, "time_us") is not None:
        return int(timestamp.time_us) * 1000
    if isinstance(timestamp, int | float):
        return int(timestamp)
    raise DrivingSchemaError(f"Unsupported timestamp object: {type(timestamp).__name__}")


def _scene_metadata(scene: Any) -> Any:
    if hasattr(scene, "get_scene_metadata"):
        try:
            metadata = scene.get_scene_metadata()
            if metadata is not None:
                return metadata
        except Exception:
            return None
    return None


def _log_metadata(scene: Any) -> Any:
    if hasattr(scene, "get_log_metadata"):
        try:
            metadata = scene.get_log_metadata()
            if metadata is not None:
                return metadata
        except Exception:
            return None
    return None


def _scene_field(scene: Any, name: str, default: str = "") -> str:
    value = _safe_attr(scene, name)
    return str(value) if value is not None and str(value) else default


def _dataset_split(scene: Any, config: Py123DWindowConfig) -> tuple[str, str]:
    scene_meta = _scene_metadata(scene)
    log_meta = _log_metadata(scene)
    dataset = config.dataset or _safe_attr(scene_meta, "dataset") or _safe_attr(log_meta, "dataset")
    split = config.split or _safe_attr(scene_meta, "split") or _safe_attr(log_meta, "split")
    return (
        str(dataset or _scene_field(scene, "dataset", "py123d")),
        str(split or _scene_field(scene, "split", "unknown")),
    )


def _scene_ids(scene: Any) -> tuple[str, str]:
    scene_meta = _scene_metadata(scene)
    log_meta = _log_metadata(scene)
    scene_id = (
        _safe_attr(log_meta, "log_name")
        or _safe_attr(scene, "log_name")
        or _safe_attr(scene, "scene_id")
        or _safe_attr(scene_meta, "initial_uuid")
        or "scene"
    )
    sample_id = (
        _safe_attr(scene, "scene_uuid")
        or _safe_attr(scene, "sample_id")
        or _safe_attr(scene_meta, "initial_uuid")
        or f"{scene_id}_000000"
    )
    return str(scene_id), str(sample_id)


def _pose_xy_yaw_from_pose(pose: Any) -> np.ndarray:
    pose_se2 = _safe_attr(pose, "pose_se2", pose)
    if all(_safe_attr(pose_se2, attr) is not None for attr in ("x", "y", "yaw")):
        return np.asarray([pose_se2.x, pose_se2.y, pose_se2.yaw], dtype=np.float32)
    if _safe_attr(pose, "transformation_matrix") is not None:
        matrix = np.asarray(pose.transformation_matrix, dtype=np.float32)
        if matrix.shape == (4, 4):
            return np.asarray([matrix[0, 3], matrix[1, 3], np.arctan2(matrix[1, 0], matrix[0, 0])], dtype=np.float32)
        if matrix.shape == (3, 3):
            return np.asarray([matrix[0, 2], matrix[1, 2], np.arctan2(matrix[1, 0], matrix[0, 0])], dtype=np.float32)
    if _safe_attr(pose_se2, "array") is not None:
        array = np.asarray(pose_se2.array, dtype=np.float32)
        if array.shape[0] >= 3:
            return array[:3].astype(np.float32)
    raise DrivingSchemaError(f"Could not extract xy-yaw pose from {type(pose).__name__}")


def _pose_xy_yaw_from_ego(ego_state: Any) -> np.ndarray:
    ego_state_se2 = _safe_attr(ego_state, "ego_state_se2")
    pose = (
        _safe_attr(ego_state_se2, "imu_se2")
        or _safe_attr(ego_state, "imu_se2")
        or _safe_attr(ego_state, "rear_axle_se2")
        or _safe_attr(ego_state, "center_se2")
        or _safe_attr(ego_state, "imu_se3")
        or _safe_attr(ego_state, "rear_axle_se3")
        or _safe_attr(ego_state, "center_se3")
    )
    if pose is None:
        raise DrivingSchemaError("py123d ego state does not expose an IMU/rear-axle/center pose")
    return _pose_xy_yaw_from_pose(pose)


def _dynamic_state(ego_state: Any) -> Any:
    ego_state_se2 = _safe_attr(ego_state, "ego_state_se2")
    return (
        _safe_attr(ego_state_se2, "dynamic_state_se2")
        or _safe_attr(ego_state, "dynamic_state_se2")
        or _safe_attr(ego_state, "dynamic_state_se3")
    )


def _vector_norm(value: Any) -> float:
    if value is None:
        return 0.0
    array = np.asarray(_safe_attr(value, "array", value), dtype=np.float32)
    if array.ndim == 0:
        return float(array)
    return float(np.linalg.norm(array[:2]))


def _ego_kinematics(ego_state: Any) -> tuple[float, float, float]:
    dynamic_state = _dynamic_state(ego_state)
    velocity = _vector_norm(_first_attr(dynamic_state, ("velocity_2d", "velocity_3d")))
    acceleration = _vector_norm(_first_attr(dynamic_state, ("acceleration_2d", "acceleration_3d")))
    angular_velocity = _first_attr(dynamic_state, ("angular_velocity",))
    if _safe_attr(angular_velocity, "array") is not None:
        angular_array = np.asarray(angular_velocity.array, dtype=np.float32)
        yaw_rate = float(angular_array[-1])
    elif angular_velocity is not None:
        angular_array = np.asarray(angular_velocity, dtype=np.float32)
        yaw_rate = float(angular_array.item() if angular_array.ndim == 0 else angular_array.reshape(-1)[-1])
    else:
        yaw_rate = 0.0
    return velocity, acceleration, yaw_rate


def _get_ego_state(scene: Any, iteration: int) -> Any:
    ego_state = scene.get_ego_state_se3_at_iteration(iteration)
    if ego_state is None:
        raise DrivingSchemaError(f"py123d scene missing ego state at iteration {iteration}")
    return ego_state


def _camera_ids(scene: Any, config: Py123DWindowConfig) -> tuple[Any, ...]:
    if config.camera_ids is not None:
        return config.camera_ids
    if _safe_attr(scene, "available_camera_ids") is not None:
        return tuple(scene.available_camera_ids)
    if hasattr(scene, "get_camera_metadatas"):
        metadatas = scene.get_camera_metadatas()
        return tuple(metadatas.keys())
    raise DrivingSchemaError("camera_ids must be provided when the scene does not expose camera metadata")


def _matrix_from_pose(pose: Any, expected_shape: tuple[int, int]) -> np.ndarray | None:
    if pose is None or _safe_attr(pose, "transformation_matrix") is None:
        return None
    matrix = np.asarray(pose.transformation_matrix, dtype=np.float32)
    if matrix.shape != expected_shape:
        return None
    return matrix


def _intrinsics_from_metadata(metadata: Any) -> np.ndarray | None:
    intrinsics = _safe_attr(metadata, "intrinsics")
    matrix = _safe_attr(intrinsics, "camera_matrix")
    if matrix is None:
        return None
    array = np.asarray(matrix, dtype=np.float32)
    return array if array.shape == (3, 3) else None


def _camera_name(camera_id: Any, camera: Any) -> str:
    metadata = _safe_attr(camera, "metadata")
    name = _safe_attr(metadata, "camera_name")
    if name is not None:
        return str(name)
    if hasattr(camera_id, "name"):
        return str(camera_id.name).lower()
    return str(camera_id)


def _camera_frame(camera_id: Any, camera: Any) -> CameraFrame:
    metadata = _safe_attr(camera, "metadata")
    image = np.asarray(camera.image, dtype=np.uint8)
    intrinsics = _intrinsics_from_metadata(metadata)
    extrinsics = _matrix_from_pose(_safe_attr(camera, "camera_to_global_se3"), (4, 4))
    if extrinsics is None:
        extrinsics = _matrix_from_pose(_safe_attr(metadata, "camera_to_imu_se3"), (4, 4))
    return CameraFrame(
        name=_camera_name(camera_id, camera),
        image=image,
        timestamp_ns=_timestamp_ns(_safe_attr(camera, "timestamp")),
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        metadata={"py123d_camera_id": str(camera_id)},
    )


def _target_dimensions(action_dim: int) -> tuple[str, ...]:
    base = ("x", "y", "yaw", "velocity", "acceleration", "valid")
    if action_dim <= len(base):
        return base[:action_dim]
    return base + tuple(f"extra_{idx}" for idx in range(action_dim - len(base)))


def _future_target(scene: Any, ego_pose: np.ndarray, config: Py123DWindowConfig) -> TrajectoryTarget:
    values = np.zeros((config.action_horizon, config.action_dim), dtype=np.float32)
    mask = np.zeros((config.action_horizon,), dtype=np.bool_)

    for horizon_idx in range(config.action_horizon):
        iteration = horizon_idx + 1
        try:
            future_ego = _get_ego_state(scene, iteration)
        except DrivingSchemaError:
            continue
        future_pose = _pose_xy_yaw_from_ego(future_ego)
        ego_future_pose = world_to_ego_poses(future_pose[None, :], ego_pose)[0]
        velocity, acceleration, _ = _ego_kinematics(future_ego)
        row = np.asarray([ego_future_pose[0], ego_future_pose[1], ego_future_pose[2], velocity, acceleration, 1.0])
        values[horizon_idx, : min(config.action_dim, row.shape[0])] = row[: config.action_dim]
        mask[horizon_idx] = True

    return TrajectoryTarget(
        values=values,
        mask=mask,
        frame="ego",
        dt_s=config.action_dt_s or _infer_action_dt_s(scene),
        dimensions=_target_dimensions(config.action_dim),
    )


def _infer_action_dt_s(scene: Any) -> float:
    scene_meta = _scene_metadata(scene)
    duration = _safe_attr(scene_meta, "iteration_duration_s")
    if duration is not None and float(duration) > 0:
        return float(duration)
    try:
        t0 = _timestamp_ns(scene.get_timestamp_at_iteration(0))
        t1 = _timestamp_ns(scene.get_timestamp_at_iteration(1))
        if t1 > t0:
            return float((t1 - t0) / 1_000_000_000)
    except Exception:
        pass
    return 0.5


def build_window_from_py123d_scene(scene: Any, config: Py123DWindowConfig) -> CanonicalDrivingWindow:
    """Convert one py123d `SceneAPI`-like scene into a canonical driving window."""
    dataset, split = _dataset_split(scene, config)
    scene_id, sample_id = _scene_ids(scene)
    timestamp_ns = _timestamp_ns(scene.get_timestamp_at_iteration(0))
    ego_state = _get_ego_state(scene, 0)
    ego_pose = _pose_xy_yaw_from_ego(ego_state)
    velocity, acceleration, yaw_rate = _ego_kinematics(ego_state)

    cameras: list[CameraFrame] = []
    for camera_id in _camera_ids(scene, config):
        camera = scene.get_camera_at_iteration(0, camera_id, scale=config.camera_scale)
        if camera is None:
            raise DrivingSchemaError(f"py123d scene missing camera {camera_id} at iteration 0")
        cameras.append(_camera_frame(camera_id, camera))

    return CanonicalDrivingWindow(
        dataset=dataset,
        split=split,
        scene_id=scene_id,
        sample_id=sample_id,
        timestamp_ns=timestamp_ns,
        cameras=tuple(cameras),
        ego=EgoState(
            pose_xy_yaw=ego_pose,
            velocity_mps=velocity,
            acceleration_mps2=acceleration,
            yaw_rate_rps=yaw_rate,
            frame="world",
            timestamp_ns=timestamp_ns,
        ),
        target=_future_target(scene, ego_pose, config),
        navigation_text=config.navigation_text,
        metadata={"source_adapter": "py123d"},
    )


def _window_with_image_paths(
    window: CanonicalDrivingWindow,
    output_dir: Path,
    image_dir: Path,
    image_format: str,
) -> CanonicalDrivingWindow:
    image_dir.mkdir(parents=True, exist_ok=True)
    cameras: list[CameraFrame] = []
    for camera in window.cameras:
        image_name = f"{window.sample_id}_{camera.name}.{image_format}"
        image_path = image_dir / image_name
        if camera.image is not None:
            Image.fromarray(np.asarray(camera.image, dtype=np.uint8), mode="RGB").save(image_path)
        elif camera.image_path is not None:
            source_path = Path(camera.image_path)
            if not source_path.is_absolute():
                source_path = output_dir / source_path
            if not source_path.exists():
                raise FileNotFoundError(f"Camera image not found for {camera.name}: {source_path}")
            Image.open(source_path).convert("RGB").save(image_path)
        else:
            raise DrivingSchemaError(f"camera {camera.name} has no image data")

        cameras.append(
            CameraFrame(
                name=camera.name,
                image_path=str(image_path.relative_to(output_dir)),
                timestamp_ns=camera.timestamp_ns,
                intrinsics=camera.intrinsics,
                extrinsics=camera.extrinsics,
                metadata=camera.metadata,
            )
        )

    return CanonicalDrivingWindow(
        dataset=window.dataset,
        split=window.split,
        scene_id=window.scene_id,
        sample_id=window.sample_id,
        timestamp_ns=window.timestamp_ns,
        cameras=tuple(cameras),
        ego=window.ego,
        target=window.target,
        navigation_text=window.navigation_text,
        ego_history_xy_yaw=window.ego_history_xy_yaw,
        map_context=window.map_context,
        agents=window.agents,
        world_targets=window.world_targets,
        metadata=window.metadata,
    )


def write_manifest_from_py123d_scenes(
    scenes: Iterable[Any],
    output_dir: str | Path,
    config: Py123DWindowConfig,
    *,
    limit: int | None = None,
    overwrite: bool = False,
) -> int:
    """Export py123d scenes into window JSON files plus a StarVLA manifest."""
    root = Path(output_dir)
    window_dir = root / "windows"
    image_dir = root / "images"
    records: list[ManifestRecord] = []

    for idx, scene in enumerate(scenes):
        if limit is not None and idx >= limit:
            break
        window = build_window_from_py123d_scene(scene, config)
        persisted_window = _window_with_image_paths(window, root, image_dir, config.image_format)
        window_path = window_dir / f"{persisted_window.sample_id}.json"
        write_window(persisted_window, window_path, overwrite=overwrite)
        records.append(
            ManifestRecord(
                sample_id=persisted_window.sample_id,
                dataset=persisted_window.dataset,
                split=persisted_window.split,
                scene_id=persisted_window.scene_id,
                timestamp_ns=persisted_window.timestamp_ns,
                window_path=str(window_path.relative_to(root)),
                sensor_paths={camera.name: camera.image_path or "" for camera in persisted_window.cameras},
                metadata={"source_adapter": "py123d"},
                action_horizon=persisted_window.action_horizon,
                action_dim=persisted_window.action_dim,
            )
        )

    return write_manifest(records, root / "manifest.jsonl", overwrite=overwrite)


class Py123DFrameSequenceScene:
    """Scene-like wrapper around py123d synchronized modality frames.

    py123d parsers expose per-log `ModalitiesSync` frames, while the StarVLA
    adapter consumes a minimal scene API. This wrapper keeps py123d as an
    upstream boundary and avoids importing it in training code.
    """

    def __init__(
        self,
        *,
        frames: Iterable[Any],
        dataset: str,
        split: str,
        scene_id: str,
        sample_id: str,
        data_root: str | Path | None = None,
    ) -> None:
        frame_tuple = tuple(frames)
        if not frame_tuple:
            raise DrivingSchemaError("Py123DFrameSequenceScene requires at least one frame")
        self._frames = frame_tuple
        self.dataset = dataset
        self.split = split
        self.scene_id = scene_id
        self.scene_uuid = sample_id
        self.sample_id = sample_id
        self._data_root = Path(data_root) if data_root is not None else None
        self.available_camera_ids = tuple(_camera_key(camera) for camera in _camera_modalities(frame_tuple[0]))
        if not self.available_camera_ids:
            raise DrivingSchemaError("py123d frame sequence contains no cameras")

    def get_timestamp_at_iteration(self, iteration: int) -> Any:
        return _frame_at(self._frames, iteration).timestamp

    def get_ego_state_se3_at_iteration(self, iteration: int) -> Any:
        return _ego_modality(_frame_at(self._frames, iteration))

    def get_camera_at_iteration(self, iteration: int, camera_id: Any, scale: int | None = None) -> Any:
        frame = _frame_at(self._frames, iteration)
        camera = _camera_by_id(frame, camera_id)
        image = _load_py123d_camera_image(camera, self._data_root)
        if scale is not None and scale > 1:
            height, width = image.shape[:2]
            resized = Image.fromarray(image).resize((max(width // scale, 1), max(height // scale, 1)))
            image = np.asarray(resized.convert("RGB"), dtype=np.uint8)
        return SimpleNamespace(
            image=image,
            timestamp=_safe_attr(camera, "timestamp"),
            metadata=_safe_attr(camera, "metadata"),
            camera_to_global_se3=_safe_attr(camera, "camera_to_global_se3"),
        )


def iter_py123d_frame_sequence_scenes(
    log_parser: Any,
    *,
    data_root: str | Path | None,
    action_horizon: int,
    limit: int | None = None,
    stride: int = 1,
) -> Iterable[Py123DFrameSequenceScene]:
    """Yield scene-like sliding windows from a py123d log parser."""

    if action_horizon <= 0:
        raise DrivingSchemaError("action_horizon must be positive")
    if limit is not None and limit < 0:
        raise DrivingSchemaError("limit must be non-negative")
    if stride <= 0:
        raise DrivingSchemaError("stride must be positive")

    metadata = log_parser.get_log_metadata()
    dataset = str(_safe_attr(metadata, "dataset", "py123d"))
    split = str(_safe_attr(metadata, "split", "unknown"))
    scene_id = str(_safe_attr(metadata, "log_name", "scene"))
    frames: list[Any] = []
    max_frames = None if limit is None else limit * stride + action_horizon
    for frame_idx, frame in enumerate(log_parser.iter_modalities_sync()):
        if max_frames is not None and frame_idx >= max_frames:
            break
        frames.append(frame)

    emitted = 0
    for start_idx in range(0, max(len(frames) - action_horizon, 0), stride):
        if limit is not None and emitted >= limit:
            break
        window_frames = frames[start_idx : start_idx + action_horizon + 1]
        if len(window_frames) < action_horizon + 1:
            break
        sample_id = f"{scene_id}_{start_idx:06d}"
        yield Py123DFrameSequenceScene(
            frames=window_frames,
            dataset=dataset,
            split=split,
            scene_id=scene_id,
            sample_id=sample_id,
            data_root=data_root,
        )
        emitted += 1


def _frame_at(frames: tuple[Any, ...], iteration: int) -> Any:
    if iteration < 0 or iteration >= len(frames):
        raise DrivingSchemaError(f"py123d frame iteration out of range: {iteration}")
    return frames[iteration]


def _frame_modalities(frame: Any) -> tuple[Any, ...]:
    modalities = _safe_attr(frame, "modalities")
    if modalities is None:
        raise DrivingSchemaError("py123d frame missing modalities")
    return tuple(modalities)


def _ego_modality(frame: Any) -> Any:
    for modality in _frame_modalities(frame):
        if _safe_attr(modality, "center_se3") is not None or _safe_attr(modality, "imu_se3") is not None:
            return modality
        if _safe_attr(modality, "ego_state_se2") is not None:
            return modality
    raise DrivingSchemaError("py123d frame missing ego state modality")


def _camera_modalities(frame: Any) -> tuple[Any, ...]:
    return tuple(
        modality
        for modality in _frame_modalities(frame)
        if _safe_attr(modality, "metadata") is not None
        and _safe_attr(modality, "relative_path") is not None
    )


def _camera_key(camera: Any) -> str:
    metadata = _safe_attr(camera, "metadata")
    camera_name = _safe_attr(metadata, "camera_name")
    if camera_name is not None:
        return str(camera_name)
    modality_id = _safe_attr(camera, "modality_id")
    if modality_id is not None:
        return str(modality_id)
    return str(_safe_attr(camera, "relative_path", "camera"))


def _camera_by_id(frame: Any, camera_id: Any) -> Any:
    requested = str(camera_id)
    for camera in _camera_modalities(frame):
        if _camera_key(camera) == requested:
            return camera
    raise DrivingSchemaError(f"py123d frame missing camera {requested}")


def _load_py123d_camera_image(camera: Any, data_root: Path | None) -> np.ndarray:
    image = _safe_attr(camera, "image")
    if image is not None:
        return np.asarray(image, dtype=np.uint8)
    relative_path = _safe_attr(camera, "relative_path")
    if relative_path is None:
        raise DrivingSchemaError(f"py123d camera {_camera_key(camera)} has no image or relative_path")
    image_path = Path(str(relative_path))
    if not image_path.is_absolute():
        if data_root is None:
            raise DrivingSchemaError(f"py123d camera path is relative but data_root is missing: {image_path}")
        image_path = data_root / image_path
    if not image_path.exists():
        raise FileNotFoundError(f"py123d camera image not found: {image_path}")
    return np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)


def build_records_from_py123d_rows(
    rows: Iterable[Mapping[str, Any]],
    config: Py123DManifestConfig,
) -> list[ManifestRecord]:
    """Build manifest records from py123d-exported row dictionaries."""
    records: list[ManifestRecord] = []
    for row in rows:
        sample_id = str(_require_column(row, config.sample_id_column))
        scene_id = str(_require_column(row, config.scene_id_column))
        timestamp_ns = int(_require_column(row, config.timestamp_ns_column))

        sensor_paths = {
            camera_name: _format_path(_require_column(row, column), config.path_prefix)
            for camera_name, column in config.camera_path_columns.items()
        }
        metadata = {
            column: row[column]
            for column in config.metadata_columns
            if column in row and row[column] is not None
        }
        window_path = None
        if config.window_path_column is not None and row.get(config.window_path_column) is not None:
            window_path = _format_path(row[config.window_path_column], config.path_prefix)

        records.append(
            ManifestRecord(
                sample_id=sample_id,
                dataset=config.dataset,
                split=config.split,
                scene_id=scene_id,
                timestamp_ns=timestamp_ns,
                window_path=window_path,
                sensor_paths=sensor_paths,
                metadata=metadata,
                action_horizon=config.action_horizon,
                action_dim=config.action_dim,
            )
        )
    return records


def read_jsonl_rows(path: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Read generic JSONL rows produced by a py123d export or local bridge."""
    rows: list[dict[str, Any]] = []
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if limit is not None and len(rows) >= limit:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DrivingSchemaError(f"Invalid JSON in {input_path}:{line_no}: {exc}") from exc
            if not isinstance(payload, dict):
                raise DrivingSchemaError(f"Expected object row in {input_path}:{line_no}")
            rows.append(payload)
    return rows


def write_manifest_from_py123d_jsonl(
    input_jsonl: str | Path,
    output_manifest: str | Path,
    config: Py123DManifestConfig,
    *,
    limit: int | None = None,
    overwrite: bool = False,
) -> int:
    """Convert a py123d-style JSONL export into a StarVLA-Drive manifest."""
    rows = read_jsonl_rows(input_jsonl, limit=limit)
    records = build_records_from_py123d_rows(rows, config)
    return write_manifest(records, output_manifest, overwrite=overwrite)
