"""Canonical autonomous-driving sample schema.

The canonical layer is intentionally independent from py123d, NAVSIM, Waymo,
nuScenes, and Bench2Drive. Dataset adapters normalize their native samples into
these records before training or evaluation code sees them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np


class DrivingSchemaError(ValueError):
    """Raised when a canonical driving record violates the public contract."""


def _require_non_empty(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DrivingSchemaError(f"{name} must be a non-empty string")
    return value


def _readonly_array(
    name: str,
    value: Any,
    *,
    dtype: np.dtype | type = np.float32,
    ndim: int | None = None,
    shape: tuple[int | None, ...] | None = None,
) -> np.ndarray:
    array = np.asarray(value, dtype=dtype).copy()
    if ndim is not None and array.ndim != ndim:
        raise DrivingSchemaError(f"{name} must have ndim={ndim}, got shape={array.shape}")
    if shape is not None:
        if len(shape) != array.ndim:
            raise DrivingSchemaError(f"{name} expected shape pattern {shape}, got {array.shape}")
        for axis, expected in enumerate(shape):
            if expected is not None and array.shape[axis] != expected:
                raise DrivingSchemaError(f"{name} expected shape pattern {shape}, got {array.shape}")
    array.setflags(write=False)
    return array


def _readonly_mapping(name: str, value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise DrivingSchemaError(f"{name} must be a mapping")
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class CameraFrame:
    """One camera observation in a driving window.

    `image_path` is preferred for manifest-backed datasets. `image` is allowed
    for smoke tests and in-memory adapters.
    """

    name: str
    image_path: str | None = None
    image: np.ndarray | None = field(default=None, repr=False, compare=False)
    timestamp_ns: int | None = None
    intrinsics: np.ndarray | None = None
    extrinsics: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty("camera.name", self.name)
        if self.image_path is None and self.image is None:
            raise DrivingSchemaError("CameraFrame requires either image_path or image")
        if self.timestamp_ns is not None and self.timestamp_ns < 0:
            raise DrivingSchemaError("camera.timestamp_ns must be non-negative")
        if self.image is not None:
            object.__setattr__(
                self,
                "image",
                _readonly_array("camera.image", self.image, dtype=np.uint8, ndim=3, shape=(None, None, 3)),
            )
        if self.intrinsics is not None:
            object.__setattr__(
                self,
                "intrinsics",
                _readonly_array("camera.intrinsics", self.intrinsics, ndim=2, shape=(3, 3)),
            )
        if self.extrinsics is not None:
            object.__setattr__(
                self,
                "extrinsics",
                _readonly_array("camera.extrinsics", self.extrinsics, ndim=2, shape=(4, 4)),
            )
        object.__setattr__(self, "metadata", _readonly_mapping("camera.metadata", self.metadata))


@dataclass(frozen=True)
class EgoState:
    """Current ego state in a single coordinate frame."""

    pose_xy_yaw: np.ndarray
    velocity_mps: float
    acceleration_mps2: float = 0.0
    yaw_rate_rps: float = 0.0
    frame: str = "world"
    timestamp_ns: int | None = None

    def __post_init__(self) -> None:
        _require_non_empty("ego.frame", self.frame)
        object.__setattr__(
            self,
            "pose_xy_yaw",
            _readonly_array("ego.pose_xy_yaw", self.pose_xy_yaw, ndim=1, shape=(3,)),
        )
        if self.timestamp_ns is not None and self.timestamp_ns < 0:
            raise DrivingSchemaError("ego.timestamp_ns must be non-negative")


@dataclass(frozen=True)
class AgentState:
    """Tracked dynamic agents around ego."""

    boxes_xy_yaw_lw: np.ndarray
    velocities_xy: np.ndarray
    classes: tuple[str, ...]
    track_ids: tuple[str, ...] = ()
    frame: str = "ego"

    def __post_init__(self) -> None:
        _require_non_empty("agents.frame", self.frame)
        boxes = _readonly_array("agents.boxes_xy_yaw_lw", self.boxes_xy_yaw_lw, ndim=2, shape=(None, 5))
        velocities = _readonly_array("agents.velocities_xy", self.velocities_xy, ndim=2, shape=(None, 2))
        if boxes.shape[0] != velocities.shape[0]:
            raise DrivingSchemaError("agents boxes and velocities must have the same length")
        if len(self.classes) != boxes.shape[0]:
            raise DrivingSchemaError("agents.classes length must match boxes length")
        if self.track_ids and len(self.track_ids) != boxes.shape[0]:
            raise DrivingSchemaError("agents.track_ids length must match boxes length")
        object.__setattr__(self, "boxes_xy_yaw_lw", boxes)
        object.__setattr__(self, "velocities_xy", velocities)
        object.__setattr__(self, "classes", tuple(self.classes))
        object.__setattr__(self, "track_ids", tuple(self.track_ids))


@dataclass(frozen=True)
class FutureAgentTrajectory:
    """Padded future dynamic-agent boxes aligned to the action horizon."""

    boxes_xy_yaw_lw: np.ndarray
    mask: np.ndarray
    classes: tuple[str, ...]
    track_ids: tuple[str, ...] = ()
    velocities_xy: np.ndarray | None = None
    frame: str = "ego"
    dt_s: float = 0.5

    def __post_init__(self) -> None:
        _require_non_empty("future_agents.frame", self.frame)
        boxes = _readonly_array("future_agents.boxes_xy_yaw_lw", self.boxes_xy_yaw_lw, ndim=3, shape=(None, None, 5))
        mask = _readonly_array("future_agents.mask", self.mask, dtype=np.bool_, ndim=2)
        if boxes.shape[:2] != mask.shape:
            raise DrivingSchemaError("future_agents boxes and mask must share [T, A]")
        if len(self.classes) != boxes.shape[1]:
            raise DrivingSchemaError("future_agents.classes length must match agent dimension")
        if self.track_ids and len(self.track_ids) != boxes.shape[1]:
            raise DrivingSchemaError("future_agents.track_ids length must match agent dimension")
        if self.velocities_xy is None:
            velocities = np.zeros((*boxes.shape[:2], 2), dtype=np.float32)
            velocities.setflags(write=False)
        else:
            velocities = _readonly_array(
                "future_agents.velocities_xy",
                self.velocities_xy,
                ndim=3,
                shape=(boxes.shape[0], boxes.shape[1], 2),
            )
        if self.dt_s <= 0:
            raise DrivingSchemaError("future_agents.dt_s must be positive")
        object.__setattr__(self, "boxes_xy_yaw_lw", boxes)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "classes", tuple(self.classes))
        object.__setattr__(self, "track_ids", tuple(self.track_ids))
        object.__setattr__(self, "velocities_xy", velocities)

    @property
    def horizon(self) -> int:
        return int(self.boxes_xy_yaw_lw.shape[0])

    @property
    def max_agents(self) -> int:
        return int(self.boxes_xy_yaw_lw.shape[1])


@dataclass(frozen=True)
class MapContext:
    """Route and map features for a driving window."""

    route_polyline_xy: np.ndarray
    lane_polylines_xy: tuple[np.ndarray, ...] = ()
    traffic_light_states: Mapping[str, str] = field(default_factory=dict)
    speed_limit_mps: float | None = None
    frame: str = "ego"

    def __post_init__(self) -> None:
        _require_non_empty("map.frame", self.frame)
        route = _readonly_array("map.route_polyline_xy", self.route_polyline_xy, ndim=2, shape=(None, 2))
        lane_polylines = tuple(
            _readonly_array(f"map.lane_polylines_xy[{idx}]", lane, ndim=2, shape=(None, 2))
            for idx, lane in enumerate(self.lane_polylines_xy)
        )
        if self.speed_limit_mps is not None and self.speed_limit_mps <= 0:
            raise DrivingSchemaError("map.speed_limit_mps must be positive when present")
        object.__setattr__(self, "route_polyline_xy", route)
        object.__setattr__(self, "lane_polylines_xy", lane_polylines)
        object.__setattr__(
            self,
            "traffic_light_states",
            _readonly_mapping("map.traffic_light_states", self.traffic_light_states),
        )


@dataclass(frozen=True)
class TrajectoryTarget:
    """Future ego trajectory target used by driving action heads."""

    values: np.ndarray
    mask: np.ndarray
    frame: str = "ego"
    dt_s: float = 0.5
    dimensions: tuple[str, ...] = ("x", "y", "yaw", "velocity", "acceleration", "valid")

    def __post_init__(self) -> None:
        _require_non_empty("trajectory.frame", self.frame)
        values = _readonly_array("trajectory.values", self.values, ndim=2)
        mask = _readonly_array("trajectory.mask", self.mask, dtype=np.bool_, ndim=1)
        if values.shape[0] == 0:
            raise DrivingSchemaError("trajectory.values must contain at least one step")
        if mask.shape[0] != values.shape[0]:
            raise DrivingSchemaError("trajectory.mask length must match trajectory horizon")
        if self.dt_s <= 0:
            raise DrivingSchemaError("trajectory.dt_s must be positive")
        if self.dimensions and len(self.dimensions) != values.shape[1]:
            raise DrivingSchemaError("trajectory.dimensions length must match action dimension")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "dimensions", tuple(self.dimensions))

    @property
    def horizon(self) -> int:
        return int(self.values.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.values.shape[1])


@dataclass(frozen=True)
class CanonicalDrivingWindow:
    """Dataset-neutral driving sample consumed by StarVLA-Drive."""

    dataset: str
    split: str
    scene_id: str
    sample_id: str
    timestamp_ns: int
    cameras: tuple[CameraFrame, ...]
    ego: EgoState
    target: TrajectoryTarget
    navigation_text: str = ""
    ego_history_xy_yaw: np.ndarray | None = None
    map_context: MapContext | None = None
    agents: AgentState | None = None
    future_agents: FutureAgentTrajectory | None = None
    world_targets: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("dataset", "split", "scene_id", "sample_id"):
            _require_non_empty(field_name, getattr(self, field_name))
        if self.timestamp_ns < 0:
            raise DrivingSchemaError("timestamp_ns must be non-negative")
        if not self.cameras:
            raise DrivingSchemaError("CanonicalDrivingWindow requires at least one camera")
        camera_names = [camera.name for camera in self.cameras]
        if len(camera_names) != len(set(camera_names)):
            raise DrivingSchemaError(f"camera names must be unique, got {camera_names}")
        if self.ego_history_xy_yaw is not None:
            object.__setattr__(
                self,
                "ego_history_xy_yaw",
                _readonly_array("ego_history_xy_yaw", self.ego_history_xy_yaw, ndim=2, shape=(None, 3)),
            )
        object.__setattr__(self, "cameras", tuple(self.cameras))
        object.__setattr__(self, "world_targets", _readonly_mapping("world_targets", self.world_targets))
        object.__setattr__(self, "metadata", _readonly_mapping("metadata", self.metadata))

    @property
    def action_horizon(self) -> int:
        return self.target.horizon

    @property
    def action_dim(self) -> int:
        return self.target.action_dim

    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(camera.name for camera in self.cameras)

    def with_metadata(self, updates: Mapping[str, Any]) -> "CanonicalDrivingWindow":
        """Return a new record with merged metadata."""
        merged = {**self.metadata, **updates}
        return CanonicalDrivingWindow(
            dataset=self.dataset,
            split=self.split,
            scene_id=self.scene_id,
            sample_id=self.sample_id,
            timestamp_ns=self.timestamp_ns,
            cameras=self.cameras,
            ego=self.ego,
            target=self.target,
            navigation_text=self.navigation_text,
            ego_history_xy_yaw=self.ego_history_xy_yaw,
            map_context=self.map_context,
            agents=self.agents,
            future_agents=self.future_agents,
            world_targets=self.world_targets,
            metadata=merged,
        )


def stack_trajectory_targets(targets: Sequence[TrajectoryTarget]) -> tuple[np.ndarray, np.ndarray]:
    """Stack trajectory values and masks after validating consistent shapes."""
    if not targets:
        raise DrivingSchemaError("targets must not be empty")
    first_shape = targets[0].values.shape
    for idx, target in enumerate(targets):
        if target.values.shape != first_shape:
            raise DrivingSchemaError(
                f"all targets must share shape {first_shape}; target[{idx}] has {target.values.shape}"
            )
    values = np.stack([target.values for target in targets], axis=0)
    masks = np.stack([target.mask for target in targets], axis=0)
    values.setflags(write=False)
    masks.setflags(write=False)
    return values, masks
