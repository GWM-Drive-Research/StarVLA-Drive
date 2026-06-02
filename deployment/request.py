"""Trajectory-first autonomous-driving deployment contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np


def _non_empty(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _array(name: str, value: Any, *, dtype: type, ndim: int, last_dim: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=dtype).copy()
    if array.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got shape={array.shape}")
    if last_dim is not None and array.shape[-1] != last_dim:
        raise ValueError(f"{name} must end with dim={last_dim}, got shape={array.shape}")
    array.setflags(write=False)
    return array


def _metadata(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True)
class DrivingRequest:
    """Runtime request consumed by driving VLA/WMA policies."""

    sample_id: str
    timestamp_ns: int
    camera_names: tuple[str, ...]
    ego_pose_xy_yaw: np.ndarray
    velocity_mps: float
    route_command: str = ""
    route_polyline_xy: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _non_empty("sample_id", self.sample_id)
        if self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be non-negative")
        if not self.camera_names:
            raise ValueError("camera_names must contain at least one camera")
        for name in self.camera_names:
            _non_empty("camera_names[]", name)
        object.__setattr__(self, "camera_names", tuple(self.camera_names))
        object.__setattr__(
            self,
            "ego_pose_xy_yaw",
            _array("ego_pose_xy_yaw", self.ego_pose_xy_yaw, dtype=np.float32, ndim=1, last_dim=3),
        )
        if self.route_polyline_xy is not None:
            object.__setattr__(
                self,
                "route_polyline_xy",
                _array("route_polyline_xy", self.route_polyline_xy, dtype=np.float32, ndim=2, last_dim=2),
            )
        object.__setattr__(self, "metadata", _metadata(self.metadata))


@dataclass(frozen=True)
class TrajectoryResponse:
    """Trajectory-first policy response.

    Controls are deliberately not part of the core response. Use
    `deployment.trajectory_to_control` when a downstream runtime needs a
    deterministic control adapter.
    """

    sample_id: str
    trajectory: np.ndarray
    mask: np.ndarray
    dt_s: float
    model_name: str
    frame: str = "ego"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _non_empty("sample_id", self.sample_id)
        _non_empty("model_name", self.model_name)
        _non_empty("frame", self.frame)
        if self.dt_s <= 0:
            raise ValueError("dt_s must be positive")
        trajectory = _array("trajectory", self.trajectory, dtype=np.float32, ndim=2)
        mask = _array("mask", self.mask, dtype=np.bool_, ndim=1)
        if trajectory.shape[0] == 0:
            raise ValueError("trajectory must contain at least one step")
        if trajectory.shape[0] != mask.shape[0]:
            raise ValueError("mask length must match trajectory horizon")
        if trajectory.shape[1] < 3:
            raise ValueError("trajectory action dimension must be at least x,y,yaw")
        object.__setattr__(self, "trajectory", trajectory)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "metadata", _metadata(self.metadata))

    @property
    def action_horizon(self) -> int:
        return int(self.trajectory.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.trajectory.shape[1])
