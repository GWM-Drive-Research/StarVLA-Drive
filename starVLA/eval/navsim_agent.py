"""NAVSIM official-agent adapter for StarVLA trajectory policies.

This module keeps NAVSIM as an optional evaluation dependency. When NAVSIM is
installed, `StarVLANAVSIMAgent` follows the official agent interface. In normal
StarVLA unit tests it uses small fallback dataclasses with the same attributes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import yaml
from PIL import Image

try:
    from navsim.agents.abstract_agent import AbstractAgent as _NavsimAbstractAgent
    from navsim.common.dataclasses import SensorConfig as _NavsimSensorConfig
    from navsim.common.dataclasses import Trajectory as _NavsimTrajectory
    from navsim.common.dataclasses import TrajectorySampling as _NavsimTrajectorySampling
except ModuleNotFoundError:
    _NavsimAbstractAgent = object
    _NavsimSensorConfig = None
    _NavsimTrajectory = None
    _NavsimTrajectorySampling = None


@dataclass(frozen=True)
class _FallbackTrajectorySampling:
    num_poses: int
    interval_length: float
    time_horizon: float | None = None

    def __post_init__(self) -> None:
        if self.num_poses <= 0:
            raise ValueError("num_poses must be positive")
        if self.interval_length <= 0:
            raise ValueError("interval_length must be positive")
        if self.time_horizon is None:
            object.__setattr__(self, "time_horizon", self.num_poses * self.interval_length)


@dataclass(frozen=True)
class _FallbackTrajectory:
    poses: np.ndarray
    trajectory_sampling: _FallbackTrajectorySampling


@dataclass(frozen=True)
class _FallbackSensorConfig:
    cam_f0: bool = False
    cam_l0: bool = False
    cam_l1: bool = False
    cam_l2: bool = False
    cam_r0: bool = False
    cam_r1: bool = False
    cam_r2: bool = False
    cam_b0: bool = False
    lidar_pc: bool = False


def _trajectory_sampling(num_poses: int, interval_length: float) -> Any:
    cls = _NavsimTrajectorySampling or _FallbackTrajectorySampling
    return cls(num_poses=num_poses, interval_length=interval_length)


def _trajectory(poses: np.ndarray, trajectory_sampling: Any) -> Any:
    cls = _NavsimTrajectory or _FallbackTrajectory
    return cls(poses=poses, trajectory_sampling=trajectory_sampling)


def _sensor_config(camera_names: Sequence[str]) -> Any:
    values = {
        "cam_f0": False,
        "cam_l0": False,
        "cam_l1": False,
        "cam_l2": False,
        "cam_r0": False,
        "cam_r1": False,
        "cam_r2": False,
        "cam_b0": False,
        "lidar_pc": False,
    }
    for camera_name in camera_names:
        if camera_name in values:
            values[camera_name] = True
    cls = _NavsimSensorConfig or _FallbackSensorConfig
    return cls(**values)


def _as_image(value: Any, image_size: tuple[int, int]) -> Image.Image:
    if isinstance(value, Image.Image):
        image = value.convert("RGB")
    else:
        raw = getattr(value, "image", value)
        if isinstance(raw, Image.Image):
            image = raw.convert("RGB")
        else:
            image = Image.fromarray(np.asarray(raw, dtype=np.uint8)).convert("RGB")
    return image.resize(image_size) if image.size != image_size else image


def _last(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, Sequence) and not isinstance(value, str):
        return value[-1] if value else default
    return value


def _first_present(obj: Any, names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _camera_container(agent_input: Any) -> Any:
    return _last(_first_present(agent_input, ("cameras", "camera", "sensor_data")), default=agent_input)


def _ego_status(agent_input: Any) -> Any:
    return _last(_first_present(agent_input, ("ego_statuses", "ego_status", "ego_state")), default=None)


def _agent_token(agent_input: Any) -> str:
    token = _first_present(agent_input, ("token", "sample_token", "sample_id", "scene_token"), default="navsim_sample")
    return str(token)


def _ego_pose_xy_yaw(ego_status: Any) -> np.ndarray:
    pose = _first_present(ego_status, ("ego_pose", "pose", "ego_pose_xy_yaw"), default=(0.0, 0.0, 0.0))
    array = np.asarray(pose, dtype=np.float32).reshape(-1)
    if array.shape[0] < 3:
        return np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
    return array[:3].astype(np.float32)


def _velocity_mps(ego_status: Any) -> float:
    velocity = _first_present(ego_status, ("ego_velocity", "velocity", "velocity_mps"), default=0.0)
    array = np.asarray(velocity, dtype=np.float32)
    if array.ndim == 0:
        return float(array)
    return float(np.linalg.norm(array.reshape(-1)[:2]))


def _command_text(ego_status: Any, agent_input: Any) -> str:
    command = _first_present(ego_status, ("driving_command", "route_command", "command"), default=None)
    if command is None:
        command = _first_present(agent_input, ("driving_command", "route_command", "command"), default="")
    return str(command)


def navsim_agent_input_to_starvla_example(
    agent_input: Any,
    *,
    camera_names: Sequence[str],
    image_size: tuple[int, int] = (64, 64),
) -> dict[str, Any]:
    """Convert a NAVSIM AgentInput-like object into StarVLA predict input."""
    cameras = _camera_container(agent_input)
    images = []
    for camera_name in camera_names:
        camera = _first_present(cameras, (camera_name,), default=None)
        if camera is None:
            raise ValueError(f"NAVSIM agent input is missing requested camera: {camera_name}")
        images.append(_as_image(camera, image_size))

    ego_status = _ego_status(agent_input)
    pose = _ego_pose_xy_yaw(ego_status)
    return {
        "sample_id": _agent_token(agent_input),
        "dataset": "navsim",
        "image": images,
        "lang": _command_text(ego_status, agent_input),
        "state": pose.reshape(1, 3).astype(np.float32),
        "velocity_mps": _velocity_mps(ego_status),
        "metadata": {"source_adapter": "navsim_official_agent"},
    }


def _namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


def _load_config(path: str | Path) -> Any:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return _namespace(payload)


def _fit_trajectory(prediction: np.ndarray, num_poses: int) -> np.ndarray:
    array = np.asarray(prediction, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"StarVLA prediction must have shape [T, D], got {array.shape}")
    if array.shape[1] < 3:
        raise ValueError(f"StarVLA prediction must include x, y, heading, got {array.shape}")
    poses = array[:, :3]
    if poses.shape[0] >= num_poses:
        return poses[:num_poses].astype(np.float32)
    if poses.shape[0] == 0:
        raise ValueError("StarVLA prediction has zero horizon")
    pad = np.repeat(poses[-1:, :], repeats=num_poses - poses.shape[0], axis=0)
    return np.concatenate([poses, pad], axis=0).astype(np.float32)


class StarVLANAVSIMAgent(_NavsimAbstractAgent):
    """NAVSIM Agent wrapper around a StarVLA trajectory policy."""

    requires_scene = False

    def __init__(
        self,
        *,
        model: Any | None = None,
        config_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        camera_names: Sequence[str] = ("cam_f0",),
        action_horizon: int = 40,
        action_dim: int = 6,
        trajectory_interval_s: float = 0.1,
        image_size: tuple[int, int] = (64, 64),
        device: str = "cpu",
    ) -> None:
        trajectory_sampling = _trajectory_sampling(action_horizon, trajectory_interval_s)
        if _NavsimAbstractAgent is not object:
            super().__init__(trajectory_sampling=trajectory_sampling)
        self._model = model
        self._config_path = Path(config_path) if config_path is not None else None
        self._checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self._camera_names = tuple(camera_names)
        self._action_horizon = int(action_horizon)
        self._action_dim = int(action_dim)
        self._trajectory_sampling = trajectory_sampling
        self._image_size = tuple(image_size)
        self._device = device

    def name(self) -> str:
        return "starvla_navsim_agent"

    def initialize(self) -> None:
        if self._model is None:
            if self._config_path is None:
                raise ValueError("StarVLANAVSIMAgent requires either model or config_path")
            from starVLA.model.framework.base_framework import build_framework

            cfg = _load_config(self._config_path)
            self._model = build_framework(cfg)
            if self._checkpoint_path is not None:
                import torch

                checkpoint = torch.load(self._checkpoint_path, map_location=self._device)
                state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
                self._model.load_state_dict(state_dict, strict=False)
            if hasattr(self._model, "to"):
                self._model.to(self._device)
        if hasattr(self._model, "eval"):
            self._model.eval()

    def get_sensor_config(self) -> Any:
        return _sensor_config(self._camera_names)

    def compute_trajectory(self, agent_input: Any) -> Any:
        if self._model is None:
            raise RuntimeError("StarVLANAVSIMAgent.initialize() must be called before compute_trajectory()")
        example = navsim_agent_input_to_starvla_example(
            agent_input,
            camera_names=self._camera_names,
            image_size=self._image_size,
        )
        prediction = self._model.predict_action([example])
        actions = np.asarray(prediction["normalized_actions"], dtype=np.float32)
        if actions.ndim != 3 or actions.shape[0] != 1:
            raise ValueError(f"StarVLA predict_action must return [1, T, D], got {actions.shape}")
        poses = _fit_trajectory(actions[0], self._action_horizon)
        return _trajectory(poses=poses, trajectory_sampling=self._trajectory_sampling)
