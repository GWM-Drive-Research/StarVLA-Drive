"""StarVLA-native UniDriveVLA planning components.

This module captures the public UniDriveVLA training-contract features that fit
the canonical manifest path: route-conditioned planning, Bench2Drive command
encoding, task query tokens, and multi-anchor trajectory losses. It is not a
drop-in implementation of the upstream Qwen3-VL/MoT checkpoint architecture.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from starVLA.model.modules.camera_tokenizer import CameraTokenizer
from starVLA.model.modules.route_tokenizer import RouteTokenizer
from starVLA.model.modules.scene_encoder import DrivingSceneEncoder


_DEFAULT_TASK_QUERY_TOKENS = {"det": 1, "map": 1, "ego": 1, "motion": 1}
_COMMAND_TEXT_TO_INDEX = (
    (("left", "change lane left"), 0),
    (("right", "change lane right"), 1),
    (("straight", "go straight"), 2),
    (("lane follow", "follow", "route", "unknown"), 3),
)


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    if hasattr(config, "get"):
        try:
            return config.get(key, default)
        except TypeError:
            pass
    return getattr(config, key, default)


def _framework_cfg(cfg: Any) -> Any:
    return _cfg_get(cfg, "framework", {})


def _default_action_loss_weights(action_dim: int) -> list[float]:
    weights = [0.0] * action_dim
    if action_dim >= 1:
        weights[0] = 1.0
    if action_dim >= 2:
        weights[1] = 1.0
    if action_dim >= 3:
        weights[2] = 0.2
    return weights


def _action_loss_weights(config_value: Any, action_dim: int) -> torch.Tensor:
    raw_weights = _default_action_loss_weights(action_dim) if config_value is None else list(config_value)
    if len(raw_weights) != action_dim:
        raise ValueError(f"framework.action_loss_weights must contain {action_dim} values")
    if not any(float(value) > 0 for value in raw_weights):
        raise ValueError("framework.action_loss_weights must contain at least one positive value")
    return torch.as_tensor([float(value) for value in raw_weights], dtype=torch.float32)


def _window_metadata(example: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = example.get("metadata", {})
    if isinstance(metadata, Mapping):
        window = metadata.get("window", {})
        if isinstance(window, Mapping):
            return window
    return {}


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _index_from_raw_command(raw_command: Any, command_count: int) -> int | None:
    if raw_command is None:
        return None
    if isinstance(raw_command, (list, tuple, np.ndarray)):
        array = np.asarray(raw_command)
        if array.size > 1:
            return int(np.argmax(array)) % command_count
        if array.size == 1:
            raw_command = array.reshape(-1)[0]
    try:
        command = int(raw_command)
    except (TypeError, ValueError):
        return None
    if command < 0:
        command = 4
    if command < 1 or command > command_count:
        command = 4
    return int(command - 1)


def command_index_from_example(example: Mapping[str, Any], command_count: int = 6) -> int:
    """Map canonical metadata/text to the upstream Bench2Drive command index.

    Upstream `Bench2DriveDataset.command2hot` maps raw commands
    `1..6 -> 0..5` and negative commands to raw command `4`, therefore index
    `3` ("lane follow").
    """

    if command_count <= 0:
        raise ValueError("command_count must be positive")
    command_keys = ("command_near", "route_command", "command", "gt_ego_fut_cmd")
    for source in (_window_metadata(example), example):
        raw_index = _index_from_raw_command(_first_present(source, command_keys), command_count)
        if raw_index is not None:
            return raw_index

    text = str(example.get("lang", "") or _window_metadata(example).get("navigation_text", "")).lower()
    for needles, index in _COMMAND_TEXT_TO_INDEX:
        if any(needle in text for needle in needles):
            return min(index, command_count - 1)
    return min(3, command_count - 1)


def _image_batch(examples: Sequence[Mapping[str, Any]]) -> torch.Tensor:
    batch_images: list[np.ndarray] = []
    for example in examples:
        camera_arrays = []
        for image in example.get("image", []):
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            camera_arrays.append(np.transpose(array, (2, 0, 1)))
        if not camera_arrays:
            camera_arrays.append(np.zeros((3, 8, 8), dtype=np.float32))
        batch_images.append(np.stack(camera_arrays))
    return torch.as_tensor(np.stack(batch_images), dtype=torch.float32)


def _ego_history(examples: Sequence[Mapping[str, Any]]) -> torch.Tensor:
    states = []
    for example in examples:
        state = np.asarray(example.get("state", np.zeros((1, 3), dtype=np.float32)), dtype=np.float32)
        states.append(state.reshape(-1, 3))
    return torch.as_tensor(np.stack(states), dtype=torch.float32)


def _targets(examples: Sequence[Mapping[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    actions = torch.as_tensor(np.stack([np.asarray(example["action"], dtype=np.float32) for example in examples]))
    masks = [
        np.asarray(example.get("action_mask", np.ones(example["action"].shape[0])), dtype=np.bool_)
        for example in examples
    ]
    return actions, torch.as_tensor(np.stack(masks))


def _route_batch(examples: Sequence[Mapping[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    routes = []
    for example in examples:
        route = np.asarray(example.get("route_polyline_xy", np.zeros((2, 2), dtype=np.float32)), dtype=np.float32)
        if route.ndim != 2 or route.shape[-1] != 2:
            route = np.zeros((2, 2), dtype=np.float32)
        if route.shape[0] == 0:
            route = np.zeros((2, 2), dtype=np.float32)
        routes.append(route)
    max_points = max(route.shape[0] for route in routes)
    padded = np.zeros((len(routes), max_points, 2), dtype=np.float32)
    mask = np.zeros((len(routes), max_points), dtype=np.bool_)
    for index, route in enumerate(routes):
        padded[index, : route.shape[0]] = route
        mask[index, : route.shape[0]] = True
    return torch.as_tensor(padded, dtype=torch.float32), torch.as_tensor(mask)


def _default_plan_anchors(command_count: int, anchor_modes: int, horizon: int, action_dim: int) -> torch.Tensor:
    anchors = torch.zeros(command_count, anchor_modes, horizon, action_dim, dtype=torch.float32)
    time = torch.linspace(1.0 / horizon, 1.0, horizon, dtype=torch.float32)
    lateral_offsets = torch.linspace(-1.0, 1.0, anchor_modes, dtype=torch.float32)
    for command_index in range(command_count):
        turn_bias = 0.0
        if command_index == 0:
            turn_bias = -0.6
        elif command_index == 1:
            turn_bias = 0.6
        for mode_index, lateral_offset in enumerate(lateral_offsets):
            anchors[command_index, mode_index, :, 0] = (turn_bias + lateral_offset * 0.35) * time
            anchors[command_index, mode_index, :, 1] = time * float(mode_index + 1)
            if action_dim >= 6:
                anchors[command_index, mode_index, :, 5] = 1.0
    return anchors


class UniDriveTaskQueryBank(nn.Module):
    """Task query tokens for UniDrive-style perception/map/ego/motion branches."""

    def __init__(self, context_dim: int, task_query_tokens: Mapping[str, int] | None = None) -> None:
        super().__init__()
        raw_counts = dict(task_query_tokens or _DEFAULT_TASK_QUERY_TOKENS)
        if not raw_counts:
            raise ValueError("task_query_tokens must not be empty")
        self.task_names = tuple(raw_counts.keys())
        self.queries = nn.ParameterDict()
        for name, count in raw_counts.items():
            token_count = int(count)
            if token_count <= 0:
                continue
            self.queries[name] = nn.Parameter(torch.zeros(1, token_count, context_dim))

    def forward(self, batch_size: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        query_parts = [
            query.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
            for query in self.queries.values()
        ]
        if not query_parts:
            return None
        return torch.cat(query_parts, dim=1)


class UniDrivePlanningHead(nn.Module):
    """Route and command-conditioned multi-anchor planning head."""

    def __init__(
        self,
        *,
        context_dim: int,
        action_horizon: int,
        action_dim: int,
        command_count: int,
        anchor_modes: int,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if min(context_dim, action_horizon, action_dim, command_count, anchor_modes) <= 0:
            raise ValueError("UniDrive planning dimensions must be positive")
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.command_count = int(command_count)
        self.anchor_modes = int(anchor_modes)
        hidden = int(hidden_dim or context_dim)
        self.mode_logits = nn.Sequential(nn.Linear(context_dim, hidden), nn.GELU(), nn.Linear(hidden, anchor_modes))
        self.residual = nn.Sequential(
            nn.Linear(context_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, anchor_modes * action_horizon * action_dim),
        )
        self.register_buffer(
            "plan_anchors",
            _default_plan_anchors(command_count, anchor_modes, action_horizon, action_dim),
            persistent=True,
        )

    def forward(self, context: torch.Tensor, command_indices: torch.Tensor) -> dict[str, torch.Tensor]:
        if context.ndim != 2:
            raise ValueError(f"context must have shape [B, C], got {tuple(context.shape)}")
        command_indices = command_indices.to(device=context.device, dtype=torch.long).clamp(0, self.command_count - 1)
        logits = self.mode_logits(context)
        residual = self.residual(context).reshape(
            context.shape[0], self.anchor_modes, self.action_horizon, self.action_dim
        )
        anchors = self.plan_anchors.to(device=context.device, dtype=context.dtype)[command_indices]
        mode_trajectories = anchors + residual
        mode_scores = torch.softmax(logits, dim=-1)
        trajectory = (mode_scores[:, :, None, None] * mode_trajectories).sum(dim=1)
        return {
            "trajectory": trajectory,
            "mode_trajectories": mode_trajectories,
            "mode_logits": logits,
            "mode_scores": mode_scores,
            "plan_anchors": anchors,
        }

    def loss(
        self,
        prediction: Mapping[str, torch.Tensor],
        target: torch.Tensor,
        mask: torch.Tensor,
        *,
        loss_weights: torch.Tensor,
        anchor_loss_weight: float,
        best_mode_loss_weight: float,
    ) -> dict[str, torch.Tensor]:
        trajectory = prediction["trajectory"]
        mode_trajectories = prediction["mode_trajectories"]
        target = target.to(device=trajectory.device, dtype=trajectory.dtype)
        mask = mask.to(device=trajectory.device, dtype=torch.bool)
        weights = loss_weights.to(device=trajectory.device, dtype=trajectory.dtype)
        if target.shape != trajectory.shape:
            raise ValueError(f"target shape mismatch: {tuple(target.shape)} vs {tuple(trajectory.shape)}")
        if mask.shape != trajectory.shape[:2]:
            raise ValueError(f"mask must have shape [B, T], got {tuple(mask.shape)}")

        mask_3d = mask.unsqueeze(-1).to(dtype=trajectory.dtype)
        weights_3d = weights.view(1, 1, -1)
        denom = (mask_3d * weights_3d).sum().clamp_min(torch.finfo(trajectory.dtype).eps)
        trajectory_loss = ((trajectory - target).pow(2) * mask_3d * weights_3d).sum() / denom

        mode_errors = (mode_trajectories - target[:, None]).pow(2)
        mask_4d = mask[:, None, :, None].to(dtype=trajectory.dtype)
        weights_4d = weights.view(1, 1, 1, -1)
        mode_denom = (mask_4d * weights_4d).sum(dim=(2, 3)).clamp_min(torch.finfo(trajectory.dtype).eps)
        mode_losses = (mode_errors * mask_4d * weights_4d).sum(dim=(2, 3)) / mode_denom
        best_modes = torch.argmin(mode_losses, dim=1)
        batch_indices = torch.arange(mode_trajectories.shape[0], device=trajectory.device)
        best_mode_trajectory = mode_trajectories[batch_indices, best_modes]
        best_mode_loss = ((best_mode_trajectory - target).pow(2) * mask_3d * weights_3d).sum() / denom
        anchor_loss = F.cross_entropy(prediction["mode_logits"], best_modes)
        action_loss = (
            trajectory_loss
            + float(anchor_loss_weight) * anchor_loss
            + float(best_mode_loss_weight) * best_mode_loss
        )
        return {
            "action_loss": action_loss,
            "trajectory_loss": trajectory_loss,
            "anchor_loss": anchor_loss,
            "best_mode_loss": best_mode_loss,
        }


class UniDriveVLANativePlanner(nn.Module):
    """Small StarVLA-native planner inspired by UniDriveVLA's training contract."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        framework_cfg = _framework_cfg(cfg)
        self.action_horizon = int(_cfg_get(framework_cfg, "action_horizon", 3))
        self.action_dim = int(_cfg_get(framework_cfg, "action_dim", 6))
        self.context_dim = int(_cfg_get(framework_cfg, "context_dim", 32))
        self.command_count = int(_cfg_get(framework_cfg, "command_count", 6))
        self.anchor_loss_weight = float(_cfg_get(framework_cfg, "anchor_loss_weight", 0.2))
        self.best_mode_loss_weight = float(_cfg_get(framework_cfg, "best_mode_loss_weight", 0.5))
        self.camera_tokenizer = CameraTokenizer(output_dim=self.context_dim)
        self.route_tokenizer = RouteTokenizer(output_dim=self.context_dim)
        self.command_embedding = nn.Embedding(self.command_count, self.context_dim)
        self.task_queries = UniDriveTaskQueryBank(
            self.context_dim, task_query_tokens=_cfg_get(framework_cfg, "task_query_tokens", None)
        )
        self.scene_encoder = DrivingSceneEncoder(context_dim=self.context_dim)
        self.planning_head = UniDrivePlanningHead(
            context_dim=self.context_dim,
            action_horizon=self.action_horizon,
            action_dim=self.action_dim,
            command_count=self.command_count,
            anchor_modes=int(_cfg_get(framework_cfg, "plan_anchor_modes", 6)),
        )
        self.register_buffer(
            "action_loss_weights",
            _action_loss_weights(_cfg_get(framework_cfg, "action_loss_weights"), self.action_dim),
            persistent=False,
        )

    def _encode(self, examples: Sequence[Mapping[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        reference = next(self.parameters())
        images = _image_batch(examples).to(device=reference.device, dtype=reference.dtype)
        camera_tokens = self.camera_tokenizer(images)
        route_xy, route_mask = _route_batch(examples)
        route_tokens = self.route_tokenizer(route_xy.to(reference.device), route_mask.to(reference.device))
        command_indices = torch.as_tensor(
            [command_index_from_example(example, self.command_count) for example in examples],
            device=reference.device,
            dtype=torch.long,
        )
        command_tokens = self.command_embedding(command_indices).unsqueeze(1)
        task_tokens = self.task_queries(camera_tokens.shape[0], device=reference.device, dtype=reference.dtype)
        route_and_command = torch.cat([route_tokens, command_tokens], dim=1)
        encoded = self.scene_encoder(
            camera_tokens=camera_tokens,
            route_tokens=route_and_command,
            ego_history=_ego_history(examples).to(reference.device),
            world_tokens=task_tokens,
        )
        return encoded["pooled_context"], command_indices

    def forward(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        if not examples:
            raise ValueError("UniDriveVLANativePlanner.forward requires at least one example")
        context, command_indices = self._encode(examples)
        target, mask = _targets(examples)
        prediction = self.planning_head(context, command_indices)
        losses = self.planning_head.loss(
            prediction,
            target,
            mask,
            loss_weights=self.action_loss_weights,
            anchor_loss_weight=self.anchor_loss_weight,
            best_mode_loss_weight=self.best_mode_loss_weight,
        )
        return {
            **losses,
            "mode_logits": prediction["mode_logits"],
        }

    def predict_action(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        if not examples:
            raise ValueError("UniDriveVLANativePlanner.predict_action requires at least one example")
        context, command_indices = self._encode(examples)
        prediction = self.planning_head(context, command_indices)
        return {
            "normalized_actions": prediction["trajectory"].float().detach().cpu().numpy().astype(np.float32),
            "mode_scores": prediction["mode_scores"].float().detach().cpu().numpy().astype(np.float32),
        }
