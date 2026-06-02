"""StarVLA-native OneVL compatibility components.

This module captures the public OneVL contract that can run through the
canonical manifest path: visual latent tokens, language latent tokens, optional
auxiliary supervision for text reasoning and future visual tokens, and
trajectory answer parsing. It is not a drop-in Qwen3-VL/ms-swift checkpoint
implementation.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from starVLA.model.modules.camera_tokenizer import CameraTokenizer
from starVLA.model.modules.onevl_upstream import (
    END_LATENT_TOKEN,
    END_LATENT_VIS_TOKEN,
    LATENT_TOKEN,
    LATENT_VIS_TOKEN,
    START_LATENT_TOKEN,
    START_LATENT_VIS_TOKEN,
    LatentCoTConfig,
    onevl_latent_prefix,
    response_to_traj,
)
from starVLA.model.modules.scene_encoder import DrivingSceneEncoder
from starVLA.model.modules.trajectory_head import TrajectoryHead


ONEVL_VISUAL_LATENT_TOKEN = LATENT_VIS_TOKEN
ONEVL_VISUAL_LATENT_START = START_LATENT_VIS_TOKEN
ONEVL_VISUAL_LATENT_END = END_LATENT_VIS_TOKEN
ONEVL_LANGUAGE_LATENT_TOKEN = LATENT_TOKEN
ONEVL_LANGUAGE_LATENT_START = START_LATENT_TOKEN
ONEVL_LANGUAGE_LATENT_END = END_LATENT_TOKEN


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


def format_onevl_latent_prefix(*, num_language_latents: int = 2, num_visual_latents: int = 4) -> str:
    """Return the upstream OneVL assistant latent prefix."""

    return onevl_latent_prefix(
        LatentCoTConfig(c_thought=num_language_latents, c_thought_visual=num_visual_latents)
    )


def parse_onevl_trajectory_text(
    response: str,
    *,
    expected_horizon: int | None = None,
    action_dim: int | None = None,
) -> np.ndarray:
    """Parse a OneVL `<answer>` trajectory string using the upstream parser."""

    parsed = response_to_traj(response)
    if not parsed:
        raise ValueError("OneVL response does not contain trajectory points")

    points = parsed
    width = action_dim or max(len(point) for point in points)
    if width <= 0:
        raise ValueError("action_dim must be positive")
    trajectory = np.zeros((len(points), width), dtype=np.float32)
    for index, point in enumerate(points):
        trajectory[index, : min(width, len(point))] = point[:width]
    if expected_horizon is not None and trajectory.shape[0] != expected_horizon:
        raise ValueError(f"expected {expected_horizon} OneVL points, got {trajectory.shape[0]}")
    return trajectory


def onevl_prompt_from_example(example: Mapping[str, Any], *, answer_horizon: int = 8) -> str:
    """Build a NAVSIM-style OneVL prompt from a canonical batch example."""

    state = np.asarray(example.get("state", np.zeros((1, 3), dtype=np.float32)), dtype=np.float32).reshape(-1)
    velocity = state[0] if state.size >= 1 else 0.0
    acceleration = state[1] if state.size >= 2 else 0.0
    command = str(example.get("lang", "") or _window_metadata(example).get("command", "MOVE FORWARD"))
    history = _window_metadata(example).get("historical_trajectory", "")
    history_text = str(history) if history else "not provided"
    return (
        f"<image> is the front view. Command: {command}. "
        f"Velocity: [{velocity:.2f}, 0.00]. Acceleration: [{acceleration:.2f}, 0.00]. "
        f"Historical trajectory: {history_text}. Output the reasoning in <think></think> "
        f"and the predicted trajectory in <answer></answer>. For the content in "
        f"<answer></answer>, only generate exactly {answer_horizon} future waypoints."
    )


def _window_metadata(example: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = example.get("metadata", {})
    if isinstance(metadata, Mapping):
        window = metadata.get("window", {})
        if isinstance(window, Mapping):
            return window
    return {}


def _world_targets(example: Mapping[str, Any]) -> Mapping[str, Any]:
    targets = example.get("world_targets", {})
    return targets if isinstance(targets, Mapping) else {}


def _first_text(sources: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> str:
    for source in sources:
        for key in keys:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def onevl_auxiliary_targets(example: Mapping[str, Any]) -> dict[str, str]:
    """Extract public OneVL auxiliary targets from canonical metadata."""

    metadata = _window_metadata(example)
    world_targets = _world_targets(example)
    return {
        "language_cot": _first_text(
            (world_targets, metadata, example),
            ("onevl_language_cot", "language_cot", "think_steps", "reasoning_text"),
        ),
        "future_image_tokens": _first_text(
            (world_targets, metadata, example),
            ("onevl_future_image_tokens", "future_image_tokens", "visual_tokens"),
        ),
    }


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


def _text_hash_features(texts: Sequence[str], *, dim: int, device: torch.device) -> torch.Tensor:
    rows: list[np.ndarray] = []
    for text in texts:
        chunks: list[bytes] = []
        counter = 0
        encoded = text.encode("utf-8", errors="ignore")
        while sum(len(chunk) for chunk in chunks) < dim:
            counter_bytes = counter.to_bytes(4, "little", signed=False)
            chunks.append(hashlib.blake2b(counter_bytes + encoded, digest_size=32).digest())
            counter += 1
        raw = b"".join(chunks)[:dim]
        values = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        rows.append((values / 127.5) - 1.0)
    return torch.as_tensor(np.stack(rows), dtype=torch.float32, device=device)


def _masked_aux_loss(prediction: torch.Tensor, texts: Sequence[str]) -> torch.Tensor:
    available = torch.as_tensor([bool(text) for text in texts], dtype=torch.bool, device=prediction.device)
    if not bool(available.any()):
        return prediction.sum() * 0.0
    target = _text_hash_features(texts, dim=prediction.shape[-1], device=prediction.device)
    return F.mse_loss(prediction[available], target[available])


class OneVLLatentQueryBank(nn.Module):
    """Visual and language latent tokens matching the OneVL public prompt."""

    def __init__(self, context_dim: int, *, num_language_latents: int = 2, num_visual_latents: int = 4) -> None:
        super().__init__()
        if context_dim <= 0:
            raise ValueError("context_dim must be positive")
        if num_language_latents < 0 or num_visual_latents < 0:
            raise ValueError("OneVL latent counts must be non-negative")
        self.num_language_latents = int(num_language_latents)
        self.num_visual_latents = int(num_visual_latents)
        self.language_latents = nn.Parameter(torch.zeros(1, self.num_language_latents, context_dim))
        self.visual_latents = nn.Parameter(torch.zeros(1, self.num_visual_latents, context_dim))

    @property
    def prefix(self) -> str:
        return format_onevl_latent_prefix(
            num_language_latents=self.num_language_latents,
            num_visual_latents=self.num_visual_latents,
        )

    def forward(self, batch_size: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        parts = []
        if self.num_visual_latents:
            parts.append(self.visual_latents.to(device=device, dtype=dtype).expand(batch_size, -1, -1))
        if self.num_language_latents:
            parts.append(self.language_latents.to(device=device, dtype=dtype).expand(batch_size, -1, -1))
        return torch.cat(parts, dim=1) if parts else None


class OneVLNativePlanner(nn.Module):
    """CPU-safe StarVLA-native OneVL compatibility planner."""

    reproduction_status = "onevl-native-dual-latent-aux-smoke"

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        framework_cfg = _framework_cfg(cfg)
        self.action_horizon = int(_cfg_get(framework_cfg, "action_horizon", 3))
        self.action_dim = int(_cfg_get(framework_cfg, "action_dim", 6))
        self.context_dim = int(_cfg_get(framework_cfg, "context_dim", 32))
        self.num_language_latents = int(_cfg_get(framework_cfg, "num_language_latents", 2))
        self.num_visual_latents = int(_cfg_get(framework_cfg, "num_visual_latents", 4))
        self.language_aux_loss_weight = float(_cfg_get(framework_cfg, "language_aux_loss_weight", 0.1))
        self.visual_aux_loss_weight = float(_cfg_get(framework_cfg, "visual_aux_loss_weight", 0.1))
        if min(self.action_horizon, self.action_dim, self.context_dim) <= 0:
            raise ValueError("OneVL action/context dimensions must be positive")

        self.camera_tokenizer = CameraTokenizer(output_dim=self.context_dim)
        self.latent_queries = OneVLLatentQueryBank(
            self.context_dim,
            num_language_latents=self.num_language_latents,
            num_visual_latents=self.num_visual_latents,
        )
        self.scene_encoder = DrivingSceneEncoder(context_dim=self.context_dim)
        self.trajectory_head = TrajectoryHead(
            context_dim=self.context_dim,
            action_horizon=self.action_horizon,
            action_dim=self.action_dim,
        )
        self.language_aux_head = nn.Sequential(
            nn.Linear(self.context_dim, self.context_dim),
            nn.GELU(),
            nn.Linear(self.context_dim, self.context_dim),
        )
        self.visual_aux_head = nn.Sequential(
            nn.Linear(self.context_dim, self.context_dim),
            nn.GELU(),
            nn.Linear(self.context_dim, self.context_dim),
        )
        self.register_buffer(
            "action_loss_weights",
            _action_loss_weights(_cfg_get(framework_cfg, "action_loss_weights"), self.action_dim),
            persistent=False,
        )

    @property
    def onevl_latent_prefix(self) -> str:
        return self.latent_queries.prefix

    def _context(self, examples: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        images = _image_batch(examples).to(next(self.parameters()).device)
        camera_tokens = self.camera_tokenizer(images)
        latent_tokens = self.latent_queries(
            camera_tokens.shape[0],
            device=camera_tokens.device,
            dtype=camera_tokens.dtype,
        )
        encoded = self.scene_encoder(
            camera_tokens=camera_tokens,
            ego_history=_ego_history(examples).to(camera_tokens.device),
            world_tokens=latent_tokens,
        )
        return encoded["pooled_context"]

    def forward(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        if not examples:
            raise ValueError("OneVLNativePlanner.forward requires at least one example")
        context = self._context(examples)
        target, mask = _targets(examples)
        target = target.to(context.device)
        mask = mask.to(context.device)
        prediction = self.trajectory_head(context)
        if target.shape[1] < prediction.shape[1] or target.shape[2] < prediction.shape[2]:
            raise ValueError(
                "OneVL target is shorter than configured prediction shape: "
                f"{tuple(target.shape)} vs {tuple(prediction.shape)}"
            )
        target = target[:, : prediction.shape[1], : prediction.shape[2]]
        mask = mask[:, : prediction.shape[1]]
        trajectory_loss = self.trajectory_head.loss(
            prediction,
            target,
            mask,
            loss_weights=self.action_loss_weights,
        )
        aux_targets = [onevl_auxiliary_targets(example) for example in examples]
        language_aux_loss = _masked_aux_loss(
            self.language_aux_head(context),
            [target_row["language_cot"] for target_row in aux_targets],
        )
        visual_aux_loss = _masked_aux_loss(
            self.visual_aux_head(context),
            [target_row["future_image_tokens"] for target_row in aux_targets],
        )
        action_loss = (
            trajectory_loss
            + self.language_aux_loss_weight * language_aux_loss
            + self.visual_aux_loss_weight * visual_aux_loss
        )
        return {
            "action_loss": action_loss,
            "trajectory_loss": trajectory_loss,
            "language_aux_loss": language_aux_loss,
            "visual_aux_loss": visual_aux_loss,
        }

    def predict_action(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        if not examples:
            raise ValueError("OneVLNativePlanner.predict_action requires at least one example")
        prediction = self.trajectory_head(self._context(examples)).float().detach().cpu().numpy().astype(np.float32)
        return {"normalized_actions": prediction}
