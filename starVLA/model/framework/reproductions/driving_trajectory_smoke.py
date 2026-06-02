"""CPU-safe trajectory smoke framework for canonical driving manifests.

This is not a benchmark algorithm. It is the smallest registered framework that
proves a `CanonicalDrivingWindow` manifest batch can enter the StarVLA model
registry, produce an action loss, and update trainable parameters.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.tools import FRAMEWORK_REGISTRY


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


@FRAMEWORK_REGISTRY.register("DrivingTrajectorySmoke")
class DrivingTrajectorySmoke(baseframework):
    """Minimal trainable trajectory predictor for manifest trainability gates."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        framework_cfg = _framework_cfg(cfg)
        self.action_horizon = int(_cfg_get(framework_cfg, "action_horizon", 3))
        self.action_dim = int(_cfg_get(framework_cfg, "action_dim", 6))
        if self.action_horizon <= 0:
            raise ValueError("framework.action_horizon must be positive")
        if self.action_dim <= 0:
            raise ValueError("framework.action_dim must be positive")
        self.trajectory = torch.nn.Parameter(torch.zeros(self.action_horizon, self.action_dim))

    def _prediction(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.trajectory.to(device).unsqueeze(0).expand(batch_size, -1, -1)

    @staticmethod
    def _targets(examples: Sequence[Mapping[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        actions = torch.as_tensor(np.stack([np.asarray(example["action"], dtype=np.float32) for example in examples]))
        mask_arrays = [
            np.asarray(example.get("action_mask", np.ones(example["action"].shape[0])), dtype=np.bool_)
            for example in examples
        ]
        masks = torch.as_tensor(np.stack(mask_arrays))
        return actions, masks

    def forward(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, torch.Tensor]:
        del kwargs
        if not examples:
            raise ValueError("DrivingTrajectorySmoke.forward requires at least one example")
        target, mask = self._targets(examples)
        device = self.trajectory.device
        target = target.to(device=device, dtype=self.trajectory.dtype)
        mask = mask.to(device=device).unsqueeze(-1)
        prediction = self._prediction(target.shape[0], device)
        loss = F.mse_loss(prediction.masked_select(mask), target.masked_select(mask))
        return {"action_loss": loss}

    def predict_action(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, np.ndarray]:
        del kwargs
        if not examples:
            raise ValueError("DrivingTrajectorySmoke.predict_action requires at least one example")
        prediction = self._prediction(len(examples), self.trajectory.device).detach().cpu().numpy().astype(np.float32)
        return {"normalized_actions": prediction}


@FRAMEWORK_REGISTRY.register("DrivingPretrainingSmoke")
class DrivingPretrainingSmoke(baseframework):
    """Minimal world/perception pretraining gate for non-trajectory P2 data.

    This framework intentionally does not consume trajectory supervision. It
    exists to prove that pretraining-only canonical windows can enter the
    StarVLA training loop without being counted as action-planning SOTA.
    """

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        framework_cfg = _framework_cfg(cfg)
        self.action_horizon = int(_cfg_get(framework_cfg, "action_horizon", 1))
        self.action_dim = int(_cfg_get(framework_cfg, "action_dim", 6))
        if self.action_horizon <= 0:
            raise ValueError("framework.action_horizon must be positive")
        if self.action_dim <= 0:
            raise ValueError("framework.action_dim must be positive")
        self.pretraining_scalar = torch.nn.Parameter(torch.zeros(()))

    @staticmethod
    def _pretraining_targets(examples: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        values = []
        for example in examples:
            payload = {
                "world_targets": example.get("world_targets", {}),
                "pretraining_task": example.get("pretraining_task", ""),
                "trainability_scope": example.get("trainability_scope", ""),
            }
            encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            values.append(max(len(encoded), 1) / 100.0)
        return torch.tensor(values, dtype=torch.float32)

    def forward(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, torch.Tensor]:
        del kwargs
        if not examples:
            raise ValueError("DrivingPretrainingSmoke.forward requires at least one example")
        target = self._pretraining_targets(examples).to(
            device=self.pretraining_scalar.device,
            dtype=self.pretraining_scalar.dtype,
        )
        prediction = self.pretraining_scalar.expand_as(target)
        loss = F.mse_loss(prediction, target)
        return {"action_loss": loss, "pretraining_loss": loss}

    def predict_action(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, np.ndarray]:
        del kwargs
        if not examples:
            raise ValueError("DrivingPretrainingSmoke.predict_action requires at least one example")
        first_action = np.asarray(examples[0].get("action", np.zeros((self.action_horizon, self.action_dim))))
        horizon, action_dim = int(first_action.shape[0]), int(first_action.shape[1])
        prediction = np.zeros((len(examples), horizon, action_dim), dtype=np.float32)
        return {"normalized_actions": prediction}
