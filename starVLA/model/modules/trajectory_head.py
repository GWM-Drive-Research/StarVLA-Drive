"""Trajectory prediction heads for native driving frameworks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TrajectoryHead(nn.Module):
    """Predict ego-frame future trajectories from a pooled scene context."""

    def __init__(
        self,
        context_dim: int,
        action_horizon: int,
        action_dim: int = 6,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if context_dim <= 0 or action_horizon <= 0 or action_dim <= 0:
            raise ValueError("context_dim, action_horizon, and action_dim must be positive")
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        hidden = int(hidden_dim or context_dim)
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.action_horizon * self.action_dim),
        )

    def forward(self, pooled_context: torch.Tensor) -> torch.Tensor:
        if pooled_context.ndim != 2:
            raise ValueError(f"pooled_context must have shape [B, C], got {tuple(pooled_context.shape)}")
        output = self.net(pooled_context)
        return output.reshape(pooled_context.shape[0], self.action_horizon, self.action_dim)

    @staticmethod
    def loss(
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        loss_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if prediction.shape != target.shape:
            raise ValueError(f"prediction and target shape mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}")
        if mask.shape != prediction.shape[:2]:
            raise ValueError(f"mask must have shape [B, T], got {tuple(mask.shape)}")
        target = target.to(device=prediction.device, dtype=prediction.dtype)
        mask_3d = mask.to(dtype=torch.bool, device=prediction.device).unsqueeze(-1)
        if loss_weights is None:
            return F.mse_loss(prediction.masked_select(mask_3d), target.masked_select(mask_3d))

        weights = loss_weights.to(device=prediction.device, dtype=prediction.dtype)
        if weights.ndim != 1 or weights.shape[0] != prediction.shape[-1]:
            raise ValueError(f"loss_weights must have shape [{prediction.shape[-1]}], got {tuple(weights.shape)}")
        weights_3d = weights.view(1, 1, -1)
        mask_f = mask_3d.to(dtype=prediction.dtype)
        squared = (prediction - target).pow(2)
        denom = (mask_f * weights_3d).sum().clamp_min(torch.finfo(prediction.dtype).eps)
        return (squared * mask_f * weights_3d).sum() / denom
