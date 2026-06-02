"""Dynamic-agent tokenizer for driving scene context."""

from __future__ import annotations

import torch
from torch import nn


class AgentTokenizer(nn.Module):
    """Encode tracked boxes and velocities into one aggregate agent token."""

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")
        self.output_dim = int(output_dim)
        self.agent_mlp = nn.Sequential(nn.Linear(7, output_dim), nn.GELU(), nn.Linear(output_dim, output_dim))

    def forward(
        self,
        boxes_xy_yaw_lw: torch.Tensor,
        velocities_xy: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if boxes_xy_yaw_lw.ndim != 3 or boxes_xy_yaw_lw.shape[-1] != 5:
            raise ValueError(f"boxes_xy_yaw_lw must have shape [B, A, 5], got {tuple(boxes_xy_yaw_lw.shape)}")
        if velocities_xy.ndim != 3 or velocities_xy.shape[-1] != 2:
            raise ValueError(f"velocities_xy must have shape [B, A, 2], got {tuple(velocities_xy.shape)}")
        if boxes_xy_yaw_lw.shape[:2] != velocities_xy.shape[:2]:
            raise ValueError("boxes_xy_yaw_lw and velocities_xy must share batch and agent dimensions")

        features = torch.cat([boxes_xy_yaw_lw, velocities_xy], dim=-1)
        tokens = self.agent_mlp(features)
        if mask is None:
            pooled = tokens.mean(dim=1)
        else:
            weights = mask.to(dtype=tokens.dtype, device=tokens.device).unsqueeze(-1)
            denom = weights.sum(dim=1).clamp_min(1.0)
            pooled = (tokens * weights).sum(dim=1) / denom
        return pooled.unsqueeze(1)
