"""Lane/map tokenizer for driving scene context."""

from __future__ import annotations

import torch
from torch import nn


class MapTokenizer(nn.Module):
    """Encode lane polylines into one aggregate map token."""

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")
        self.output_dim = int(output_dim)
        self.point_mlp = nn.Sequential(nn.Linear(2, output_dim), nn.GELU(), nn.Linear(output_dim, output_dim))

    def forward(self, lane_polylines_xy: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if lane_polylines_xy.ndim != 4 or lane_polylines_xy.shape[-1] != 2:
            raise ValueError(f"lane_polylines_xy must have shape [B, L, P, 2], got {tuple(lane_polylines_xy.shape)}")
        batch, lanes, points, _ = lane_polylines_xy.shape
        point_tokens = self.point_mlp(lane_polylines_xy.reshape(batch, lanes * points, 2))
        if mask is None:
            pooled = point_tokens.mean(dim=1)
        else:
            flat_mask = mask.reshape(batch, lanes * points).to(dtype=point_tokens.dtype, device=point_tokens.device)
            weights = flat_mask.unsqueeze(-1)
            denom = weights.sum(dim=1).clamp_min(1.0)
            pooled = (point_tokens * weights).sum(dim=1) / denom
        return pooled.unsqueeze(1)
