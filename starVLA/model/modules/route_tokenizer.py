"""Route and map polyline tokenizer for driving scene context."""

from __future__ import annotations

import torch
from torch import nn


class RouteTokenizer(nn.Module):
    """Encode an ego-frame route polyline into a single context token."""

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")
        self.output_dim = int(output_dim)
        self.point_mlp = nn.Sequential(nn.Linear(2, output_dim), nn.GELU(), nn.Linear(output_dim, output_dim))

    def forward(self, route_xy: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if route_xy.ndim != 3 or route_xy.shape[-1] != 2:
            raise ValueError(f"route_xy must have shape [B, P, 2], got {tuple(route_xy.shape)}")
        reference = next(self.point_mlp.parameters())
        route_xy = route_xy.to(device=reference.device, dtype=reference.dtype)
        point_tokens = self.point_mlp(route_xy)
        if mask is None:
            pooled = point_tokens.mean(dim=1)
        else:
            weights = mask.to(dtype=point_tokens.dtype, device=point_tokens.device).unsqueeze(-1)
            denom = weights.sum(dim=1).clamp_min(1.0)
            pooled = (point_tokens * weights).sum(dim=1) / denom
        return pooled.unsqueeze(1)
