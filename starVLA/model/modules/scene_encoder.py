"""Tensor-only driving scene encoder primitives."""

from __future__ import annotations

import torch
from torch import nn


class DrivingSceneEncoder(nn.Module):
    """Fuse camera, route, agent, ego, and optional world tokens."""

    def __init__(self, context_dim: int) -> None:
        super().__init__()
        if context_dim <= 0:
            raise ValueError("context_dim must be positive")
        self.context_dim = int(context_dim)
        self.ego_mlp = nn.Sequential(nn.Linear(3, context_dim), nn.GELU(), nn.Linear(context_dim, context_dim))
        self.norm = nn.Identity()

    def _ego_token(
        self,
        ego_history: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if ego_history is None:
            return torch.zeros(batch_size, 1, self.context_dim, device=device, dtype=dtype)
        if ego_history.ndim != 3 or ego_history.shape[-1] != 3:
            raise ValueError(f"ego_history must have shape [B, H, 3], got {tuple(ego_history.shape)}")
        return self.ego_mlp(ego_history.to(device=device, dtype=dtype)).mean(dim=1, keepdim=True)

    def forward(
        self,
        *,
        camera_tokens: torch.Tensor,
        route_tokens: torch.Tensor | None = None,
        agent_tokens: torch.Tensor | None = None,
        ego_history: torch.Tensor | None = None,
        world_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if camera_tokens.ndim != 3 or camera_tokens.shape[-1] != self.context_dim:
            raise ValueError(
                f"camera_tokens must have shape [B, N, {self.context_dim}], got {tuple(camera_tokens.shape)}"
            )
        batch_size = camera_tokens.shape[0]
        device = camera_tokens.device
        dtype = camera_tokens.dtype
        parts = [camera_tokens, self._ego_token(ego_history, batch_size, device, dtype)]
        token_groups = (
            ("route_tokens", route_tokens),
            ("agent_tokens", agent_tokens),
            ("world_tokens", world_tokens),
        )
        for name, tokens in token_groups:
            if tokens is None:
                continue
            if tokens.ndim != 3 or tokens.shape[0] != batch_size or tokens.shape[-1] != self.context_dim:
                raise ValueError(f"{name} must have shape [B, N, {self.context_dim}], got {tuple(tokens.shape)}")
            parts.append(tokens.to(device=device, dtype=dtype))
        context_tokens = self.norm(torch.cat(parts, dim=1))
        return {
            "context_tokens": context_tokens,
            "pooled_context": context_tokens.mean(dim=1),
        }
