"""Small camera tokenizer for autonomous-driving model smokes."""

from __future__ import annotations

import torch
from torch import nn


class CameraTokenizer(nn.Module):
    """Convert image tensors into one token per camera.

    Inputs may be `[B, C, H, W]` or `[B, N, C, H, W]`. Outputs are always
    `[B, N, output_dim]`.
    """

    def __init__(self, output_dim: int, image_channels: int = 3) -> None:
        super().__init__()
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")
        self.output_dim = int(output_dim)
        self.encoder = nn.Sequential(nn.Linear(image_channels, output_dim), nn.GELU(), nn.Linear(output_dim, output_dim))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim == 4:
            images = images.unsqueeze(1)
        if images.ndim != 5:
            raise ValueError(f"images must have shape [B, C, H, W] or [B, N, C, H, W], got {tuple(images.shape)}")
        batch, cameras, channels, height, width = images.shape
        reference = next(self.encoder.parameters())
        images = images.to(device=reference.device, dtype=reference.dtype)
        flat = images.reshape(batch * cameras, channels, height, width)
        tokens = self.encoder(flat.mean(dim=(-2, -1)))
        return tokens.reshape(batch, cameras, self.output_dim)
