"""Small diffusion-style trajectory denoising head."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DiffusionTrajectoryHead(nn.Module):
    """Predict noise for trajectory diffusion or flow-matching planner smokes."""

    def __init__(
        self,
        context_dim: int,
        action_horizon: int,
        action_dim: int = 6,
        num_diffusion_steps: int = 100,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if context_dim <= 0 or action_horizon <= 0 or action_dim <= 0 or num_diffusion_steps <= 0:
            raise ValueError("context/action dimensions and num_diffusion_steps must be positive")
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.num_diffusion_steps = int(num_diffusion_steps)
        hidden = int(hidden_dim or context_dim)
        self.timestep_embed = nn.Embedding(self.num_diffusion_steps, hidden)
        self.net = nn.Sequential(
            nn.Linear(context_dim + hidden + self.action_horizon * self.action_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.action_horizon * self.action_dim),
        )
        betas = torch.linspace(1e-4, 0.02, self.num_diffusion_steps)
        alphas = 1.0 - betas
        self.register_buffer("alpha_bars", torch.cumprod(alphas, dim=0), persistent=False)

    def add_noise(
        self,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if actions.ndim != 3 or actions.shape[1:] != (self.action_horizon, self.action_dim):
            raise ValueError(f"actions must have shape [B, {self.action_horizon}, {self.action_dim}]")
        if timesteps.shape != (actions.shape[0],):
            raise ValueError("timesteps must have shape [B]")
        noise = torch.randn_like(actions) if noise is None else noise.to(device=actions.device, dtype=actions.dtype)
        alpha_bar = self.alpha_bars[timesteps.to(actions.device)].to(dtype=actions.dtype).view(-1, 1, 1)
        noisy = alpha_bar.sqrt() * actions + (1.0 - alpha_bar).sqrt() * noise
        return noisy, noise

    def forward(
        self,
        pooled_context: torch.Tensor,
        target_actions: torch.Tensor,
        *,
        mask: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if timesteps is None:
            timesteps = torch.randint(
                low=0,
                high=self.num_diffusion_steps,
                size=(target_actions.shape[0],),
                device=target_actions.device,
            )
        target_actions = target_actions.to(device=pooled_context.device, dtype=pooled_context.dtype)
        noisy, target_noise = self.add_noise(target_actions, timesteps, noise=noise)
        time_token = self.timestep_embed(timesteps.to(pooled_context.device))
        time_token = time_token.to(dtype=pooled_context.dtype)
        flat_noisy = noisy.to(pooled_context.device).reshape(noisy.shape[0], -1)
        pred = self.net(torch.cat([pooled_context, time_token, flat_noisy], dim=-1))
        pred_noise = pred.reshape(noisy.shape[0], self.action_horizon, self.action_dim)
        mask_3d = mask.to(dtype=torch.bool, device=pred_noise.device).unsqueeze(-1)
        loss = F.mse_loss(
            pred_noise.masked_select(mask_3d),
            target_noise.to(device=pred_noise.device, dtype=pred_noise.dtype).masked_select(mask_3d),
        )
        return {
            "diffusion_loss": loss,
            "pred_noise": pred_noise,
            "noisy_actions": noisy,
        }
