"""Drive-JEPA proposal-centric planner primitives.

The module keeps the core structure of the upstream Apache-2.0 Drive-JEPA
planner while removing NAVSIM/nuPlan runtime dependencies from StarVLA's public
manifest smoke path:

- query features are initialized per waypoint/proposal;
- repeated trajectory refiners decode proposals and refresh query features;
- a proposal scorer selects the final trajectory.

Upstream reference:
https://github.com/linhanwang/Drive-JEPA
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class DriveJEPAConfig:
    """CPU-safe subset of the upstream Drive-JEPA config."""

    action_horizon: int = 8
    action_dim: int = 3
    context_dim: int = 256
    proposal_num: int = 32
    ref_num: int = 4
    score_num: int = 6
    tf_d_ffn: int = 1024
    tf_num_head: int = 8
    tf_dropout: float = 0.0
    trajectory_weight: float = 1.0
    score_weight: float = 1.0
    mtd_weight: float = 0.5
    inter_weight: float = 0.0
    prev_weight: float = 0.1

    def __post_init__(self) -> None:
        positive_fields = {
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "context_dim": self.context_dim,
            "proposal_num": self.proposal_num,
            "ref_num": self.ref_num,
            "score_num": self.score_num,
            "tf_d_ffn": self.tf_d_ffn,
            "tf_num_head": self.tf_num_head,
        }
        for name, value in positive_fields.items():
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.context_dim % self.tf_num_head != 0:
            raise ValueError("context_dim must be divisible by tf_num_head")


class DriveJEPAMLP(nn.Module):
    """MLP layout adapted from upstream `bevformer/transformer_decoder.py`.

    The upstream MLP uses LayerNorm. This CPU-safe variant avoids LayerNorm
    because the local Python 3.14 torch wheel segfaults in that kernel.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.mlp(inputs)


class DriveJEPATrajectoryRefiner(nn.Module):
    """Decode proposal trajectories and refine query features against scene tokens."""

    def __init__(self, config: DriveJEPAConfig) -> None:
        super().__init__()
        self.config = config
        self.traj_decoder = DriveJEPAMLP(config.context_dim, config.tf_d_ffn, config.action_dim)
        self.proposal_encoder = nn.Linear(config.action_dim, config.context_dim)
        self.query_proj = nn.Linear(config.context_dim, config.context_dim)
        self.key_proj = nn.Linear(config.context_dim, config.context_dim)
        self.value_proj = nn.Linear(config.context_dim, config.context_dim)
        self.out_proj = nn.Linear(config.context_dim, config.context_dim)
        self.ffn = nn.Sequential(
            nn.Linear(config.context_dim, config.tf_d_ffn),
            nn.ReLU(inplace=True),
            nn.Dropout(config.tf_dropout),
            nn.Linear(config.tf_d_ffn, config.context_dim),
        )

    def forward(self, proposal_features: torch.Tensor, scene_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if proposal_features.ndim != 3:
            raise ValueError(f"proposal_features must have shape [B, P*T, C], got {tuple(proposal_features.shape)}")
        if scene_tokens.ndim != 3:
            raise ValueError(f"scene_tokens must have shape [B, N, C], got {tuple(scene_tokens.shape)}")
        batch_size = proposal_features.shape[0]
        expected_tokens = self.config.proposal_num * self.config.action_horizon
        if proposal_features.shape[1] != expected_tokens:
            raise ValueError(f"proposal_features must contain {expected_tokens} query tokens")
        if proposal_features.shape[-1] != self.config.context_dim or scene_tokens.shape[-1] != self.config.context_dim:
            raise ValueError("proposal_features and scene_tokens must use config.context_dim")

        proposals = self.traj_decoder(proposal_features).reshape(
            batch_size,
            self.config.proposal_num,
            self.config.action_horizon,
            self.config.action_dim,
        )
        proposal_delta = self.proposal_encoder(proposals).reshape(batch_size, expected_tokens, self.config.context_dim)
        query = proposal_features + proposal_delta
        q = self.query_proj(query)
        scene_context = (self.key_proj(scene_tokens) + self.value_proj(scene_tokens)).mean(dim=1, keepdim=True)
        refined_features = query + self.out_proj(torch.tanh(q + scene_context))
        refined_features = refined_features + self.ffn(refined_features)
        return refined_features, proposals


class DriveJEPAScorer(nn.Module):
    """Proposal scorer adapted from upstream `score_module/scorer.py`."""

    def __init__(self, config: DriveJEPAConfig) -> None:
        super().__init__()
        self.config = config
        self.pred_score = DriveJEPAMLP(config.context_dim, config.tf_d_ffn, config.score_num)

    def forward(self, proposal_features: torch.Tensor) -> torch.Tensor:
        batch_size = proposal_features.shape[0]
        proposal_feature = proposal_features.reshape(
            batch_size,
            self.config.proposal_num,
            self.config.action_horizon,
            self.config.context_dim,
        ).amax(dim=2)
        return self.pred_score(proposal_feature).reshape(batch_size, self.config.proposal_num, self.config.score_num)


class DriveJEPANuScenesModel(nn.Module):
    """Drive-JEPA core that consumes StarVLA canonical scene tokens."""

    def __init__(self, config: DriveJEPAConfig) -> None:
        super().__init__()
        self.config = config
        self.ego_encoding = nn.Linear(11, config.context_dim)
        self.init_feature = nn.Embedding(config.proposal_num * config.action_horizon, config.context_dim)
        self.refiners = nn.ModuleList([DriveJEPATrajectoryRefiner(config) for _ in range(config.ref_num)])
        self.scorer = DriveJEPAScorer(config)

    def forward(self, *, scene_tokens: torch.Tensor, ego_status: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        if ego_status.ndim != 2 or ego_status.shape[-1] != 11:
            raise ValueError(f"ego_status must have shape [B, 11], got {tuple(ego_status.shape)}")
        if scene_tokens.ndim != 3 or scene_tokens.shape[-1] != self.config.context_dim:
            raise ValueError(
                f"scene_tokens must have shape [B, N, {self.config.context_dim}], got {tuple(scene_tokens.shape)}"
            )
        batch_size = scene_tokens.shape[0]
        ego_feature = self.ego_encoding(ego_status.to(device=scene_tokens.device, dtype=scene_tokens.dtype)).unsqueeze(1)
        proposal_features = ego_feature + self.init_feature.weight.unsqueeze(0).to(
            device=scene_tokens.device,
            dtype=scene_tokens.dtype,
        )

        proposal_list: list[torch.Tensor] = []
        for refiner in self.refiners:
            proposal_features, proposals = refiner(proposal_features, scene_tokens)
            proposal_list.append(proposals)

        proposals = proposal_list[-1]
        pred_logit = self.scorer(proposal_features)
        proposal_scores = torch.sigmoid(pred_logit[..., -1])
        selected = torch.argmax(proposal_scores, dim=1)
        trajectory = proposals[torch.arange(batch_size, device=proposals.device), selected]
        return {
            "proposals": proposals,
            "proposal_list": proposal_list,
            "pred_logit": pred_logit,
            "proposal_scores": proposal_scores,
            "trajectory": trajectory,
        }


def proposal_target_distances(
    proposals: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Return mean L1 distance per proposal against the target trajectory."""

    if proposals.ndim != 4:
        raise ValueError(f"proposals must have shape [B, P, T, D], got {tuple(proposals.shape)}")
    if target.shape != (proposals.shape[0], proposals.shape[2], proposals.shape[3]):
        raise ValueError(f"target shape mismatch: {tuple(target.shape)} vs proposals {tuple(proposals.shape)}")
    if mask.shape != target.shape[:2]:
        raise ValueError(f"mask must have shape [B, T], got {tuple(mask.shape)}")
    mask_f = mask.to(device=proposals.device, dtype=proposals.dtype).unsqueeze(1).unsqueeze(-1)
    denom = (mask_f.sum(dim=(2, 3)) * proposals.shape[-1]).clamp_min(torch.finfo(proposals.dtype).eps)
    return ((proposals - target.unsqueeze(1)).abs() * mask_f).sum(dim=(2, 3)) / denom


def proposal_score_loss(pred_logit: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
    """Train proposal score logits to rank low-distance proposals higher."""

    if pred_logit.ndim != 3:
        raise ValueError(f"pred_logit must have shape [B, P, S], got {tuple(pred_logit.shape)}")
    score_targets = torch.exp(-distances.detach()).clamp(0.0, 1.0)
    return (torch.sigmoid(pred_logit[..., -1]) - score_targets).pow(2).mean()


def proposal_diversity_loss(proposals: torch.Tensor) -> torch.Tensor:
    """Negative nearest-neighbor distance, matching upstream's diversity regularizer sign."""

    if proposals.shape[1] <= 1:
        return proposals.sum() * 0.0
    distances = torch.linalg.norm(proposals[:, :, None] - proposals[:, None], dim=-1, ord=1).mean(dim=-1)
    eye = torch.eye(proposals.shape[1], device=proposals.device, dtype=torch.bool).unsqueeze(0)
    distances = distances.masked_fill(eye, torch.finfo(proposals.dtype).max)
    return -distances.amin(dim=1).amin(dim=1).mean()


def multimodal_distillation_loss(
    proposals: torch.Tensor,
    pseudo_proposals: torch.Tensor | None,
    pseudo_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Distill simulator/anchor proposals when a canonical sample provides them."""

    if pseudo_proposals is None or pseudo_mask is None or pseudo_proposals.shape[1] == 0:
        return proposals.sum() * 0.0
    if pseudo_proposals.ndim != 4 or pseudo_proposals.shape[0] != proposals.shape[0]:
        raise ValueError("pseudo_proposals must have shape [B, K, T, D]")
    diff = torch.linalg.norm(proposals[:, :, None] - pseudo_proposals[:, None], dim=-1, ord=1).mean(dim=-1)
    per_pseudo = diff.amin(dim=1)
    mask = pseudo_mask.to(device=proposals.device, dtype=proposals.dtype)
    denom = mask.sum().clamp_min(torch.finfo(proposals.dtype).eps)
    return (per_pseudo * mask).sum() / denom
