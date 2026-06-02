"""CPU-safe autonomous-driving algorithm skeletons registered in StarVLA.

These classes are StarVLA-native compatibility skeletons, not faithful
paper-scale reproductions. They make every key algorithm family buildable,
trainable, and testable against the canonical manifest contract before heavier
official backbones, checkpoints, or benchmark dependencies are introduced.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.camera_tokenizer import CameraTokenizer
from starVLA.model.modules.drive_jepa import (
    DriveJEPAConfig,
    DriveJEPANuScenesModel,
    multimodal_distillation_loss,
    proposal_diversity_loss,
    proposal_score_loss,
    proposal_target_distances,
)
from starVLA.model.modules.diffusion_trajectory_head import DiffusionTrajectoryHead
from starVLA.model.modules.route_tokenizer import RouteTokenizer
from starVLA.model.modules.scene_encoder import DrivingSceneEncoder
from starVLA.model.modules.trajectory_head import TrajectoryHead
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


def _align_targets_to_prediction(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the model-configured action prefix when fixtures expose longer labels."""

    if target.ndim != 3:
        raise ValueError(f"target must have shape [B, T, D], got {tuple(target.shape)}")
    if mask.ndim != 2:
        raise ValueError(f"mask must have shape [B, T], got {tuple(mask.shape)}")
    if prediction.shape[0] != target.shape[0]:
        raise ValueError(f"prediction and target batch mismatch: {prediction.shape[0]} vs {target.shape[0]}")
    if prediction.shape[-1] != target.shape[-1]:
        raise ValueError(
            f"prediction and target action_dim mismatch: {prediction.shape[-1]} vs {target.shape[-1]}"
        )
    if mask.shape[0] != target.shape[0] or mask.shape[1] != target.shape[1]:
        raise ValueError(f"mask must match target [B, T], got {tuple(mask.shape)} vs {tuple(target.shape[:2])}")
    if target.shape[1] < prediction.shape[1]:
        raise ValueError(
            f"target horizon {target.shape[1]} is shorter than prediction horizon {prediction.shape[1]}"
        )
    if target.shape[1] == prediction.shape[1]:
        return target, mask
    horizon = prediction.shape[1]
    return target[:, :horizon, :], mask[:, :horizon]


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


class DrivingAlgorithmBase(baseframework):
    """Shared native skeleton for driving algorithm-family smoke tests."""

    algorithm_family = "generic"
    reproduction_status = "starvla-native-skeleton"
    use_diffusion = False
    latent_token_count = 0
    world_token_count = 0
    reasoning_token_count = 0

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        framework_cfg = _framework_cfg(cfg)
        self.action_horizon = int(_cfg_get(framework_cfg, "action_horizon", 3))
        self.action_dim = int(_cfg_get(framework_cfg, "action_dim", 6))
        self.context_dim = int(_cfg_get(framework_cfg, "context_dim", 32))
        if self.action_horizon <= 0 or self.action_dim <= 0 or self.context_dim <= 0:
            raise ValueError("framework action/context dimensions must be positive")

        self.camera_tokenizer = CameraTokenizer(output_dim=self.context_dim)
        self.route_tokenizer = RouteTokenizer(output_dim=self.context_dim)
        self.scene_encoder = DrivingSceneEncoder(context_dim=self.context_dim)
        self.trajectory_head = TrajectoryHead(
            context_dim=self.context_dim,
            action_horizon=self.action_horizon,
            action_dim=self.action_dim,
        )
        self.register_buffer(
            "action_loss_weights",
            _action_loss_weights(_cfg_get(framework_cfg, "action_loss_weights"), self.action_dim),
            persistent=False,
        )
        if self.use_diffusion:
            self.diffusion_head = DiffusionTrajectoryHead(
                context_dim=self.context_dim,
                action_horizon=self.action_horizon,
                action_dim=self.action_dim,
                num_diffusion_steps=int(_cfg_get(framework_cfg, "num_diffusion_steps", 8)),
            )
        self.latent_tokens = self._optional_tokens(self.latent_token_count)
        self.world_tokens = self._optional_tokens(self.world_token_count)
        self.reasoning_tokens = self._optional_tokens(self.reasoning_token_count)

    def _optional_tokens(self, count: int) -> torch.nn.Parameter | None:
        if count <= 0:
            return None
        return torch.nn.Parameter(torch.zeros(1, count, self.context_dim))

    def _filter_camera_tokens(self, camera_tokens: torch.Tensor) -> torch.Tensor:
        return camera_tokens

    def _context(self, examples: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        images = _image_batch(examples).to(next(self.parameters()).device)
        camera_tokens = self._filter_camera_tokens(self.camera_tokenizer(images))
        batch_size = camera_tokens.shape[0]
        route = torch.zeros(batch_size, 2, 2, device=camera_tokens.device)
        route_tokens = self.route_tokenizer(route)
        world_parts = []
        for tokens in (self.latent_tokens, self.world_tokens, self.reasoning_tokens):
            if tokens is not None:
                world_parts.append(tokens.expand(batch_size, -1, -1))
        world_tokens = torch.cat(world_parts, dim=1) if world_parts else None
        encoded = self.scene_encoder(
            camera_tokens=camera_tokens,
            route_tokens=route_tokens,
            ego_history=_ego_history(examples).to(camera_tokens.device),
            world_tokens=world_tokens,
        )
        return encoded["pooled_context"]

    def forward(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, torch.Tensor]:
        del kwargs
        if not examples:
            raise ValueError(f"{type(self).__name__}.forward requires at least one example")
        context = self._context(examples)
        target, mask = _targets(examples)
        target = target.to(context.device)
        mask = mask.to(context.device)
        prediction = self.trajectory_head(context)
        target, mask = _align_targets_to_prediction(prediction, target, mask)
        action_loss = self.trajectory_head.loss(prediction, target, mask, loss_weights=self.action_loss_weights)
        if self.use_diffusion:
            diffusion = self.diffusion_head(context, target, mask=mask)
            action_loss = action_loss + diffusion["diffusion_loss"]
            return {"action_loss": action_loss, "diffusion_loss": diffusion["diffusion_loss"]}
        return {"action_loss": action_loss}

    def predict_action(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, np.ndarray]:
        del kwargs
        if not examples:
            raise ValueError(f"{type(self).__name__}.predict_action requires at least one example")
        prediction = self.trajectory_head(self._context(examples)).float().detach().cpu().numpy().astype(np.float32)
        return {"normalized_actions": prediction}


@FRAMEWORK_REGISTRY.register("DrivingPDMPlanner")
class DrivingPDMPlanner(DrivingAlgorithmBase):
    algorithm_family = "baseline-pdm"
    reproduction_status = "pdm-style-native-smoke"


@FRAMEWORK_REGISTRY.register("DrivingTransFuserPlanner")
class DrivingTransFuserPlanner(DrivingAlgorithmBase):
    algorithm_family = "baseline-transfuser"
    reproduction_status = "transfuser-style-native-smoke"


@FRAMEWORK_REGISTRY.register("QwenDrivingTrajectory")
class QwenDrivingTrajectory(DrivingAlgorithmBase):
    algorithm_family = "direct-vla"
    reproduction_status = "qwen-driving-native-trajectory-smoke"


@FRAMEWORK_REGISTRY.register("OpenDriveVLACompat")
class OpenDriveVLACompat(DrivingAlgorithmBase):
    algorithm_family = "opendrive-vla-compat"
    reproduction_status = "2d-3d-visual-alignment-compatibility-skeleton"
    latent_token_count = 1


@FRAMEWORK_REGISTRY.register("AutoVLACompat")
class AutoVLACompat(DrivingAlgorithmBase):
    algorithm_family = "autovla-compat"
    reproduction_status = "adaptive-reasoning-rl-contract-skeleton"
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("AutoDriveR2Compat")
class AutoDriveR2Compat(DrivingAlgorithmBase):
    algorithm_family = "autodrive-r2-compat"
    reproduction_status = "self-reflective-reasoning-rl-compatibility-skeleton"
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("DiffusionLTFPlanner")
class DiffusionLTFPlanner(DrivingAlgorithmBase):
    algorithm_family = "diffusion-ltf"
    reproduction_status = "diffusion-ltf-style-native-smoke"
    use_diffusion = True


@FRAMEWORK_REGISTRY.register("UniDriveVLACompat")
class UniDriveVLACompat(baseframework):
    algorithm_family = "unidrive-vla-compat"
    reproduction_status = "unidrive-vla-native-route-command-anchor-smoke"

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        from starVLA.model.modules.unidrive_vla import UniDriveVLANativePlanner

        self.native_planner = UniDriveVLANativePlanner(cfg)

    def forward(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, torch.Tensor]:
        del kwargs
        return self.native_planner(examples)

    def predict_action(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, np.ndarray]:
        del kwargs
        return self.native_planner.predict_action(examples)


@FRAMEWORK_REGISTRY.register("SimLingoCompat")
class SimLingoCompat(DrivingAlgorithmBase):
    algorithm_family = "simlingo-compat"
    reproduction_status = "language-action-alignment-bench2drive-compatibility-skeleton"
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("OneVLCompat")
class OneVLCompat(baseframework):
    algorithm_family = "onevl-compat"
    reproduction_status = "onevl-native-dual-latent-aux-smoke"

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        from starVLA.model.modules.onevl import OneVLNativePlanner

        self.native_planner = OneVLNativePlanner(cfg)

    def forward(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, torch.Tensor]:
        del kwargs
        return self.native_planner(examples)

    def predict_action(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, np.ndarray]:
        del kwargs
        return self.native_planner.predict_action(examples)


@FRAMEWORK_REGISTRY.register("ReCogDriveCompat")
class ReCogDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "recogdrive-compat"
    reproduction_status = "cognitive-diffusion-planner-compatibility-skeleton"
    use_diffusion = True
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("MindDriveCompat")
class MindDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "minddrive-compat"
    reproduction_status = "language-decision-rl-compatibility-skeleton"
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("OrionCompat")
class OrionCompat(DrivingAlgorithmBase):
    algorithm_family = "orion-compat"
    reproduction_status = "vision-language-instructed-action-generation-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 1
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("LaSTVLACompat")
class LaSTVLACompat(DrivingAlgorithmBase):
    algorithm_family = "last-vla-compat"
    reproduction_status = "latent-cot-compatibility-skeleton"
    latent_token_count = 2


@FRAMEWORK_REGISTRY.register("DriveWorldVLACompat")
class DriveWorldVLACompat(DrivingAlgorithmBase):
    algorithm_family = "driveworld-vla-compat"
    reproduction_status = "world-token-compatibility-skeleton"
    world_token_count = 2


@FRAMEWORK_REGISTRY.register("UniWorldVLACompat")
class UniWorldVLACompat(DrivingAlgorithmBase):
    algorithm_family = "uniworld-vla-compat"
    reproduction_status = "interleaved-world-modeling-vla-compatibility-skeleton"
    latent_token_count = 2
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("CoWorldVLACompat")
class CoWorldVLACompat(DrivingAlgorithmBase):
    algorithm_family = "coworld-vla-compat"
    reproduction_status = "collaborative-world-token-compatibility-skeleton"
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("EvoDriveVLACompat")
class EvoDriveVLACompat(DrivingAlgorithmBase):
    algorithm_family = "evolvedrive-vla-compat"
    reproduction_status = "perception-planning-distillation-compatibility-skeleton"
    latent_token_count = 1


@FRAMEWORK_REGISTRY.register("ImpromptuVLACompat")
class ImpromptuVLACompat(DrivingAlgorithmBase):
    algorithm_family = "impromptu-vla-compat"
    reproduction_status = "open-data-driving-vla-compatibility-skeleton"
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("ChainFlowVLACompat")
class ChainFlowVLACompat(DrivingAlgorithmBase):
    algorithm_family = "chainflow-vla-compat"
    reproduction_status = "world-grounded-cot-compatibility-skeleton"
    world_token_count = 2
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("DriveVLAW0Compat")
class DriveVLAW0Compat(DrivingAlgorithmBase):
    algorithm_family = "drivevla-w0-compat"
    reproduction_status = "world-model-flow-action-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("VGGDriveCompat")
class VGGDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "vggdrive-compat"
    reproduction_status = "cross-view-geometric-grounding-compatibility-skeleton"
    latent_token_count = 1
    world_token_count = 1


@FRAMEWORK_REGISTRY.register("VLAWorldCompat")
class VLAWorldCompat(DrivingAlgorithmBase):
    algorithm_family = "vlaworld-compat"
    reproduction_status = "world-model-compatibility-skeleton"
    world_token_count = 1


@FRAMEWORK_REGISTRY.register("ExploreVLACompat")
class ExploreVLACompat(DrivingAlgorithmBase):
    algorithm_family = "explorevla-compat"
    reproduction_status = "uncertainty-guided-world-model-exploration-contract-skeleton"
    use_diffusion = True
    world_token_count = 3
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("LVDriveCompat")
class LVDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "lvdrive-compat"
    reproduction_status = "latent-visual-representation-compatibility-skeleton"
    latent_token_count = 2
    world_token_count = 1


@FRAMEWORK_REGISTRY.register("AlpamayoReasoningCompat")
class AlpamayoReasoningCompat(DrivingAlgorithmBase):
    algorithm_family = "alpamayo-reasoning-compat"
    reproduction_status = "reasoning-vla-contract-skeleton"
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("ReasoningVLACompat")
class ReasoningVLACompat(DrivingAlgorithmBase):
    algorithm_family = "reasoning-vla-compat"
    reproduction_status = "public-explanation-reasoning-contract-skeleton"
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("MindVLAU1Compat")
class MindVLAU1Compat(DrivingAlgorithmBase):
    algorithm_family = "mindvla-u1-compat"
    reproduction_status = "streaming-vla-compatibility-skeleton"
    latent_token_count = 1
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("SAMoEVLACompat")
class SAMoEVLACompat(DrivingAlgorithmBase):
    algorithm_family = "samoe-vla-compat"
    reproduction_status = "scene-adaptive-moe-contract-skeleton"
    world_token_count = 1
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("AutoMoTCompat")
class AutoMoTCompat(DrivingAlgorithmBase):
    algorithm_family = "automot-compat"
    reproduction_status = "async-transformer-scheduling-contract-skeleton"
    latent_token_count = 1
    world_token_count = 1


@FRAMEWORK_REGISTRY.register("LatentVLACompat")
class LatentVLACompat(DrivingAlgorithmBase):
    algorithm_family = "latent-vla-compat"
    reproduction_status = "latent-action-distillation-contract-skeleton"
    latent_token_count = 3


@FRAMEWORK_REGISTRY.register("StyleVLACompat")
class StyleVLACompat(DrivingAlgorithmBase):
    algorithm_family = "style-vla-compat"
    reproduction_status = "style-conditioned-kinematic-contract-skeleton"
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("SparseOccVLACompat")
class SparseOccVLACompat(DrivingAlgorithmBase):
    algorithm_family = "sparseocc-vla-compat"
    reproduction_status = "occupancy-sparse-query-vla-compatibility-skeleton"
    world_token_count = 3
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("ResWorldCompat")
class ResWorldCompat(DrivingAlgorithmBase):
    algorithm_family = "resworld-compat"
    reproduction_status = "temporal-residual-world-model-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("VectorWorldCompat")
class VectorWorldCompat(DrivingAlgorithmBase):
    algorithm_family = "vectorworld-compat"
    reproduction_status = "vector-graph-world-model-compatibility-skeleton"
    latent_token_count = 1
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("WorldDriveCompat")
class WorldDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "worlddrive-compat"
    reproduction_status = "scene-generation-planning-world-model-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("SNGVLACompat")
class SNGVLACompat(DrivingAlgorithmBase):
    algorithm_family = "sng-vla-compat"
    reproduction_status = "sequential-navigation-guidance-vla-compatibility-skeleton"
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("ELFVLACompat")
class ELFVLACompat(DrivingAlgorithmBase):
    algorithm_family = "elf-vla-compat"
    reproduction_status = "failure-feedback-vla-compatibility-skeleton"
    use_diffusion = True
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("VECTORDriveCompat")
class VECTORDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "vector-drive-compat"
    reproduction_status = "tightly-coupled-vla-moe-flow-compatibility-skeleton"
    use_diffusion = True
    latent_token_count = 1
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("DriveMoECompat")
class DriveMoECompat(DrivingAlgorithmBase):
    algorithm_family = "drivemoe-compat"
    reproduction_status = "drive-pi0-mixture-of-experts-compatibility-skeleton"
    latent_token_count = 1
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("WAMFlowPlanner")
class WAMFlowPlanner(DrivingAlgorithmBase):
    algorithm_family = "wam-flow-planner"
    reproduction_status = "world-awareness-flow-matching-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 2


@FRAMEWORK_REGISTRY.register("WAMDiffPlanner")
class WAMDiffPlanner(DrivingAlgorithmBase):
    algorithm_family = "wam-diff-planner"
    reproduction_status = "masked-diffusion-vla-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 1
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("CoReVLACompat")
class CoReVLACompat(DrivingAlgorithmBase):
    algorithm_family = "corevla-compat"
    reproduction_status = "collect-and-refine-long-tail-compatibility-skeleton"
    latent_token_count = 1
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("ColaVLACompat")
class ColaVLACompat(DrivingAlgorithmBase):
    algorithm_family = "colavla-compat"
    reproduction_status = "cognitive-latent-reasoning-compatibility-skeleton"
    latent_token_count = 2
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("OpenREADCompat")
class OpenREADCompat(DrivingAlgorithmBase):
    algorithm_family = "openread-compat"
    reproduction_status = "llm-as-critic-reasoning-compatibility-skeleton"
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("AlphaDriveCompat")
class AlphaDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "alphadrive-compat"
    reproduction_status = "grpo-planning-reasoning-compatibility-skeleton"
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("ReflectDriveCompat")
class ReflectDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "reflectdrive-compat"
    reproduction_status = "reflective-discrete-diffusion-compatibility-skeleton"
    use_diffusion = True
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("DriveLaWCompat")
class DriveLaWCompat(DrivingAlgorithmBase):
    algorithm_family = "drivelaw-compat"
    reproduction_status = "latent-world-planning-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("DriveMRPCompat")
class DriveMRPCompat(DrivingAlgorithmBase):
    algorithm_family = "drivemrp-compat"
    reproduction_status = "motion_risk_prediction_compatibility_skeleton"
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("WorldSplatCompat")
class WorldSplatCompat(DrivingAlgorithmBase):
    algorithm_family = "worldsplat-compat"
    reproduction_status = "gaussian-world-generation-compatibility-skeleton"
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("GenesisWorldModelCompat")
class GenesisWorldModelCompat(DrivingAlgorithmBase):
    algorithm_family = "genesis-world-model-compat"
    reproduction_status = "multimodal-driving-scene-generation-contract-skeleton"
    use_diffusion = True
    world_token_count = 4
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("DGGTCompat")
class DGGTCompat(DrivingAlgorithmBase):
    algorithm_family = "dggt-compat"
    reproduction_status = "pose-free-4d-driving-reconstruction-compatibility-skeleton"
    latent_token_count = 2
    world_token_count = 4


@FRAMEWORK_REGISTRY.register("DrivePICompat")
class DrivePICompat(DrivingAlgorithmBase):
    algorithm_family = "drivepi-compat"
    reproduction_status = "spatial-aware-4d-mllm-occupancy-planning-compatibility-skeleton"
    latent_token_count = 1
    world_token_count = 3
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("GenieDriveCompat")
class GenieDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "geniedrive-compat"
    reproduction_status = "physics-aware-4d-occupancy-world-model-compatibility-skeleton"
    latent_token_count = 2
    world_token_count = 4


@FRAMEWORK_REGISTRY.register("DeepSightCompat")
class DeepSightCompat(DrivingAlgorithmBase):
    algorithm_family = "deepsight-compat"
    reproduction_status = "bench2drive-vla-planning-compatibility-skeleton"
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("GSDriveCompat")
class GSDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "gsdrive-compat"
    reproduction_status = "gaussian-splatting-reward-planning-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("OneDriveCompat")
class OneDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "onedrive-compat"
    reproduction_status = "multi-paradigm-vla-decoder-compatibility-skeleton"
    latent_token_count = 1
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("AutoDriveP3Compat")
class AutoDriveP3Compat(DrivingAlgorithmBase):
    algorithm_family = "autodrive-p3-compat"
    reproduction_status = "perception-prediction-planning-compatibility-skeleton"
    latent_token_count = 1
    world_token_count = 2


@FRAMEWORK_REGISTRY.register("DriveMyWayCompat")
class DriveMyWayCompat(DrivingAlgorithmBase):
    algorithm_family = "drive-my-way-compat"
    reproduction_status = "bench2drive-language-conditioned-planning-compatibility-skeleton"
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("DynFlowDriveCompat")
class DynFlowDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "dynflowdrive-compat"
    reproduction_status = "dynamic-flow-planning-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 2


@FRAMEWORK_REGISTRY.register("MindDriverCompat")
class MindDriverCompat(DrivingAlgorithmBase):
    algorithm_family = "minddriver-compat"
    reproduction_status = "nuscenes-vlm-planning-compatibility-skeleton"
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("MeanFuserCompat")
class MeanFuserCompat(DrivingAlgorithmBase):
    algorithm_family = "meanfuser-compat"
    reproduction_status = "navsim-fusion-planner-compatibility-skeleton"
    latent_token_count = 1


@FRAMEWORK_REGISTRY.register("DoScenesVLMPlanningCompat")
class DoScenesVLMPlanningCompat(DrivingAlgorithmBase):
    algorithm_family = "doscenes-vlm-planning-compat"
    reproduction_status = "instruction-conditioned-nuscenes-planning-compatibility-skeleton"
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("HermesV2Compat")
class HermesV2Compat(DrivingAlgorithmBase):
    algorithm_family = "hermesv2-compat"
    reproduction_status = "unified-driving-world-model-compatibility-skeleton"
    latent_token_count = 2
    world_token_count = 4
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("R3DPACompat")
class R3DPACompat(DrivingAlgorithmBase):
    algorithm_family = "r3dpa-compat"
    reproduction_status = "kitti360-lidar-scene-generation-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("FSDriveCompat")
class FSDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "fsdrive-compat"
    reproduction_status = "spatio-temporal-cot-trajectory-planning-compatibility-skeleton"
    latent_token_count = 2
    world_token_count = 1
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("KnowValCompat")
class KnowValCompat(DrivingAlgorithmBase):
    algorithm_family = "knowval-compat"
    reproduction_status = "knowledge-augmented-value-guided-planning-compatibility-skeleton"
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("SennaCompat")
class SennaCompat(DrivingAlgorithmBase):
    algorithm_family = "senna-compat"
    reproduction_status = "large-vlm-e2e-driving-planning-compatibility-skeleton"
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("WiseADCompat")
class WiseADCompat(DrivingAlgorithmBase):
    algorithm_family = "wisead-compat"
    reproduction_status = "knowledge-augmented-vlm-planning-compatibility-skeleton"
    reasoning_token_count = 3


@FRAMEWORK_REGISTRY.register("DriveJEPAPlanner")
class DriveJEPAPlanner(DrivingAlgorithmBase):
    algorithm_family = "drive-jepa-planner"
    reproduction_status = "drive-jepa-nuscenes-proposal-mtd-smoke"
    latent_token_count = 2
    world_token_count = 2

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)
        framework_cfg = _framework_cfg(cfg)
        self.drive_jepa_config = DriveJEPAConfig(
            action_horizon=self.action_horizon,
            action_dim=self.action_dim,
            context_dim=self.context_dim,
            proposal_num=int(_cfg_get(framework_cfg, "proposal_num", 32)),
            ref_num=int(_cfg_get(framework_cfg, "ref_num", 4)),
            score_num=int(_cfg_get(framework_cfg, "score_num", 6)),
            tf_d_ffn=int(_cfg_get(framework_cfg, "tf_d_ffn", max(4 * self.context_dim, 32))),
            tf_num_head=int(_cfg_get(framework_cfg, "tf_num_head", 8)),
            tf_dropout=float(_cfg_get(framework_cfg, "tf_dropout", 0.0)),
            trajectory_weight=float(_cfg_get(framework_cfg, "trajectory_weight", 1.0)),
            score_weight=float(_cfg_get(framework_cfg, "score_weight", 1.0)),
            mtd_weight=float(_cfg_get(framework_cfg, "mtd_weight", 0.5)),
            inter_weight=float(_cfg_get(framework_cfg, "inter_weight", 0.0)),
            prev_weight=float(_cfg_get(framework_cfg, "prev_weight", 0.1)),
        )
        self.drive_jepa = DriveJEPANuScenesModel(self.drive_jepa_config)

    def _scene_tokens(self, examples: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        cached_tokens = []
        for example in examples:
            raw_tokens = example.get("world_targets", {}).get("drive_jepa_scene_tokens")
            if raw_tokens is None:
                cached_tokens = []
                break
            tokens = np.asarray(raw_tokens, dtype=np.float32)
            if tokens.ndim == 1:
                tokens = tokens[None]
            if tokens.ndim != 2 or tokens.shape[-1] != self.context_dim:
                raise ValueError(
                    f"drive_jepa_scene_tokens must have shape [N, {self.context_dim}], got {tuple(tokens.shape)}"
                )
            cached_tokens.append(tokens)
        if cached_tokens:
            token_count = {tokens.shape[0] for tokens in cached_tokens}
            if len(token_count) != 1:
                raise ValueError("drive_jepa_scene_tokens must use a consistent token count within a batch")
            return torch.as_tensor(np.stack(cached_tokens), device=next(self.parameters()).device, dtype=torch.float32)

        images = _image_batch(examples).to(next(self.parameters()).device)
        camera_tokens = self._filter_camera_tokens(self.camera_tokenizer(images))
        batch_size = camera_tokens.shape[0]
        route = torch.zeros(batch_size, 2, 2, device=camera_tokens.device)
        route_tokens = self.route_tokenizer(route)
        world_parts = []
        for tokens in (self.latent_tokens, self.world_tokens, self.reasoning_tokens):
            if tokens is not None:
                world_parts.append(tokens.expand(batch_size, -1, -1))
        world_tokens = torch.cat(world_parts, dim=1) if world_parts else None
        return self.scene_encoder(
            camera_tokens=camera_tokens,
            route_tokens=route_tokens,
            ego_history=_ego_history(examples).to(camera_tokens.device),
            world_tokens=world_tokens,
        )["context_tokens"]

    def _ego_status(self, examples: Sequence[Mapping[str, Any]], device: torch.device) -> torch.Tensor:
        statuses = []
        for example in examples:
            state = np.asarray(example.get("state", np.zeros((1, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
            pose = state[-1]
            action = np.asarray(example.get("action", np.zeros((1, self.action_dim), dtype=np.float32)), dtype=np.float32)
            velocity = np.zeros(2, dtype=np.float32)
            acceleration = np.zeros(2, dtype=np.float32)
            if action.size:
                first_action = action.reshape(-1, action.shape[-1])[0]
                if first_action.shape[0] >= 4:
                    velocity[0] = first_action[3]
                if first_action.shape[0] >= 5:
                    acceleration[0] = first_action[4]
            command = np.zeros(4, dtype=np.float32)
            text = str(example.get("lang", "")).lower()
            command[0 if "left" in text else 1 if "right" in text else 2 if "stop" in text else 3] = 1.0
            statuses.append(np.concatenate([pose, velocity, acceleration, command]).astype(np.float32))
        return torch.as_tensor(np.stack(statuses), device=device, dtype=torch.float32)

    def _pseudo_proposals(
        self,
        examples: Sequence[Mapping[str, Any]],
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        per_sample: list[np.ndarray] = []
        max_count = 0
        for example in examples:
            raw = example.get("world_targets", {}).get("drive_jepa_pseudo_proposals")
            if raw is None:
                arr = np.zeros((0, self.action_horizon, self.action_dim), dtype=np.float32)
            else:
                arr = np.asarray(raw, dtype=np.float32)
                if arr.ndim == 2:
                    arr = arr[None]
                if arr.ndim != 3:
                    raise ValueError("drive_jepa_pseudo_proposals must have shape [K, T, D] or [T, D]")
                clipped = np.zeros((arr.shape[0], self.action_horizon, self.action_dim), dtype=np.float32)
                horizon = min(self.action_horizon, arr.shape[1])
                action_dim = min(self.action_dim, arr.shape[2])
                clipped[:, :horizon, :action_dim] = arr[:, :horizon, :action_dim]
                arr = clipped
            per_sample.append(arr)
            max_count = max(max_count, arr.shape[0])
        if max_count == 0:
            return None, None
        proposals = np.zeros((len(examples), max_count, self.action_horizon, self.action_dim), dtype=np.float32)
        mask = np.zeros((len(examples), max_count), dtype=np.float32)
        for index, arr in enumerate(per_sample):
            proposals[index, : arr.shape[0]] = arr
            mask[index, : arr.shape[0]] = 1.0
        return (
            torch.as_tensor(proposals, device=device, dtype=torch.float32),
            torch.as_tensor(mask, device=device, dtype=torch.float32),
        )

    def forward(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, torch.Tensor]:
        del kwargs
        if not examples:
            raise ValueError(f"{type(self).__name__}.forward requires at least one example")
        scene_tokens = self._scene_tokens(examples)
        ego_status = self._ego_status(examples, scene_tokens.device)
        drive_jepa_output = self.drive_jepa(scene_tokens=scene_tokens, ego_status=ego_status)
        target, mask = _targets(examples)
        target = target.to(scene_tokens.device)
        mask = mask.to(scene_tokens.device)

        trajectory_loss = target.sum() * 0.0
        diversity_loss = target.sum() * 0.0
        for proposals in drive_jepa_output["proposal_list"]:
            distances = proposal_target_distances(proposals, target, mask)
            min_loss = distances.amin(dim=1).mean()
            current_diversity = proposal_diversity_loss(proposals)
            trajectory_loss = self.drive_jepa_config.prev_weight * trajectory_loss + min_loss
            diversity_loss = diversity_loss + current_diversity
        distances = proposal_target_distances(drive_jepa_output["proposals"], target, mask)
        score_loss = proposal_score_loss(drive_jepa_output["pred_logit"], distances)
        pseudo_proposals, pseudo_mask = self._pseudo_proposals(examples, scene_tokens.device)
        mtd_loss = multimodal_distillation_loss(drive_jepa_output["proposals"], pseudo_proposals, pseudo_mask)
        action_loss = (
            self.drive_jepa_config.trajectory_weight * trajectory_loss
            + self.drive_jepa_config.score_weight * score_loss
            + self.drive_jepa_config.mtd_weight * mtd_loss
            + self.drive_jepa_config.inter_weight * diversity_loss
        )
        return {
            "action_loss": action_loss,
            "trajectory_loss": trajectory_loss,
            "proposal_score_loss": score_loss,
            "mtd_loss": mtd_loss,
            "diversity_loss": diversity_loss,
            "proposals": drive_jepa_output["proposals"],
            "proposal_scores": drive_jepa_output["proposal_scores"],
            "proposal_list": drive_jepa_output["proposal_list"],
        }

    def predict_action(self, examples: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, np.ndarray]:
        del kwargs
        if not examples:
            raise ValueError(f"{type(self).__name__}.predict_action requires at least one example")
        scene_tokens = self._scene_tokens(examples)
        output = self.drive_jepa(scene_tokens=scene_tokens, ego_status=self._ego_status(examples, scene_tokens.device))
        return {
            "normalized_actions": output["trajectory"].float().detach().cpu().numpy().astype(np.float32),
            "proposal_scores": output["proposal_scores"].float().detach().cpu().numpy().astype(np.float32),
            "proposals": output["proposals"].float().detach().cpu().numpy().astype(np.float32),
        }


@FRAMEWORK_REGISTRY.register("SimScalePlanner")
class SimScalePlanner(DrivingAlgorithmBase):
    algorithm_family = "simscale-planner"
    reproduction_status = "navsim-sim-real-cotraining-compatibility-skeleton"
    use_diffusion = True
    world_token_count = 2


@FRAMEWORK_REGISTRY.register("RAD2Compat")
class RAD2Compat(DrivingAlgorithmBase):
    algorithm_family = "rad2-compat"
    reproduction_status = "generator-discriminator-rl-planning-head-compatibility-skeleton"
    latent_token_count = 2
    reasoning_token_count = 1


@FRAMEWORK_REGISTRY.register("DVGT2Compat")
class DVGT2Compat(DrivingAlgorithmBase):
    algorithm_family = "dvgt2-compat"
    reproduction_status = "vision-geometry-action-planning-compatibility-skeleton"
    latent_token_count = 2
    world_token_count = 4


@FRAMEWORK_REGISTRY.register("World4DriveCompat")
class World4DriveCompat(DrivingAlgorithmBase):
    algorithm_family = "world4drive-compat"
    reproduction_status = "intention-aware-physical-latent-world-model-compatibility-skeleton"
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("LiDriveVLMCompat")
class LiDriveVLMCompat(DrivingAlgorithmBase):
    algorithm_family = "li-drivevlm-compat"
    reproduction_status = "li-auto-vlm-driving-compatibility-skeleton"
    reasoning_token_count = 2


@FRAMEWORK_REGISTRY.register("LightVLACompat")
class LightVLACompat(DrivingAlgorithmBase):
    algorithm_family = "lightvla-token-pruning-transfer"
    reproduction_status = "differentiable-visual-token-pruning-method-transfer-skeleton"
    reasoning_token_count = 1

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)
        framework_cfg = _framework_cfg(cfg)
        self.token_keep_ratio = float(_cfg_get(framework_cfg, "token_keep_ratio", 0.5))
        if not 0.0 < self.token_keep_ratio <= 1.0:
            raise ValueError("LightVLACompat token_keep_ratio must be in (0, 1]")

    def _filter_camera_tokens(self, camera_tokens: torch.Tensor) -> torch.Tensor:
        token_count = camera_tokens.shape[1]
        keep_count = max(1, math.ceil(token_count * self.token_keep_ratio))
        if keep_count >= token_count:
            return camera_tokens
        scores = torch.linalg.vector_norm(camera_tokens, dim=-1)
        keep_indices = torch.topk(scores, k=keep_count, dim=1).indices.sort(dim=1).values
        gather_indices = keep_indices.unsqueeze(-1).expand(-1, -1, camera_tokens.shape[-1])
        return torch.gather(camera_tokens, dim=1, index=gather_indices)


@FRAMEWORK_REGISTRY.register("LiReconDreamerCompat")
class LiReconDreamerCompat(DrivingAlgorithmBase):
    algorithm_family = "li-recondreamer-compat"
    reproduction_status = "waymo-reconstruction-world-model-compatibility-skeleton"
    world_token_count = 2


@FRAMEWORK_REGISTRY.register("LiDriveDreamer4DCompat")
class LiDriveDreamer4DCompat(DrivingAlgorithmBase):
    algorithm_family = "li-drivedreamer4d-compat"
    reproduction_status = "4d-driving-world-model-compatibility-skeleton"
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("LiGaussianADCompat")
class LiGaussianADCompat(DrivingAlgorithmBase):
    algorithm_family = "li-gaussianad-compat"
    reproduction_status = "gaussian-centric-e2e-driving-compatibility-skeleton"
    latent_token_count = 1
    world_token_count = 2


@FRAMEWORK_REGISTRY.register("LiGeoDriveCompat")
class LiGeoDriveCompat(DrivingAlgorithmBase):
    algorithm_family = "li-geodrive-compat"
    reproduction_status = "geometry-informed-world-model-compatibility-skeleton"
    world_token_count = 3


@FRAMEWORK_REGISTRY.register("StateTransformerPlanner")
class StateTransformerPlanner(DrivingAlgorithmBase):
    algorithm_family = "statetransformer-moe-planner"
    reproduction_status = "nuplan-moe-motion-planner-compatibility-skeleton"
    latent_token_count = 1
    world_token_count = 1

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)
        framework_cfg = _framework_cfg(cfg)
        self.num_experts = int(_cfg_get(framework_cfg, "num_experts", 4))
        if self.num_experts <= 0:
            raise ValueError("StateTransformerPlanner num_experts must be positive")
        self.expert_router = torch.nn.Linear(self.context_dim, self.num_experts)
        self.expert_context = torch.nn.Parameter(torch.zeros(self.num_experts, self.context_dim))

    def _context(self, examples: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        context = super()._context(examples)
        expert_weights = torch.softmax(self.expert_router(context), dim=-1)
        expert_context = expert_weights @ self.expert_context
        return context + expert_context


@FRAMEWORK_REGISTRY.register("CoWVLACompat")
class CoWVLACompat(DrivingAlgorithmBase):
    algorithm_family = "cowvla-latent-motion-compat"
    reproduction_status = "latent-motion-world-chain-driving-compatibility-skeleton"
    latent_token_count = 3
    world_token_count = 2
