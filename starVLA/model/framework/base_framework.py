"""
Base framework abstraction providing:
- Pretrained loading (config + normalization stats + weights)
- Action space utilities (dimension, stats, (un)normalization)
- Trainable module discovery helper
Note: No device placement or optimizer concerns handled here (delegated to trainer).
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from typing import Dict, List

import torch

try:
    from transformers import PretrainedConfig, PreTrainedModel
except ModuleNotFoundError:
    class PretrainedConfig:
        """Minimal fallback for lightweight registry tests without transformers."""

    class PreTrainedModel(torch.nn.Module):
        """Minimal fallback for CPU-only smoke frameworks without transformers."""

        config_class = PretrainedConfig

        def __init__(self, config: PretrainedConfig | None = None) -> None:
            super().__init__()
            self.config = config or PretrainedConfig()

from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)
_FRAMEWORKS_IMPORTED = False
_NATIVE_DRIVING_FRAMEWORK_MODULES = {
    "DrivingTrajectorySmoke": "starVLA.model.framework.reproductions.driving_trajectory_smoke",
    "DrivingPretrainingSmoke": "starVLA.model.framework.reproductions.driving_trajectory_smoke",
    "DrivingPDMPlanner": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DrivingTransFuserPlanner": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "QwenDrivingTrajectory": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "OpenDriveVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "AutoVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "AutoDriveR2Compat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DiffusionLTFPlanner": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "UniDriveVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "SimLingoCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "OneVLCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "ReCogDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "MindDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "OrionCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "LaSTVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DriveWorldVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "UniWorldVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "CoWorldVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "EvoDriveVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "ImpromptuVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "ChainFlowVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DriveVLAW0Compat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "VGGDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "VLAWorldCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "ExploreVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "LVDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "AlpamayoReasoningCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "ReasoningVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "MindVLAU1Compat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "SAMoEVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "AutoMoTCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "LatentVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "StyleVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "SparseOccVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "ResWorldCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "VectorWorldCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "WorldDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "SNGVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "ELFVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "VECTORDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DriveMoECompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "WAMFlowPlanner": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "WAMDiffPlanner": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "CoReVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "ColaVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "OpenREADCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "AlphaDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "ReflectDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DriveLaWCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DriveMRPCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "WorldSplatCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "GenesisWorldModelCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DGGTCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DrivePICompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "GenieDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DeepSightCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "GSDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "OneDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "AutoDriveP3Compat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DriveMyWayCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DynFlowDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "MindDriverCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "MeanFuserCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DoScenesVLMPlanningCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "HermesV2Compat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "R3DPACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "FSDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "KnowValCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "SennaCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "WiseADCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DriveJEPAPlanner": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "SimScalePlanner": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "RAD2Compat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "DVGT2Compat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "World4DriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "LiDriveVLMCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "LightVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "LiReconDreamerCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "LiDriveDreamer4DCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "LiGaussianADCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "LiGeoDriveCompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "StateTransformerPlanner": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
    "CoWVLACompat": "starVLA.model.framework.reproductions.driving_algorithm_zoo",
}


def _auto_import_framework_modules() -> None:
    global _FRAMEWORKS_IMPORTED
    if _FRAMEWORKS_IMPORTED:
        return

    _SKIP = {"__init__", "base_framework", "share_tools"}
    framework_dir = Path(__file__).resolve().parent

    # Scan top-level modules (backwards compat)
    for _, module_name, is_pkg in pkgutil.iter_modules([str(framework_dir)]):
        if module_name in _SKIP:
            continue
        if is_pkg:
            # Scan sub-packages (VLM4A/, WM4A/, etc.)
            sub_dir = framework_dir / module_name
            for _, sub_name, _ in pkgutil.iter_modules([str(sub_dir)]):
                if sub_name.startswith("_"):
                    continue
                _optional_import_framework_module(f"starVLA.model.framework.{module_name}.{sub_name}")
        else:
            _optional_import_framework_module(f"starVLA.model.framework.{module_name}")

    _FRAMEWORKS_IMPORTED = True


def _optional_import_framework_module(module_path: str) -> None:
    try:
        importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        missing_name = exc.name or ""
        if missing_name.startswith("starVLA"):
            raise
        logger.debug(f"Skipping framework module {module_path}; missing optional dependency `{missing_name}`.")


def _try_import_native_driving_framework(framework_id: str) -> bool:
    module_path = _NATIVE_DRIVING_FRAMEWORK_MODULES.get(framework_id)
    if module_path is None:
        return False
    _optional_import_framework_module(module_path)
    return framework_id in FRAMEWORK_REGISTRY._registry


def build_framework(cfg): # The single entry point for building different model frameworks
    """
    Build a framework model from config.
    Args:
        cfg: Config object containing `cfg.framework.name`.
    Returns:
        nn.Module: Instantiated framework model.
    """
    if not hasattr(cfg, "framework") or not hasattr(cfg.framework, "name"):
        raise ValueError("Missing `cfg.framework.name`. The framework API now only accepts `framework.name`.")

    framework_id = cfg.framework.name
    if framework_id not in FRAMEWORK_REGISTRY._registry:
        _try_import_native_driving_framework(framework_id)
    if framework_id not in FRAMEWORK_REGISTRY._registry and framework_id not in _NATIVE_DRIVING_FRAMEWORK_MODULES:
        _auto_import_framework_modules()

    if framework_id not in FRAMEWORK_REGISTRY._registry:
        available = sorted(FRAMEWORK_REGISTRY._registry.keys())
        raise NotImplementedError(
            f"Framework `{framework_id}` is not implemented. Available frameworks: {available}"
        )

    model_class = FRAMEWORK_REGISTRY[framework_id]
    return model_class(cfg)


# PreTrainedModel, AutoModel, PretrainedConfig,  are so good, find sometime to study them
# TODO @JinhuiYE find sometime to merge yaml config with transformer config


class baseframework(PreTrainedModel):
    """
    Lightweight base class for higher-level VLA model assemblies.
    Subclasses are expected to:
      - Accept a structured config
      - Register components in __init__
      - Use provided helpers for action normalization handling
    """

    def __init__(self, hf_config: PretrainedConfig | None = None) -> None:
        """
        Initialize base nn.Module. Subclasses add components.
        """

        super().__init__(hf_config or PretrainedConfig())

    # ------------------------------------------------------------------
    # Soft-constraint interface: subclasses should override these.
    # Default implementations raise NotImplementedError so that IDE
    # tooling (e.g. pylance, mypy) flags missing overrides, while
    # still allowing PreTrainedModel instantiation (no ABC).
    # ------------------------------------------------------------------

    def forward(self, examples: List[dict], **kwargs) -> dict:
        """Training forward pass.

        Args:
            examples: List[dict], each dict requires at least:
                - image: List[PIL.Image]
                - lang: str
                - action: np.ndarray shaped [T, action_dim]

        Returns:
            dict: Must contain ``"action_loss"`` (torch.Tensor scalar).
                  May contain extra keys for logging (e.g. ``"kl_loss"``).
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement forward(examples) -> dict with 'action_loss' key."
        )

    def predict_action(self, examples: List[dict], **kwargs) -> dict:
        """Inference: predict future actions from observations.

        Args:
            examples: Same schema as *forward* (minus ``action`` which is optional).
            **kwargs: Framework-specific inference options (e.g. ``use_ddim``).

        Returns:
            dict: Must contain ``"normalized_actions"`` (np.ndarray [B, T, action_dim]).
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement predict_action(examples) -> dict with 'normalized_actions' key."
        )

    # ------------------------------------------------------------------
    # Unified loss interface for Trainer
    # ------------------------------------------------------------------

    def supports_training_tag(self, tag: str) -> bool:
        """Return whether this framework can consume batches for *tag*."""
        if tag == "vla":
            return type(self).forward is not baseframework.forward
        if tag == "vlm":
            return hasattr(self, "qwen_vl_interface") or type(self).forward_vlm is not baseframework.forward_vlm
        return False

    def compute_loss(self, tag: str, batch, loss_scale: dict | None = None) -> Dict[str, torch.Tensor] | None:
        """Unified forward entry-point: route to the right forward by *tag*.

        The trainer calls ``model.compute_loss(tag, batch)`` for every
        ``(tag, batch)`` pair produced by :class:`DataLoaderManager`.
        The model internally dispatches:

        - ``"vla"`` → ``self.forward(batch)``
        - ``"vlm"`` → ``self.forward_vlm(batch)``

        Subclasses can override this to add more tags (e.g. ``"world"``).

        Args:
            tag: dataset type tag (``"vla"``, ``"vlm"``, …)
            batch: the batch produced by the corresponding DataLoader.
            loss_scale: ``{"vla": 1.0, "vlm": 0.1}`` per-tag loss multiplier.
                        Defaults to 1.0 for unspecified tags.

        Returns:
            dict[str, Tensor] | None: keyed losses (e.g. ``{"action_loss": ...}``).
                Returns ``None`` when this framework does not support the
                incoming dataloader tag so the trainer can ``continue``.
        """
        if not self.supports_training_tag(tag):
            return None

        scale = (loss_scale or {}).get(tag, 1.0)

        if tag == "vla":
            out = self.forward(batch)
        elif tag == "vlm":
            out = self.forward_vlm(batch)
        else:
            return None

        # Apply loss scale and filter to Tensor values only
        return {k: v * scale for k, v in out.items() if isinstance(v, torch.Tensor)}

    def forward_vlm(self, batch) -> Dict[str, torch.Tensor]:
        """VLM forward pass (default implementation).

        Delegates to ``self.qwen_vl_interface(**batch)`` which is present on
        every framework subclass that uses a Qwen VL backbone.

        Subclasses may override to add custom VLM logic.

        Args:
            batch: dict produced by the VLM dataloader.

        Returns:
            dict: Must contain ``"vlm_loss"`` (torch.Tensor scalar).
        """
        if not hasattr(self, "qwen_vl_interface"):
            raise NotImplementedError(
                f"{type(self).__name__} has no `qwen_vl_interface`. "
                "Override forward_vlm() to support VLM training."
            )
        out = self.qwen_vl_interface(**batch)
        return {"vlm_loss": out.loss}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_checkpoint: str,
        **kwargs,
    ) -> None:
        """
        Restore a model instance from a saved checkpoint.

        Workflow:
            1. Resolve checkpoint path
            2. Load config + dataset normalization statistics
            3. Build model with loaded config
            4. Load state_dict strictly (reports missing/unexpected keys)
            5. Attach normalization stats for later un-normalization

        Args:
            pretrained_checkpoint: Path to .pt file inside run/checkpoints directory.
            **kwargs: Extra constructor overrides passed to subclass.

        Returns:
            baseframework: Instantiated model (left on CPU; caller decides device).

        Raises:
            RuntimeError: If state_dict key mismatch occurs under strict=True.
            FileNotFoundError: If underlying files are missing (surfaced earlier).
        """
        pretrained_checkpoint = Path(pretrained_checkpoint)
        from starVLA.model.framework.share_tools import dict_to_namespace, read_mode_config

        model_config, norm_stats = read_mode_config(pretrained_checkpoint)  # read config and norm_stats

        config = dict_to_namespace(model_config)
        model_config = config
        model_config.trainer.pretrained_checkpoint = None

        FrameworkModel = build_framework(cfg=model_config)
        # set for action un-norm
        FrameworkModel.norm_stats = norm_stats
        # Load from Checkpoint (Custom --> should load both *projector* and *llm* weights)
        if pretrained_checkpoint.suffix == ".safetensors":
            from safetensors.torch import load_file

            model_state_dict = load_file(str(pretrained_checkpoint))
        else:
            model_state_dict = torch.load(pretrained_checkpoint, map_location="cpu")
        # logger.info(f"Loading model weights from `{pretrained_checkpoint}`")
        model_keys = set(FrameworkModel.state_dict().keys())
        checkpoint_keys = set(model_state_dict.keys())
        try:
            FrameworkModel.load_state_dict(model_state_dict, strict=True)
        except RuntimeError as e:
            # must keep all keys matched
            common_keys = model_keys.intersection(checkpoint_keys)
            missing_keys = model_keys - common_keys
            unexpected_keys = checkpoint_keys - common_keys
            if missing_keys:
                logger.warning(f"Missing keys in state_dict: {missing_keys}")
            if unexpected_keys:
                logger.warning(f"Unexpected keys in state_dict: {unexpected_keys}")

            raise e

        # **ensure model is on GPU**
        FrameworkModel = FrameworkModel
        return FrameworkModel
