"""nuScenes open-loop planning evaluation for trained StarVLA models.

This evaluator reports the common planning L2 table shape used by several
nuScenes planning papers: L2 at 1s, 2s, 3s, plus their average. It is a
StarVLA open-loop model metric, not an official nuScenes/ST-P3 collision
leaderboard score.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

from starVLA.canonical import read_manifest, read_window
from starVLA.dataloader.manifest_dataset import DrivingManifestDataset

DEFAULT_HORIZON_STEPS = (2, 4, 6)
DEFAULT_HORIZON_NAMES = ("1s", "2s", "3s")
DEFAULT_EGO_LENGTH_M = 4.084
DEFAULT_EGO_WIDTH_M = 1.85


def _identity_collate(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list(batch)


def _resolve_checkpoint_path(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    if path.is_dir():
        for candidate in ("pytorch_model.pt", "model.safetensors"):
            nested = path / candidate
            if nested.exists():
                return nested
    return path


def _infer_run_id(checkpoint_path: str | Path, config_run_id: str) -> str:
    path = Path(checkpoint_path)
    if path.name == "final_model":
        return path.parent.name
    if path.name in {"pytorch_model.pt", "model.safetensors"} and path.parent.name == "final_model":
        return path.parent.parent.name
    return config_run_id


def _load_state_dict(checkpoint_path: str | Path) -> dict[str, torch.Tensor]:
    path = _resolve_checkpoint_path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file as load_safetensors

        return load_safetensors(str(path))
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        return state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"checkpoint must contain a state dict: {path}")
    return state


def planning_l2_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    *,
    horizon_steps: Sequence[int] = DEFAULT_HORIZON_STEPS,
    horizon_names: Sequence[str] = DEFAULT_HORIZON_NAMES,
) -> dict[str, float | int]:
    """Compute L2@horizon metrics from `[N, T, D]` trajectories."""

    if predictions.shape[:2] != targets.shape[:2] or predictions.shape[:2] != masks.shape[:2]:
        raise ValueError(
            "predictions, targets, and masks must share [N, T]; "
            f"got {predictions.shape}, {targets.shape}, {masks.shape}"
        )
    if predictions.shape[-1] < 2 or targets.shape[-1] < 2:
        raise ValueError("predictions and targets must contain at least x/y dimensions")
    if len(horizon_steps) != len(horizon_names):
        raise ValueError("horizon_steps and horizon_names must have the same length")

    metrics: dict[str, float | int] = {"records": int(predictions.shape[0])}
    l2_values: list[float] = []
    for step, name in zip(horizon_steps, horizon_names, strict=True):
        index = int(step) - 1
        metric_name = f"l2_{name}"
        count_name = f"valid_{name}"
        if index < 0 or index >= predictions.shape[1]:
            metrics[metric_name] = float("nan")
            metrics[count_name] = 0
            continue
        valid = masks[:, index].astype(bool)
        metrics[count_name] = int(valid.sum())
        if not valid.any():
            metrics[metric_name] = float("nan")
            continue
        errors = np.linalg.norm(predictions[valid, index, :2] - targets[valid, index, :2], axis=-1)
        value = float(np.mean(errors))
        metrics[metric_name] = value
        l2_values.append(value)
    metrics["l2_avg"] = float(np.mean(l2_values)) if l2_values else float("nan")
    return metrics


def planning_l2_baseline_metrics(
    *,
    train_targets: np.ndarray,
    train_masks: np.ndarray,
    val_targets: np.ndarray,
    val_masks: np.ndarray,
    horizon_steps: Sequence[int] = DEFAULT_HORIZON_STEPS,
    horizon_names: Sequence[str] = DEFAULT_HORIZON_NAMES,
) -> dict[str, Any]:
    """Compute simple trajectory baselines for deciding whether model L2 is usable."""

    _validate_target_mask_pair(train_targets, train_masks, name="train")
    _validate_target_mask_pair(val_targets, val_masks, name="val")
    if train_targets.shape[-1] != val_targets.shape[-1]:
        raise ValueError("train_targets and val_targets must share action_dim")

    zero_predictions = np.zeros_like(val_targets, dtype=np.float32)
    global_mean = _masked_global_mean(train_targets, train_masks)
    global_predictions = np.broadcast_to(global_mean, val_targets.shape).astype(np.float32).copy()
    timestep_mean = _masked_timestep_mean(train_targets, train_masks, horizon=val_targets.shape[1])
    timestep_predictions = np.broadcast_to(timestep_mean, val_targets.shape).astype(np.float32).copy()

    return {
        "train_records": int(train_targets.shape[0]),
        "val_records": int(val_targets.shape[0]),
        "baseline_metric": "planning_l2_1s_2s_3s_avg",
        "baseline_units": "meters",
        "zero": planning_l2_metrics(
            zero_predictions,
            val_targets,
            val_masks,
            horizon_steps=horizon_steps,
            horizon_names=horizon_names,
        ),
        "train_global_mean": {
            **planning_l2_metrics(
                global_predictions,
                val_targets,
                val_masks,
                horizon_steps=horizon_steps,
                horizon_names=horizon_names,
            ),
            "mean_xy": global_mean[:2].astype(float).tolist(),
        },
        "train_timestep_mean": {
            **planning_l2_metrics(
                timestep_predictions,
                val_targets,
                val_masks,
                horizon_steps=horizon_steps,
                horizon_names=horizon_names,
            ),
            "mean_xy": timestep_mean[:, :2].astype(float).tolist(),
        },
    }


def planning_l2_readiness_gate(
    model_metrics: dict[str, Any],
    baseline_metrics: Mapping[str, Any],
    *,
    min_relative_improvement: float = 0.05,
    baseline_name: str = "train_timestep_mean",
) -> dict[str, Any]:
    """Return pass/fail for model L2 against a cheap train-only mean baseline."""

    if not 0.0 <= min_relative_improvement < 1.0:
        raise ValueError("min_relative_improvement must be in [0, 1)")
    model_l2 = _finite_float(model_metrics.get("l2_avg"))
    baseline_l2 = _finite_float(baseline_metrics.get(baseline_name, {}).get("l2_avg"))
    zero_l2 = _finite_float(baseline_metrics.get("zero", {}).get("l2_avg"))
    if model_l2 is None or baseline_l2 is None:
        return {
            "passed": False,
            "status": "fail",
            "reason": "missing_model_or_baseline_l2",
            "baseline_name": baseline_name,
            "required_relative_improvement": float(min_relative_improvement),
            "model_l2_avg": model_l2,
            "baseline_l2_avg": baseline_l2,
            "zero_l2_avg": zero_l2,
        }

    improvement = baseline_l2 - model_l2
    relative_improvement = improvement / baseline_l2 if baseline_l2 > 0 else float("nan")
    passed = model_l2 < baseline_l2 * (1.0 - min_relative_improvement)
    return {
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "reason": "beats_baseline" if passed else "does_not_beat_timestep_mean_baseline",
        "baseline_name": baseline_name,
        "required_relative_improvement": float(min_relative_improvement),
        "model_l2_avg": float(model_l2),
        "baseline_l2_avg": float(baseline_l2),
        "zero_l2_avg": zero_l2,
        "absolute_improvement_vs_timestep_mean": float(improvement),
        "relative_improvement_vs_timestep_mean": float(relative_improvement),
    }


def load_manifest_action_arrays(
    manifest_path: str | Path,
    *,
    window_root: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load action targets and masks from a canonical manifest without image IO."""

    manifest = Path(manifest_path)
    root = Path(window_root) if window_root is not None else manifest.parent
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for record in read_manifest(manifest):
        if record.window_path is None:
            raise ValueError(f"manifest record {record.sample_id} is missing window_path")
        window_path = Path(record.window_path)
        if not window_path.is_absolute():
            window_path = root / window_path
        window = read_window(window_path)
        targets.append(np.asarray(window.target.values, dtype=np.float32))
        masks.append(np.asarray(window.target.mask, dtype=np.bool_))
    if not targets:
        raise ValueError(f"manifest has no records: {manifest}")
    return np.stack(targets), np.stack(masks)


def _validate_target_mask_pair(targets: np.ndarray, masks: np.ndarray, *, name: str) -> None:
    if targets.ndim != 3:
        raise ValueError(f"{name}_targets must have shape [N, T, D], got {targets.shape}")
    if masks.shape != targets.shape[:2]:
        raise ValueError(f"{name}_masks must have shape [N, T], got {masks.shape}")
    if targets.shape[-1] < 2:
        raise ValueError(f"{name}_targets must contain at least x/y dimensions")


def _masked_global_mean(targets: np.ndarray, masks: np.ndarray) -> np.ndarray:
    valid = masks.astype(bool)
    if not valid.any():
        raise ValueError("train_masks contain no valid action steps")
    return targets[valid].mean(axis=0).astype(np.float32)


def _masked_timestep_mean(targets: np.ndarray, masks: np.ndarray, *, horizon: int) -> np.ndarray:
    means: list[np.ndarray] = []
    fallback = _masked_global_mean(targets, masks)
    for step in range(horizon):
        if step >= targets.shape[1]:
            means.append(fallback)
            continue
        valid = masks[:, step].astype(bool)
        means.append(targets[valid, step].mean(axis=0).astype(np.float32) if valid.any() else fallback)
    return np.stack(means).astype(np.float32)


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def planning_collision_metrics(
    predictions: np.ndarray,
    masks: np.ndarray,
    future_agents: Sequence[dict[str, Any] | None],
    *,
    horizon_steps: Sequence[int] = DEFAULT_HORIZON_STEPS,
    horizon_names: Sequence[str] = DEFAULT_HORIZON_NAMES,
    ego_length_m: float = DEFAULT_EGO_LENGTH_M,
    ego_width_m: float = DEFAULT_EGO_WIDTH_M,
) -> dict[str, float | int | bool]:
    """Compute BEV collision rates against future agent boxes."""

    if predictions.shape[:2] != masks.shape[:2]:
        raise ValueError(f"predictions and masks must share [N, T]; got {predictions.shape}, {masks.shape}")
    if predictions.shape[-1] < 3:
        raise ValueError("predictions must contain x/y/yaw for collision metrics")
    if len(future_agents) != predictions.shape[0]:
        raise ValueError("future_agents length must match prediction batch size")
    if len(horizon_steps) != len(horizon_names):
        raise ValueError("horizon_steps and horizon_names must have the same length")

    metrics: dict[str, float | int | bool] = {"collision_available": False}
    rates: list[float] = []
    for step, name in zip(horizon_steps, horizon_names, strict=True):
        index = int(step) - 1
        valid_count = 0
        collision_count = 0
        for sample_idx, agents in enumerate(future_agents):
            if agents is None or index < 0 or index >= predictions.shape[1] or not bool(masks[sample_idx, index]):
                continue
            boxes = np.asarray(agents.get("boxes_xy_yaw_lw"), dtype=np.float32)
            agent_mask = np.asarray(agents.get("mask"), dtype=np.bool_)
            if boxes.ndim != 3 or agent_mask.ndim != 2 or index >= boxes.shape[0] or boxes.shape[:2] != agent_mask.shape:
                continue
            valid_count += 1
            ego_box = np.asarray(
                [
                    predictions[sample_idx, index, 0],
                    predictions[sample_idx, index, 1],
                    predictions[sample_idx, index, 2],
                    ego_length_m,
                    ego_width_m,
                ],
                dtype=np.float32,
            )
            if any(
                _boxes_intersect(ego_box, boxes[index, agent_idx])
                for agent_idx in np.flatnonzero(agent_mask[index])
            ):
                collision_count += 1
        rate_name = f"collision_rate_{name}"
        metrics[f"collision_valid_{name}"] = valid_count
        metrics[f"collision_count_{name}"] = collision_count
        if valid_count == 0:
            metrics[rate_name] = float("nan")
            continue
        value = float(collision_count / valid_count)
        metrics[rate_name] = value
        rates.append(value)
    metrics["collision_available"] = bool(rates)
    metrics["collision_rate_avg"] = float(np.mean(rates)) if rates else float("nan")
    return metrics


def _boxes_intersect(box_a: np.ndarray, box_b: np.ndarray) -> bool:
    corners_a = _box_corners(box_a)
    corners_b = _box_corners(box_b)
    axes = (
        corners_a[1] - corners_a[0],
        corners_a[3] - corners_a[0],
        corners_b[1] - corners_b[0],
        corners_b[3] - corners_b[0],
    )
    for axis in axes:
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-6:
            continue
        unit = axis / norm
        projection_a = corners_a @ unit
        projection_b = corners_b @ unit
        if float(projection_a.max()) < float(projection_b.min()) or float(projection_b.max()) < float(
            projection_a.min()
        ):
            return False
    return True


def _box_corners(box_xy_yaw_lw: np.ndarray) -> np.ndarray:
    x, y, yaw, length, width = [float(value) for value in box_xy_yaw_lw]
    half_l = max(length, 0.0) * 0.5
    half_w = max(width, 0.0) * 0.5
    local = np.asarray(
        [[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w]],
        dtype=np.float32,
    )
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    rotation = np.asarray([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]], dtype=np.float32)
    return local @ rotation.T + np.asarray([x, y], dtype=np.float32)


def evaluate_nuscenes_checkpoint(
    *,
    config_yaml: str | Path,
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    output_path: str | Path | None = None,
    window_root: str | Path | None = None,
    image_root: str | Path | None = None,
    baseline_manifest_path: str | Path | None = None,
    baseline_window_root: str | Path | None = None,
    min_l2_relative_improvement: float = 0.05,
    image_size: tuple[int, int] | None = None,
    batch_size: int = 16,
    num_workers: int = 4,
    device: str | None = None,
) -> dict[str, Any]:
    from omegaconf import OmegaConf

    from starVLA.model.framework.base_framework import build_framework
    from starVLA.model.framework.share_tools import apply_config_compat

    cfg = OmegaConf.load(config_yaml)
    cfg = apply_config_compat(cfg)
    framework_name = str(cfg.framework.get("name", "unknown"))
    config_run_id = str(cfg.get("run_id", ""))
    run_id = _infer_run_id(checkpoint_path, config_run_id)
    model = build_framework(cfg)
    load_result = model.load_state_dict(_load_state_dict(checkpoint_path), strict=False)

    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(selected_device)
    model.eval()

    vla_cfg = cfg.datasets.vla_data
    dataset = DrivingManifestDataset(
        manifest_path,
        window_root=window_root,
        image_root=image_root,
        camera_names=vla_cfg.get("camera_names"),
        image_size=image_size if image_size is not None else vla_cfg.get("image_size"),
        include_state=bool(vla_cfg.get("include_state", False)),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=_identity_collate,
        num_workers=num_workers,
        pin_memory=selected_device.type == "cuda",
    )

    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    future_agents: list[dict[str, Any] | None] = []
    with torch.no_grad():
        for examples in dataloader:
            output = model.predict_action(examples)
            predictions.append(np.asarray(output["normalized_actions"], dtype=np.float32))
            targets.append(np.stack([np.asarray(example["action"], dtype=np.float32) for example in examples]))
            masks.append(np.stack([np.asarray(example["action_mask"], dtype=np.bool_) for example in examples]))
            future_agents.extend(example.get("future_agents") for example in examples)

    prediction_array = np.concatenate(predictions)
    target_array = np.concatenate(targets)
    mask_array = np.concatenate(masks)
    metrics = planning_l2_metrics(prediction_array, target_array, mask_array)
    collision_metrics = planning_collision_metrics(prediction_array, mask_array, future_agents)
    collision_available = bool(collision_metrics["collision_available"])
    baseline_metrics: dict[str, Any] | None = None
    l2_gate: dict[str, Any] | None = None
    if baseline_manifest_path is not None:
        train_targets, train_masks = load_manifest_action_arrays(
            baseline_manifest_path,
            window_root=baseline_window_root,
        )
        baseline_metrics = planning_l2_baseline_metrics(
            train_targets=train_targets,
            train_masks=train_masks,
            val_targets=target_array,
            val_masks=mask_array,
        )
        l2_gate = planning_l2_readiness_gate(
            metrics,
            baseline_metrics,
            min_relative_improvement=min_l2_relative_improvement,
        )
    result: dict[str, Any] = {
        "benchmark": "nuscenes",
        "dataset": "nuScenes full trainval",
        "framework": framework_name,
        "run_id": run_id,
        "config_run_id": config_run_id,
        "metric_scope": "starvla_open_loop_model",
        "claim_scope": "model_eval_not_official_leaderboard",
        "paper_metric_shape": "planning_l2_1s_2s_3s_avg",
        "metric_units": "meters",
        "metric_direction": "lower_is_better",
        "collision_available": collision_available,
        "collision_note": "BEV ego-box vs future-agent-box collision rate." if collision_available else (
            "Canonical nuScenes manifest lacks future agent boxes for collision-rate evaluation."
        ),
        "config_yaml": str(config_yaml),
        "manifest_path": str(manifest_path),
        "checkpoint_path": str(_resolve_checkpoint_path(checkpoint_path)),
        "missing_keys": list(load_result.missing_keys),
        "unexpected_keys": list(load_result.unexpected_keys),
        **metrics,
        **collision_metrics,
    }
    if baseline_metrics is not None:
        result["baselines"] = baseline_metrics
    if l2_gate is not None:
        result["l2_gate"] = l2_gate
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _parse_size(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    parts = value.lower().replace("x", ",").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("image size must be WIDTHxHEIGHT")
    return (int(parts[0]), int(parts[1]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained StarVLA checkpoint on a nuScenes manifest.")
    parser.add_argument("--config-yaml", required=True)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--window-root")
    parser.add_argument("--image-root")
    parser.add_argument("--baseline-manifest-path")
    parser.add_argument("--baseline-window-root")
    parser.add_argument("--min-l2-relative-improvement", type=float, default=0.05)
    parser.add_argument("--image-size", type=_parse_size)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device")
    args = parser.parse_args(argv)

    result = evaluate_nuscenes_checkpoint(
        config_yaml=args.config_yaml,
        manifest_path=args.manifest_path,
        checkpoint_path=args.checkpoint_path,
        output_path=args.output_path,
        window_root=args.window_root,
        image_root=args.image_root,
        baseline_manifest_path=args.baseline_manifest_path,
        baseline_window_root=args.baseline_window_root,
        min_l2_relative_improvement=args.min_l2_relative_improvement,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
