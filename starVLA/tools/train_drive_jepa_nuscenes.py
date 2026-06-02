"""Train and evaluate Drive-JEPA on canonical nuScenes manifests.

This runner is deliberately lighter than `starVLA.training.train_starvla`: it
uses the same canonical manifest dataloader and framework registry, but avoids
Accelerate, DeepSpeed, Transformers, and W&B so public fixture and DWC manifest
gates can run in a minimal environment.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import torch

from starVLA.canonical import read_manifest
from starVLA.dataloader import build_dataloader
from starVLA.eval.nuscenes_planning_eval import (
    load_manifest_action_arrays,
    planning_collision_metrics,
    planning_l2_baseline_metrics,
    planning_l2_metrics,
    planning_l2_readiness_gate,
)
from starVLA.model.framework.base_framework import build_framework

DEFAULT_MANIFEST = "examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_WINDOW_ROOT = "examples/nuScenes/fixtures/manifest_smoke"
FORMAT_VERSION = "starvla_drive_jepa_nuscenes_train_v1"


@dataclass(frozen=True)
class DriveJEPANuScenesTrainConfig:
    """Configuration for a Drive-JEPA canonical-manifest training run."""

    manifest_path: str | Path = DEFAULT_MANIFEST
    window_root: str | Path = DEFAULT_WINDOW_ROOT
    image_root: str | Path | None = DEFAULT_WINDOW_ROOT
    eval_manifest_path: str | Path | None = None
    eval_window_root: str | Path | None = None
    eval_image_root: str | Path | None = None
    output_dir: str | Path = "outputs/starvla_drive/drive_jepa_nuscenes_smoke"
    baseline_manifest_path: str | Path | None = None
    baseline_window_root: str | Path | None = None
    max_train_steps: int = 100
    learning_rate: float = 1e-3
    seed: int = 7
    device: str = "auto"
    image_size: tuple[int, int] = (64, 64)
    batch_size: int = 1
    num_workers: int = 0
    action_horizon: int = 3
    action_dim: int = 6
    context_dim: int = 16
    proposal_num: int = 4
    ref_num: int = 2
    tf_num_head: int = 4
    tf_d_ffn: int = 32
    progress_every: int = 100
    max_grad_norm: float | None = 10.0
    trajectory_weight: float = 1.0
    score_weight: float = 0.1
    mtd_weight: float = 0.2
    inter_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.max_train_steps <= 0:
            raise ValueError("max_train_steps must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if self.progress_every < 0:
            raise ValueError("progress_every must be non-negative")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive when set")
        if len(self.image_size) != 2:
            raise ValueError("image_size must be a (width, height) tuple")


def train_drive_jepa_nuscenes(config: DriveJEPANuScenesTrainConfig) -> dict[str, Any]:
    """Train Drive-JEPA and write checkpoint, train report, and metrics artifacts."""

    manifest_path = Path(config.manifest_path)
    window_root = Path(config.window_root)
    eval_manifest_path = Path(config.eval_manifest_path) if config.eval_manifest_path is not None else manifest_path
    eval_window_root = Path(config.eval_window_root) if config.eval_window_root is not None else window_root
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest_path not found: {manifest_path}")
    if not window_root.exists():
        raise FileNotFoundError(f"window_root not found: {window_root}")
    if not eval_manifest_path.exists():
        raise FileNotFoundError(f"eval_manifest_path not found: {eval_manifest_path}")
    if not eval_window_root.exists():
        raise FileNotFoundError(f"eval_window_root not found: {eval_window_root}")
    record_count = len(read_manifest(manifest_path))
    if record_count <= 0:
        raise ValueError(f"manifest has no records: {manifest_path}")

    output_dir = Path(config.output_dir)
    metrics_dir = output_dir / "metrics"
    final_dir = output_dir / "final_model"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = _resolve_device(config.device)
    cfg = _make_runtime_cfg(config, output_dir=output_dir, shuffle=True)
    eval_cfg = _make_runtime_cfg(config, output_dir=output_dir, shuffle=False, eval_mode=True)

    loader = build_dataloader(cfg, dataset_py="manifest_dataset")
    eval_batch = next(iter(build_dataloader(eval_cfg, dataset_py="manifest_dataset")))
    model = build_framework(cfg).to(device)
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise ValueError("DriveJEPAPlanner has no trainable parameters")

    initial_loss = _batch_loss(model, eval_batch, device)
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate)
    iterator = iter(loader)
    loss_history: list[dict[str, float | int]] = []
    progress_path = output_dir / "train_progress.jsonl"
    progress_path.write_text(
        json.dumps({"event": "start", "records": int(record_count), "initial_loss": round(initial_loss, 8)})
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps({"event": "start", "records": int(record_count), "initial_loss": round(initial_loss, 8)}),
        flush=True,
    )
    for step in range(1, config.max_train_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model.forward(batch)
        loss = output.get("action_loss")
        if loss is None:
            raise ValueError("DriveJEPAPlanner.forward did not return action_loss")
        if not bool(torch.isfinite(loss).detach().cpu()):
            raise ValueError(f"non-finite action_loss at step {step}: {float(loss.detach().cpu())}")
        loss.backward()
        grad_norm = _grad_norm(params)
        clipped_grad_norm = grad_norm
        if config.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
            clipped_grad_norm = _grad_norm(params)
        optimizer.step()
        loss_history.append(
            {
                "step": step,
                "loss": round(float(loss.detach().cpu()), 8),
                "grad_norm": round(grad_norm, 8),
                "clipped_grad_norm": round(clipped_grad_norm, 8),
            }
        )
        if config.progress_every and (step == 1 or step % config.progress_every == 0):
            progress = {
                "event": "train_step",
                "step": step,
                "max_train_steps": int(config.max_train_steps),
                "loss": round(float(loss.detach().cpu()), 8),
                "grad_norm": round(grad_norm, 8),
                "clipped_grad_norm": round(clipped_grad_norm, 8),
            }
            with progress_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(progress, sort_keys=True) + "\n")
            print(json.dumps(progress, sort_keys=True), flush=True)

    final_loss = _batch_loss(model, eval_batch, device)
    checkpoint_path = final_dir / "pytorch_model.pt"
    torch.save(model.state_dict(), checkpoint_path)

    metrics = evaluate_drive_jepa_nuscenes_model(
        model,
        eval_cfg,
        device=device,
        baseline_manifest_path=config.baseline_manifest_path,
        baseline_window_root=config.baseline_window_root,
    )
    metrics_path = metrics_dir / "nuscenes_planning_metrics.json"
    metrics_path.write_text(json.dumps(_json_safe(metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    train_report = {
        "format": FORMAT_VERSION,
        "status": "pass" if final_loss <= initial_loss and metrics["metric_gate"]["status"] == "pass" else "fail",
        "train": {
            "steps": int(config.max_train_steps),
            "records": int(record_count),
            "initial_loss": round(initial_loss, 8),
            "final_loss": round(final_loss, 8),
            "loss_delta": round(initial_loss - final_loss, 8),
            "loss_history": loss_history,
        },
        "metrics": metrics,
        "artifacts": {
            "checkpoint_path": str(checkpoint_path),
            "metrics_path": str(metrics_path),
            "train_report_path": str(output_dir / "train_report.json"),
            "dataset_statistics_path": str(output_dir / "dataset_statistics.json"),
            "train_progress_path": str(progress_path),
        },
        "claim_boundary": (
            "This artifact proves Drive-JEPA trains and evaluates on a canonical nuScenes manifest. "
            "Fixture/debug metrics are not official nuScenes leaderboard or NAVSIM PDMS claims."
        ),
    }
    train_report_path = output_dir / "train_report.json"
    train_report_path.write_text(json.dumps(_json_safe(train_report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _json_safe(train_report)


def evaluate_drive_jepa_nuscenes_model(
    model: torch.nn.Module,
    cfg: SimpleNamespace,
    *,
    device: torch.device,
    baseline_manifest_path: str | Path | None = None,
    baseline_window_root: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a trained Drive-JEPA model with StarVLA open-loop L2 metrics."""

    model.eval()
    loader = build_dataloader(cfg, dataset_py="manifest_dataset")
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    future_agents: list[dict[str, Any] | None] = []
    with torch.no_grad():
        for examples in loader:
            output = model.predict_action(examples)
            predictions.append(np.asarray(output["normalized_actions"], dtype=np.float32))
            targets.append(np.stack([np.asarray(example["action"], dtype=np.float32) for example in examples]))
            masks.append(np.stack([np.asarray(example["action_mask"], dtype=np.bool_) for example in examples]))
            future_agents.extend(example.get("future_agents") for example in examples)

    prediction_array = np.concatenate(predictions)
    target_array = np.concatenate(targets)
    mask_array = np.concatenate(masks)
    l2_metrics = planning_l2_metrics(prediction_array, target_array, mask_array)
    collision_metrics = planning_collision_metrics(prediction_array, mask_array, future_agents)
    result: dict[str, Any] = {
        "benchmark": "nuscenes",
        "dataset": "nuScenes canonical manifest",
        "framework": "DriveJEPAPlanner",
        "metric_scope": "starvla_open_loop_fixture_debug",
        "claim_scope": "model_eval_not_official_leaderboard",
        "debug_only": baseline_manifest_path is None,
        "metric_units": "meters",
        "metric_direction": "lower_is_better",
        "manifest_path": str(cfg.datasets.vla_data.manifest_path),
        **l2_metrics,
        **collision_metrics,
    }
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
        result["baselines"] = baseline_metrics
        result["l2_gate"] = planning_l2_readiness_gate(l2_metrics, baseline_metrics)
        gate_passed = bool(result["l2_gate"]["passed"])
        result["metric_gate"] = {
            "status": "pass" if gate_passed else "fail",
            "reason": result["l2_gate"]["reason"],
            "baseline_name": result["l2_gate"]["baseline_name"],
        }
    else:
        l2_avg = _finite_float(l2_metrics.get("l2_avg"))
        result["metric_gate"] = {
            "status": "pass" if l2_avg is not None and l2_metrics.get("records", 0) > 0 else "fail",
            "reason": "finite_fixture_debug_l2" if l2_avg is not None else "missing_finite_l2",
            "baseline_name": None,
        }
    return result


def _make_runtime_cfg(
    config: DriveJEPANuScenesTrainConfig,
    *,
    output_dir: Path,
    shuffle: bool,
    eval_mode: bool = False,
) -> SimpleNamespace:
    manifest_path = config.eval_manifest_path if eval_mode and config.eval_manifest_path is not None else config.manifest_path
    window_root = config.eval_window_root if eval_mode and config.eval_window_root is not None else config.window_root
    image_root = config.eval_image_root if eval_mode and config.eval_image_root is not None else config.image_root
    return SimpleNamespace(
        output_dir=str(output_dir),
        framework=SimpleNamespace(
            name="DriveJEPAPlanner",
            action_horizon=config.action_horizon,
            action_dim=config.action_dim,
            context_dim=config.context_dim,
            proposal_num=config.proposal_num,
            ref_num=config.ref_num,
            tf_num_head=config.tf_num_head,
            tf_d_ffn=config.tf_d_ffn,
            trajectory_weight=config.trajectory_weight,
            score_weight=config.score_weight,
            mtd_weight=config.mtd_weight,
            inter_weight=config.inter_weight,
        ),
        datasets=SimpleNamespace(
            vla_data=SimpleNamespace(
                manifest_path=str(manifest_path),
                window_root=str(window_root),
                image_root=str(image_root or window_root),
                image_size=tuple(config.image_size),
                include_state=True,
                per_device_batch_size=config.batch_size,
                num_workers=config.num_workers,
                shuffle=shuffle,
            )
        ),
    )


def _batch_loss(model: torch.nn.Module, batch: Sequence[dict[str, Any]], device: torch.device) -> float:
    del device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        output = model.forward(batch)
        loss = output.get("action_loss")
        if loss is None:
            raise ValueError("DriveJEPAPlanner.forward did not return action_loss")
        value = float(loss.detach().cpu())
    model.train(was_training)
    return value


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda_if_available":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return selected


def _grad_norm(params: Sequence[torch.nn.Parameter]) -> float:
    total = 0.0
    for param in params:
        if param.grad is not None:
            total += float(param.grad.detach().norm().cpu())
    return total


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def _parse_image_size(value: str) -> tuple[int, int]:
    parts = value.lower().replace("x", ",").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("image size must be WIDTHxHEIGHT")
    return (int(parts[0]), int(parts[1]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", default=DEFAULT_MANIFEST)
    parser.add_argument("--window-root", default=DEFAULT_WINDOW_ROOT)
    parser.add_argument("--image-root")
    parser.add_argument("--eval-manifest-path")
    parser.add_argument("--eval-window-root")
    parser.add_argument("--eval-image-root")
    parser.add_argument("--output-dir", default="outputs/starvla_drive/drive_jepa_nuscenes_smoke")
    parser.add_argument("--baseline-manifest-path")
    parser.add_argument("--baseline-window-root")
    parser.add_argument("--max-train-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image-size", type=_parse_image_size, default=(64, 64))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=6)
    parser.add_argument("--action-dim", type=int, default=6)
    parser.add_argument("--context-dim", type=int, default=16)
    parser.add_argument("--proposal-num", type=int, default=4)
    parser.add_argument("--ref-num", type=int, default=2)
    parser.add_argument("--tf-num-head", type=int, default=4)
    parser.add_argument("--tf-d-ffn", type=int, default=32)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--trajectory-weight", type=float, default=1.0)
    parser.add_argument("--score-weight", type=float, default=0.1)
    parser.add_argument("--mtd-weight", type=float, default=0.2)
    parser.add_argument("--inter-weight", type=float, default=0.0)
    args = parser.parse_args(argv)

    result = train_drive_jepa_nuscenes(
        DriveJEPANuScenesTrainConfig(
            manifest_path=args.manifest_path,
            window_root=args.window_root,
            image_root=args.image_root or args.window_root,
            eval_manifest_path=args.eval_manifest_path,
            eval_window_root=args.eval_window_root,
            eval_image_root=args.eval_image_root,
            output_dir=args.output_dir,
            baseline_manifest_path=args.baseline_manifest_path,
            baseline_window_root=args.baseline_window_root,
            max_train_steps=args.max_train_steps,
            learning_rate=args.learning_rate,
            seed=args.seed,
            device=args.device,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            action_horizon=args.action_horizon,
            action_dim=args.action_dim,
            context_dim=args.context_dim,
            proposal_num=args.proposal_num,
            ref_num=args.ref_num,
            tf_num_head=args.tf_num_head,
            tf_d_ffn=args.tf_d_ffn,
            progress_every=args.progress_every,
            max_grad_norm=args.max_grad_norm,
            trajectory_weight=args.trajectory_weight,
            score_weight=args.score_weight,
            mtd_weight=args.mtd_weight,
            inter_weight=args.inter_weight,
        )
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "steps": result["train"]["steps"],
                "initial_loss": result["train"]["initial_loss"],
                "final_loss": result["train"]["final_loss"],
                "l2_avg": result["metrics"]["l2_avg"],
                "metric_gate": result["metrics"]["metric_gate"]["status"],
                "train_report": result["artifacts"]["train_report_path"],
            },
            sort_keys=True,
        )
    )
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
