"""Public-safe formal training plan for StarVLA-Drive.

These rows describe real, long-running training launches without embedding
private DWC/CPFS paths. Launchers pass the actual manifests and output roots via
environment variables or CLI overrides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class FormalTrainingPlanEntry:
    run_id: str
    framework_name: str
    dataset: str
    priority: str
    config: str
    train_manifest_env: str
    train_root_env: str
    val_manifest_env: str
    val_root_env: str
    run_root_env: str
    max_train_steps: int
    accelerator: str
    metric_artifact: str
    metric_scope: str
    status: str
    claim_boundary: str
    done_check: tuple[str, ...]


FORMAL_TRAINING_PLAN: tuple[FormalTrainingPlanEntry, ...] = (
    FormalTrainingPlanEntry(
        run_id="starvla_nusc_opendrive_full",
        framework_name="OpenDriveVLACompat",
        dataset="nuScenes full trainval",
        priority="P0-full",
        config="examples/nuScenes/train_files/opendrive_vla_compat_full.yaml",
        train_manifest_env="STARVLA_DWC_NUSCENES_TRAIN_MANIFEST",
        train_root_env="STARVLA_DWC_NUSCENES_TRAIN_ROOT",
        val_manifest_env="STARVLA_DWC_NUSCENES_VAL_MANIFEST",
        val_root_env="STARVLA_DWC_NUSCENES_VAL_ROOT",
        run_root_env="STARVLA_DWC_RUN_ROOT",
        max_train_steps=50000,
        accelerator="accelerate 16-process bf16",
        metric_artifact="nuscenes_val_planning_metrics.json",
        metric_scope="StarVLA open-loop L2@1s/2s/3s/Avg",
        status="full_training_launch_ready",
        claim_boundary=(
            "Full nuScenes trajectory training proves StarVLA-native trainability and "
            "open-loop L2 after completion; it is not a faithful OpenDriveVLA paper "
            "or collision-rate claim until upstream recipe and official metrics are mapped."
        ),
        done_check=(
            "train manifest validates with full train split records",
            "val manifest validates with full val split records",
            "50k-step training exits successfully and saves final_model",
            "nuscenes_planning_eval writes l2_1s, l2_2s, l2_3s, and l2_avg",
        ),
    ),
    FormalTrainingPlanEntry(
        run_id="starvla_nusc_fsdrive_full",
        framework_name="FSDriveCompat",
        dataset="nuScenes full trainval",
        priority="P0-full",
        config="examples/nuScenes/train_files/fsdrive_compat_full.yaml",
        train_manifest_env="STARVLA_DWC_NUSCENES_TRAIN_MANIFEST",
        train_root_env="STARVLA_DWC_NUSCENES_TRAIN_ROOT",
        val_manifest_env="STARVLA_DWC_NUSCENES_VAL_MANIFEST",
        val_root_env="STARVLA_DWC_NUSCENES_VAL_ROOT",
        run_root_env="STARVLA_DWC_RUN_ROOT",
        max_train_steps=50000,
        accelerator="accelerate 16-process bf16",
        metric_artifact="nuscenes_val_planning_metrics.json",
        metric_scope="StarVLA open-loop L2@1s/2s/3s/Avg",
        status="full_training_launch_ready",
        claim_boundary=(
            "This is a StarVLA-native FSDrive-compatible training row. It becomes "
            "paper-comparable only after FSDrive upstream preprocessing, visual-reasoning "
            "targets, and nuScenes L2/collision evaluation are mapped."
        ),
        done_check=(
            "train manifest validates with full train split records",
            "val manifest validates with full val split records",
            "50k-step training exits successfully and saves final_model",
            "nuscenes_planning_eval writes l2_1s, l2_2s, l2_3s, and l2_avg",
        ),
    ),
    FormalTrainingPlanEntry(
        run_id="starvla_nusc_colavla_full",
        framework_name="ColaVLACompat",
        dataset="nuScenes full trainval",
        priority="P0-full",
        config="examples/nuScenes/train_files/colavla_compat_full.yaml",
        train_manifest_env="STARVLA_DWC_NUSCENES_TRAIN_MANIFEST",
        train_root_env="STARVLA_DWC_NUSCENES_TRAIN_ROOT",
        val_manifest_env="STARVLA_DWC_NUSCENES_VAL_MANIFEST",
        val_root_env="STARVLA_DWC_NUSCENES_VAL_ROOT",
        run_root_env="STARVLA_DWC_RUN_ROOT",
        max_train_steps=50000,
        accelerator="accelerate 16-process bf16",
        metric_artifact="nuscenes_val_planning_metrics.json",
        metric_scope="StarVLA open-loop L2@1s/2s/3s/Avg",
        status="full_training_launch_ready",
        claim_boundary=(
            "This is a StarVLA-native ColaVLA-compatible full-training row. "
            "Closed-loop or paper-level ColaVLA claims require upstream latent-reasoning "
            "recipe conversion and benchmark-specific official artifacts."
        ),
        done_check=(
            "train manifest validates with full train split records",
            "val manifest validates with full val split records",
            "50k-step training exits successfully and saves final_model",
            "nuscenes_planning_eval writes l2_1s, l2_2s, l2_3s, and l2_avg",
        ),
    ),
)


def framework_names(entries: Iterable[FormalTrainingPlanEntry] = FORMAL_TRAINING_PLAN) -> tuple[str, ...]:
    return tuple(entry.framework_name for entry in entries)


def markdown_table(entries: Iterable[FormalTrainingPlanEntry] = FORMAL_TRAINING_PLAN) -> str:
    rows = [
        "| Framework | Dataset | Config | Steps | Metric Artifact | Status | Claim Boundary |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        rows.append(
            "| "
            f"`{entry.framework_name}` | "
            f"{entry.dataset} | "
            f"`{entry.config}` | "
            f"`{entry.max_train_steps}` | "
            f"`{entry.metric_artifact}` | "
            f"`{entry.status}` | "
            f"{entry.claim_boundary} |"
        )
    return "\n".join(rows)
