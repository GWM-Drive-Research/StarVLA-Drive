"""Submit upstream-code nuScenes reproduction jobs to Aliyun DLC.

This launcher is for faithful reproduction work where StarVLA owns the
submission, artifact gates, and evidence boundary, while the training command
stays inside the released upstream repository. It must not be confused with
StarVLA-native compatibility wrappers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from starVLA.model.framework.reproductions.upstream_nuscenes_recipes import COLAVLA_NUSCENES_RECIPE

FORMAT_VERSION = "starvla_upstream_nuscenes_dlc_submission_v1"

DEFAULT_WORKSPACE_ID = os.environ.get("STARVLA_DLC_WORKSPACE_ID", "")
DEFAULT_RESOURCE_ID = os.environ.get("STARVLA_DLC_RESOURCE_ID", "")
DEFAULT_IMAGE = os.environ.get("STARVLA_DLC_IMAGE", "")
DEFAULT_DATA_MOUNT = os.environ.get("STARVLA_DLC_DATA_MOUNT", "")
DEFAULT_WORKER_COUNT = "1"
DEFAULT_WORKER_CPU = "176"
DEFAULT_WORKER_GPU = "16"
DEFAULT_WORKER_MEMORY = "1700Gi"
DEFAULT_WORKER_SHARED_MEMORY = "1600Gi"
DEFAULT_PRIORITY = 9
DEFAULT_OVERSOLD_TYPE = "ForbiddenQuotaOverSold"
DEFAULT_AIMASTER_ARGS = (
    "--job-execution-mode=Sync "
    "--enable-job-restart=True "
    "--max-num-of-job-restart=1 "
    "--enable-job-hang-detection=True "
    "--enable-job-hang-auto-pystack=True "
    "--job-hang-interval=1200 "
    "--fault-tolerant-policy=OnFailure"
)

AlgorithmName = Literal[
    "autovla",
    "autovla_data",
    "autovla_sft",
    "autovla_eval",
    "colavla",
    "colavla_overfit",
    "colavla_eval",
    "fsdrive",
    "fsdrive_data",
    "fsdrive_train",
    "fsdrive_eval",
    "onedrive_stage1",
    "onedrive_stage2",
    "onedrive_stage3",
    "onedrive_eval",
    "sparseoccvla_stage1",
    "sparseoccvla_stage3",
    "sparseoccvla_eval",
]
FSDrivePhase = Literal["full", "data", "train", "eval"]
AutoVLAPhase = Literal["full", "data", "sft", "eval"]
OneDrivePhase = Literal["stage1", "stage2", "stage3", "eval"]


@dataclass(frozen=True)
class UpstreamNuscenesJob:
    """Resolved DLC submission row for one upstream reproduction job."""

    algorithm: AlgorithmName
    display_name: str
    run_id: str
    command: str
    workspace_id: str
    resource_id: str
    image: str
    data_source_uri: str
    data_mount: str
    worker_count: str
    worker_cpu: str
    worker_gpu: str
    worker_memory: str
    worker_shared_memory: str
    priority: int
    oversold_type: str
    aimaster_args: str
    claim_boundary: str

    def argv(self, dlc_bin: str) -> list[str]:
        """Return the exact ``dlc submit pytorchjob`` argv."""

        argv = [
            dlc_bin,
            "submit",
            "pytorchjob",
            "--name",
            self.display_name,
            "--workspace_id",
            self.workspace_id,
            "--resource_id",
            self.resource_id,
            "--priority",
            str(self.priority),
            "--workers",
            self.worker_count,
            "--worker_cpu",
            self.worker_cpu,
            "--worker_gpu",
            self.worker_gpu,
            "--worker_memory",
            self.worker_memory,
            "--worker_shared_memory",
            self.worker_shared_memory,
            "--worker_image",
            self.image,
            "--data_source_uris",
            f"{self.data_source_uri}::{self.data_mount}",
            "--command",
            self.command,
        ]
        if self.oversold_type:
            argv.extend(["--oversold_type", self.oversold_type])
        if self.aimaster_args:
            argv.extend(["--aimaster_args", self.aimaster_args])
        return argv

    def to_dict(self, *, dlc_bin: str, status: str = "planned", job_id: str = "") -> dict[str, Any]:
        """Return a reviewable JSON row."""

        return {
            "algorithm": self.algorithm,
            "display_name": self.display_name,
            "run_id": self.run_id,
            "workspace_id": self.workspace_id,
            "resource_id": self.resource_id,
            "image": self.image,
            "data_source_uri": self.data_source_uri,
            "data_mount": self.data_mount,
            "worker_count": self.worker_count,
            "worker_cpu": self.worker_cpu,
            "worker_gpu": self.worker_gpu,
            "worker_memory": self.worker_memory,
            "worker_shared_memory": self.worker_shared_memory,
            "priority": self.priority,
            "oversold_type": self.oversold_type,
            "aimaster_args": self.aimaster_args,
            "claim_boundary": self.claim_boundary,
            "command": self.command,
            "argv": self.argv(dlc_bin),
            "status": status,
            "job_id": job_id,
        }


def build_upstream_nuscenes_job(
    *,
    algorithm: AlgorithmName,
    workspace_id: str,
    resource_id: str,
    image: str,
    data_source_uri: str,
    data_mount: str,
    code_root: str,
    env_path: str,
    mmlab_root: str,
    nuscenes_root: str,
    artifact_root: str,
    output_root: str,
    suffix: str,
    worker_count: str = DEFAULT_WORKER_COUNT,
    worker_cpu: str = DEFAULT_WORKER_CPU,
    worker_gpu: str = DEFAULT_WORKER_GPU,
    worker_memory: str = DEFAULT_WORKER_MEMORY,
    worker_shared_memory: str = DEFAULT_WORKER_SHARED_MEMORY,
    priority: int = DEFAULT_PRIORITY,
    oversold_type: str = DEFAULT_OVERSOLD_TYPE,
    aimaster_args: str = DEFAULT_AIMASTER_ARGS,
    autovla_data_run_id: str = "",
    autovla_sft_run_id: str = "",
    autovla_checkpoint_path: str = "",
    colavla_train_run_id: str = "",
    colavla_checkpoint_path: str = "",
    colavla_resume_from: str = "",
    colavla_allow_released_eval_checkpoint: bool = False,
    colavla_lr_scale: str = "",
    colavla_grad_clip: str = "",
    colavla_max_iters: str = "",
    colavla_eval_interval: str = "",
    colavla_checkpoint_interval: str = "",
    colavla_overfit_size: str = "",
    fsdrive_train_run_id: str = "",
    fsdrive_model_path: str = "",
    sparseoccvla_checkpoint_path: str = "",
    sparseoccvla_text_asset_root: str = "",
) -> UpstreamNuscenesJob:
    """Build one upstream-code DLC job without submitting it."""

    if algorithm == "autovla":
        run_id = f"autovla_nuscenes_upstream_{suffix}"
        display_name = f"starvla-upstream-autovla-nusc-{suffix}"
        command = _build_autovla_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="full",
            data_run_id=autovla_data_run_id,
            sft_run_id=autovla_sft_run_id,
            checkpoint_path=autovla_checkpoint_path,
        )
    elif algorithm == "autovla_data":
        run_id = f"autovla_nuscenes_data_upstream_{suffix}"
        display_name = f"starvla-upstream-autovla-data-nusc-{suffix}"
        command = _build_autovla_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="data",
            data_run_id=autovla_data_run_id,
            sft_run_id=autovla_sft_run_id,
            checkpoint_path=autovla_checkpoint_path,
        )
    elif algorithm == "autovla_sft":
        run_id = f"autovla_nuscenes_sft_upstream_{suffix}"
        display_name = f"starvla-upstream-autovla-sft-nusc-{suffix}"
        command = _build_autovla_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="sft",
            data_run_id=autovla_data_run_id,
            sft_run_id=autovla_sft_run_id,
            checkpoint_path=autovla_checkpoint_path,
        )
    elif algorithm == "autovla_eval":
        run_id = f"autovla_nuscenes_eval_upstream_{suffix}"
        display_name = f"starvla-upstream-autovla-eval-nusc-{suffix}"
        command = _build_autovla_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="eval",
            data_run_id=autovla_data_run_id,
            sft_run_id=autovla_sft_run_id,
            checkpoint_path=autovla_checkpoint_path,
        )
    elif algorithm == "colavla":
        run_id = f"colavla_nuscenes_upstream_{suffix}"
        display_name = f"starvla-upstream-colavla-nusc-{suffix}"
        command = _build_colavla_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="train",
            resume_from=colavla_resume_from,
            lr_scale=colavla_lr_scale,
            grad_clip=colavla_grad_clip,
            max_iters=colavla_max_iters,
            eval_interval=colavla_eval_interval,
            checkpoint_interval=colavla_checkpoint_interval,
            overfit_size=colavla_overfit_size,
        )
    elif algorithm == "colavla_overfit":
        run_id = f"colavla_nuscenes_overfit_upstream_{suffix}"
        display_name = f"starvla-upstream-colavla-overfit-nusc-{suffix}"
        command = _build_colavla_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="overfit",
            lr_scale=colavla_lr_scale,
            grad_clip=colavla_grad_clip,
            max_iters=colavla_max_iters,
            eval_interval=colavla_eval_interval,
            checkpoint_interval=colavla_checkpoint_interval,
            overfit_size=colavla_overfit_size,
        )
    elif algorithm == "colavla_eval":
        run_id = f"colavla_nuscenes_eval_upstream_{suffix}"
        display_name = f"starvla-upstream-colavla-eval-nusc-{suffix}"
        command = _build_colavla_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="eval",
            train_run_id=colavla_train_run_id,
            checkpoint_path=colavla_checkpoint_path,
            allow_released_eval_checkpoint=colavla_allow_released_eval_checkpoint,
            lr_scale=colavla_lr_scale,
            grad_clip=colavla_grad_clip,
            max_iters=colavla_max_iters,
            eval_interval=colavla_eval_interval,
            checkpoint_interval=colavla_checkpoint_interval,
            overfit_size=colavla_overfit_size,
        )
    elif algorithm == "fsdrive":
        run_id = f"fsdrive_nuscenes_upstream_{suffix}"
        display_name = f"starvla-upstream-fsdrive-nusc-{suffix}"
        command = _build_fsdrive_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="full",
        )
    elif algorithm == "fsdrive_data":
        run_id = f"fsdrive_nuscenes_data_upstream_{suffix}"
        display_name = f"starvla-upstream-fsdrive-data-nusc-{suffix}"
        command = _build_fsdrive_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="data",
        )
    elif algorithm == "fsdrive_train":
        run_id = f"fsdrive_nuscenes_train_upstream_{suffix}"
        display_name = f"starvla-upstream-fsdrive-train-nusc-{suffix}"
        command = _build_fsdrive_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="train",
        )
    elif algorithm == "fsdrive_eval":
        run_id = f"fsdrive_nuscenes_eval_upstream_{suffix}"
        display_name = f"starvla-upstream-fsdrive-eval-nusc-{suffix}"
        command = _build_fsdrive_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="eval",
            train_run_id=fsdrive_train_run_id,
            model_path=fsdrive_model_path,
        )
    elif algorithm == "onedrive_stage1":
        run_id = f"onedrive_stage1_nuscenes_upstream_{suffix}"
        display_name = f"starvla-upstream-onedrive-stage1-nusc-{suffix}"
        command = _build_onedrive_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="stage1",
        )
    elif algorithm == "onedrive_stage2":
        run_id = f"onedrive_stage2_nuscenes_upstream_{suffix}"
        display_name = f"starvla-upstream-onedrive-stage2-nusc-{suffix}"
        command = _build_onedrive_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="stage2",
        )
    elif algorithm == "onedrive_stage3":
        run_id = f"onedrive_stage3_nuscenes_upstream_{suffix}"
        display_name = f"starvla-upstream-onedrive-stage3-nusc-{suffix}"
        command = _build_onedrive_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="stage3",
        )
    elif algorithm == "onedrive_eval":
        run_id = f"onedrive_eval_nuscenes_upstream_{suffix}"
        display_name = f"starvla-upstream-onedrive-eval-nusc-{suffix}"
        command = _build_onedrive_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            phase="eval",
        )
    elif algorithm == "sparseoccvla_stage1":
        run_id = f"sparseoccvla_stage1_nuscenes_upstream_{suffix}"
        display_name = f"starvla-upstream-sparseoccvla-stage1-nusc-{suffix}"
        command = _build_sparseoccvla_stage1_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
        )
    elif algorithm == "sparseoccvla_stage3":
        run_id = f"sparseoccvla_stage3_nuscenes_upstream_{suffix}"
        display_name = f"starvla-upstream-sparseoccvla-stage3-nusc-{suffix}"
        command = _build_sparseoccvla_stage3_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
        )
    elif algorithm == "sparseoccvla_eval":
        run_id = f"sparseoccvla_eval_nuscenes_upstream_{suffix}"
        display_name = f"starvla-upstream-sparseoccvla-eval-nusc-{suffix}"
        command = _build_sparseoccvla_eval_command(
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            run_id=run_id,
            worker_gpu=worker_gpu,
            checkpoint_path=sparseoccvla_checkpoint_path,
            text_asset_root=sparseoccvla_text_asset_root,
        )
    else:
        raise ValueError(f"unsupported upstream algorithm: {algorithm}")
    return UpstreamNuscenesJob(
        algorithm=algorithm,
        display_name=display_name,
        run_id=run_id,
        command=command,
        workspace_id=workspace_id,
        resource_id=resource_id,
        image=image,
        data_source_uri=data_source_uri,
        data_mount=data_mount,
        worker_count=worker_count,
        worker_cpu=worker_cpu,
        worker_gpu=worker_gpu,
        worker_memory=worker_memory,
        worker_shared_memory=worker_shared_memory,
        priority=priority,
        oversold_type=oversold_type,
        aimaster_args=aimaster_args,
        claim_boundary=_claim_boundary(
            algorithm,
            colavla_allow_released_eval_checkpoint=colavla_allow_released_eval_checkpoint,
        ),
    )


def submit_job(job: UpstreamNuscenesJob, *, dlc_bin: str) -> dict[str, Any]:
    """Submit one job to DLC and return raw command output."""

    proc = subprocess.run(job.argv(dlc_bin), check=False, capture_output=True, text=True)
    job_id = _extract_job_id(proc.stdout + "\n" + proc.stderr)
    status = "submitted" if proc.returncode == 0 else "submit_failed"
    row = job.to_dict(dlc_bin=dlc_bin, status=status, job_id=job_id)
    row.update({"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr})
    return row


def materialize_command_script(
    job: UpstreamNuscenesJob,
    *,
    local_output: str | Path | None,
    remote_path: str,
) -> UpstreamNuscenesJob:
    """Optionally write the long command to a script and submit a short wrapper."""

    if not remote_path:
        return job
    if local_output:
        output = Path(local_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("#!/usr/bin/env bash\n" + job.command.rstrip() + "\n", encoding="utf-8")
        output.chmod(0o755)
    return replace(job, command=f"bash {shlex.quote(remote_path)}")


def render_payload(
    job: UpstreamNuscenesJob,
    *,
    dlc_bin: str,
    dry_run: bool,
    submission_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render the dry-run or submitted job payload."""

    return {
        "format": FORMAT_VERSION,
        "dry_run": dry_run,
        "jobs": [submission_result if submission_result is not None else job.to_dict(dlc_bin=dlc_bin)],
        "claim_boundary": job.claim_boundary,
    }


def write_payload(payload: dict[str, Any], *, output_json: str | Path | None = None) -> None:
    """Write the submission payload when requested."""

    if output_json is None:
        return
    path = Path(output_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _claim_boundary(
    algorithm: AlgorithmName,
    *,
    colavla_allow_released_eval_checkpoint: bool = False,
) -> str:
    if algorithm == "autovla":
        return (
            "This launches upstream AutoVLA full nuScenes preprocessing, action-codebook "
            "creation, SFT, and nuScenes planning evaluation using the released AutoVLA code. "
            "It rejects final AutoVLA checkpoints and is not a paper metric claim until the "
            "newly trained checkpoint produces the upstream nusc_eval.py artifact."
        )
    if algorithm == "autovla_data":
        return (
            "This launches only upstream AutoVLA nuScenes JSON preprocessing and action "
            "codebook creation. It performs no model training and is not a metric claim."
        )
    if algorithm == "autovla_sft":
        return (
            "This launches only upstream AutoVLA SFT after preprocessed full-nuScenes JSON "
            "and action-codebook artifacts exist. It rejects final AutoVLA checkpoints and "
            "is not a paper metric claim until upstream nusc_eval.py evaluates the newly "
            "trained checkpoint."
        )
    if algorithm == "autovla_eval":
        return (
            "This launches only upstream AutoVLA nuScenes planning evaluation for a provided "
            "StarVLA-trained checkpoint. It requires the upstream segmentation data and does "
            "not train or load released final AutoVLA checkpoints."
        )
    if algorithm == "colavla":
        return COLAVLA_NUSCENES_RECIPE.claim_boundary("train")
    if algorithm == "colavla_overfit":
        return COLAVLA_NUSCENES_RECIPE.claim_boundary("overfit")
    if algorithm == "colavla_eval":
        if colavla_allow_released_eval_checkpoint:
            return COLAVLA_NUSCENES_RECIPE.claim_boundary("released_checkpoint_eval")
        return COLAVLA_NUSCENES_RECIPE.claim_boundary("eval")
    if algorithm == "fsdrive":
        return (
            "This launches upstream FSDrive data preparation plus pretrain/SFT on full nuScenes. "
            "It derives the public cached info and metric files from nuScenes/VAD-format artifacts, "
            "uses MoVQGAN/Qwen2-VL base artifacts only, and rejects final FSDrive checkpoints. A "
            "submitted or running job is not a paper metric claim until FSDrive inference, match, "
            "and official L2/collision evaluation artifacts are produced."
        )
    if algorithm == "fsdrive_data":
        return (
            "This launches only upstream FSDrive full-nuScenes data preparation. It may create "
            "MoVQGAN index JSON, LLaMA-Factory pretrain/SFT JSON, and cached nuScenes info from "
            "public/VAD-format artifacts, but it performs no model training and is not a metric claim."
        )
    if algorithm == "fsdrive_train":
        return (
            "This launches only upstream FSDrive pretrain/SFT on full nuScenes after the data-prep "
            "JSON artifacts already exist. It rejects final FSDrive checkpoints and is not a paper "
            "metric claim until FSDrive inference, match, and official L2/collision evaluation "
            "artifacts are produced."
        )
    if algorithm == "fsdrive_eval":
        return (
            "This launches only upstream FSDrive nuScenes planning evaluation for a StarVLA-trained "
            "SFT checkpoint using the released vllm_infer, match.py, and evaluation.py protocol. It "
            "performs no training and rejects released final FSDrive checkpoints."
        )
    if algorithm == "onedrive_stage1":
        return (
            "This launches upstream OneDrive Stage1 perception pretraining on full nuScenes using "
            "the released OneDrive training script and public OmniDrive data package. It rejects "
            "final OneDrive checkpoints and is not a paper metric claim until Stage2, Stage3, and "
            "the upstream open-loop planning evaluation consume newly trained artifacts."
        )
    if algorithm == "onedrive_stage2":
        return (
            "This launches upstream OneDrive Stage2 planning adaptation only after a StarVLA-run "
            "Stage1 checkpoint exists. It rejects released final OneDrive checkpoints and is not a "
            "paper metric claim until Stage3 and upstream planning evaluation finish."
        )
    if algorithm == "onedrive_stage3":
        return (
            "This launches upstream OneDrive Stage3 joint training only after a StarVLA-run Stage2 "
            "checkpoint exists. It rejects released final OneDrive checkpoints and is not a paper "
            "metric claim until the upstream launch_test/eval_planning artifacts are produced."
        )
    if algorithm == "onedrive_eval":
        return (
            "This launches upstream OneDrive open-loop planning evaluation for a StarVLA-trained "
            "Stage3 checkpoint. It performs no training and must be reported separately from "
            "official paper/SOTA claims until the exact split and metric protocol are reviewed."
        )
    if algorithm == "sparseoccvla_stage1":
        return (
            "This launches upstream SparseOccVLA Stage1 training on full nuScenes/Occ3D. It may "
            "load only the public cascade/nuImages base checkpoint required by the released recipe "
            "and explicitly rejects upstream SparseOccVLA Stage1/Stage3 final checkpoints. A "
            "submitted or running Stage1 job is not a SparseOccVLA paper metric claim; Stage3 and "
            "official planning/occupancy evaluation must consume the newly trained Stage1 artifact."
        )
    if algorithm == "sparseoccvla_stage3":
        return (
            "This launches upstream SparseOccVLA Stage3 end-to-end training only after a StarVLA-run "
            "Stage1 checkpoint exists. It allows InternVL2-2B as a base model, requires real text/VQA "
            "training assets, and rejects upstream SparseOccVLA Stage1/Stage3 final checkpoints. A "
            "submitted or running Stage3 job is not a paper metric claim until the upstream language "
            "and occupancy evaluation artifacts are produced from this trained checkpoint."
        )
    if algorithm == "sparseoccvla_eval":
        return (
            "This launches upstream SparseOccVLA nuScenes planning evaluation for a StarVLA-trained "
            "Stage3 checkpoint using tools/test.py to write text trajectory predictions and "
            "evaluation/eval_planning.py for L2/collision metrics. It performs no training and must "
            "not be reported as a paper/SOTA claim until the exact split and official comparison "
            "protocol are reviewed."
        )
    raise ValueError(f"unsupported upstream algorithm: {algorithm}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algorithm",
        choices=(
            "autovla",
            "autovla_data",
            "autovla_sft",
            "autovla_eval",
            "colavla",
            "colavla_overfit",
            "colavla_eval",
            "fsdrive",
            "fsdrive_data",
            "fsdrive_train",
            "fsdrive_eval",
            "onedrive_stage1",
            "onedrive_stage2",
            "onedrive_stage3",
            "onedrive_eval",
            "sparseoccvla_stage1",
            "sparseoccvla_stage3",
            "sparseoccvla_eval",
        ),
        default="colavla",
    )
    parser.add_argument("--dry-run", action="store_true", help="Render the job without submitting to DLC.")
    parser.add_argument("--dlc-bin", default=os.environ.get("STARVLA_DLC_BIN", "dlc"))
    parser.add_argument("--workspace-id", default=DEFAULT_WORKSPACE_ID)
    parser.add_argument("--resource-id", default=DEFAULT_RESOURCE_ID)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--data-source-uri", default=os.environ.get("STARVLA_DLC_DATA_SOURCE_URI", ""))
    parser.add_argument("--data-mount", default=DEFAULT_DATA_MOUNT)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--env-path", required=True)
    parser.add_argument("--mmlab-root", required=True)
    parser.add_argument("--nuscenes-root", required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--suffix", required=True)
    parser.add_argument(
        "--autovla-data-run-id",
        default="",
        help="Optional existing AutoVLA data run_id to consume for autovla_sft/autovla_eval jobs.",
    )
    parser.add_argument(
        "--autovla-sft-run-id",
        default="",
        help="Optional existing AutoVLA SFT run_id to consume for autovla_eval jobs.",
    )
    parser.add_argument(
        "--autovla-checkpoint-path",
        default="",
        help="Optional explicit AutoVLA Lightning checkpoint path for autovla_eval jobs.",
    )
    parser.add_argument(
        "--colavla-train-run-id",
        default="",
        help="Optional ColaVLA train run_id to consume for colavla_eval jobs.",
    )
    parser.add_argument(
        "--colavla-checkpoint-path",
        default="",
        help="Optional explicit ColaVLA checkpoint path for colavla_eval jobs.",
    )
    parser.add_argument(
        "--colavla-resume-from",
        default="",
        help=(
            "Optional explicit ColaVLA checkpoint path for colavla train jobs. "
            "The launcher passes it to upstream tools/train.py --resume-from."
        ),
    )
    parser.add_argument(
        "--colavla-allow-released-eval-checkpoint",
        action="store_true",
        help=(
            "Allow colavla_eval to load a released ColaVLA final checkpoint only as an evaluator/L2 "
            "sanity check. This is not StarVLA training evidence."
        ),
    )
    parser.add_argument(
        "--colavla-lr-scale",
        default="",
        help="Optional ColaVLA LR scale override for diagnostic jobs.",
    )
    parser.add_argument(
        "--colavla-grad-clip",
        default="",
        help="Optional ColaVLA grad clip override for diagnostic jobs.",
    )
    parser.add_argument(
        "--colavla-max-iters",
        default="",
        help="Optional ColaVLA max iteration override for diagnostic jobs.",
    )
    parser.add_argument(
        "--colavla-eval-interval",
        default="",
        help="Optional ColaVLA evaluation interval override for diagnostic metric-gate jobs.",
    )
    parser.add_argument(
        "--colavla-checkpoint-interval",
        default="",
        help="Optional ColaVLA checkpoint interval override for diagnostic metric-gate jobs.",
    )
    parser.add_argument(
        "--colavla-overfit-size",
        default="",
        help="Optional ColaVLA train=eval overfit subset size override.",
    )
    parser.add_argument(
        "--fsdrive-train-run-id",
        default="",
        help="Optional existing FSDrive train run_id to consume for fsdrive_eval jobs.",
    )
    parser.add_argument(
        "--fsdrive-model-path",
        default="",
        help="Optional explicit FSDrive model directory for fsdrive_eval jobs.",
    )
    parser.add_argument(
        "--sparseoccvla-checkpoint-path",
        default="",
        help="Optional explicit SparseOccVLA Stage3 checkpoint path for sparseoccvla_eval jobs.",
    )
    parser.add_argument(
        "--sparseoccvla-text-asset-root",
        default="",
        help="Optional SparseOccVLA/OmniDrive text asset root containing desc/conv train and val dirs.",
    )
    parser.add_argument("--workers", default=DEFAULT_WORKER_COUNT)
    parser.add_argument("--worker-cpu", default=DEFAULT_WORKER_CPU)
    parser.add_argument("--worker-gpu", default=DEFAULT_WORKER_GPU)
    parser.add_argument("--worker-memory", default=DEFAULT_WORKER_MEMORY)
    parser.add_argument("--worker-shared-memory", default=DEFAULT_WORKER_SHARED_MEMORY)
    parser.add_argument("--priority", type=int, default=DEFAULT_PRIORITY)
    parser.add_argument("--oversold-type", default=DEFAULT_OVERSOLD_TYPE)
    parser.add_argument("--aimaster-args", default=DEFAULT_AIMASTER_ARGS)
    parser.add_argument(
        "--remote-command-script",
        default="",
        help=(
            "Optional mounted path to a pre-synced command script. When set, the DLC command is "
            "reduced to `bash <path>` to stay below DLC job-parameter size limits."
        ),
    )
    parser.add_argument(
        "--local-command-script-output",
        default="",
        help="Optional local path where the full rendered command script should be written before submission.",
    )
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)
    if not args.data_source_uri:
        parser.error("--data-source-uri or STARVLA_DLC_DATA_SOURCE_URI is required")

    job = build_upstream_nuscenes_job(
        algorithm=args.algorithm,
        workspace_id=args.workspace_id,
        resource_id=args.resource_id,
        image=args.image,
        data_source_uri=args.data_source_uri,
        data_mount=args.data_mount,
        code_root=args.code_root,
        env_path=args.env_path,
        mmlab_root=args.mmlab_root,
        nuscenes_root=args.nuscenes_root,
        artifact_root=args.artifact_root,
        output_root=args.output_root,
        suffix=args.suffix,
        worker_count=args.workers,
        worker_cpu=args.worker_cpu,
        worker_gpu=args.worker_gpu,
        worker_memory=args.worker_memory,
        worker_shared_memory=args.worker_shared_memory,
        priority=args.priority,
        oversold_type=args.oversold_type,
        aimaster_args=args.aimaster_args,
        autovla_data_run_id=args.autovla_data_run_id,
        autovla_sft_run_id=args.autovla_sft_run_id,
        autovla_checkpoint_path=args.autovla_checkpoint_path,
        colavla_train_run_id=args.colavla_train_run_id,
        colavla_checkpoint_path=args.colavla_checkpoint_path,
        colavla_resume_from=args.colavla_resume_from,
        colavla_allow_released_eval_checkpoint=args.colavla_allow_released_eval_checkpoint,
        colavla_lr_scale=args.colavla_lr_scale,
        colavla_grad_clip=args.colavla_grad_clip,
        colavla_max_iters=args.colavla_max_iters,
        colavla_eval_interval=args.colavla_eval_interval,
        colavla_checkpoint_interval=args.colavla_checkpoint_interval,
        colavla_overfit_size=args.colavla_overfit_size,
        fsdrive_train_run_id=args.fsdrive_train_run_id,
        fsdrive_model_path=args.fsdrive_model_path,
        sparseoccvla_checkpoint_path=args.sparseoccvla_checkpoint_path,
        sparseoccvla_text_asset_root=args.sparseoccvla_text_asset_root,
    )
    command_script_info = None
    if args.remote_command_script:
        command_script_info = {"remote_path": args.remote_command_script}
        if args.local_command_script_output:
            command_script_info["local_output"] = args.local_command_script_output
        job = materialize_command_script(
            job,
            local_output=args.local_command_script_output or None,
            remote_path=args.remote_command_script,
        )
    result = None if args.dry_run else submit_job(job, dlc_bin=args.dlc_bin)
    payload = render_payload(job, dlc_bin=args.dlc_bin, dry_run=args.dry_run, submission_result=result)
    if command_script_info is not None:
        payload["command_script"] = command_script_info
    write_payload(payload, output_json=args.output_json)
    if args.output_json is None:
        print(json.dumps(payload, indent=2, sort_keys=True))
    if result is None:
        return 0
    return 0 if result.get("status") == "submitted" else 1


def _build_colavla_command(
    *,
    code_root: str,
    env_path: str,
    mmlab_root: str,
    nuscenes_root: str,
    artifact_root: str,
    output_root: str,
    run_id: str,
    worker_gpu: str,
    phase: Literal["train", "overfit", "eval"],
    train_run_id: str = "",
    checkpoint_path: str = "",
    resume_from: str = "",
    allow_released_eval_checkpoint: bool = False,
    lr_scale: str = "",
    grad_clip: str = "",
    max_iters: str = "",
    eval_interval: str = "",
    checkpoint_interval: str = "",
    overfit_size: str = "",
) -> str:
    if phase not in {"train", "overfit", "eval"}:
        raise ValueError(f"unsupported ColaVLA phase: {phase}")
    config_path = COLAVLA_NUSCENES_RECIPE.config_path
    default_lr_scale = _validate_positive_numeric_override("colavla_lr_scale", lr_scale) or (
        "0.5" if phase == "overfit" else _default_colavla_lr_scale(worker_gpu)
    )
    default_grad_clip = _validate_positive_numeric_override("colavla_grad_clip", grad_clip) or (
        "10" if phase == "overfit" else _default_colavla_grad_clip(worker_gpu)
    )
    default_max_iters = _validate_positive_numeric_override("colavla_max_iters", max_iters, integer=True) or "2000"
    default_eval_interval = _validate_positive_numeric_override(
        "colavla_eval_interval", eval_interval, integer=True
    ) or ("2001" if phase == "overfit" else "2000")
    default_checkpoint_interval = _validate_positive_numeric_override(
        "colavla_checkpoint_interval", checkpoint_interval, integer=True
    )
    default_overfit_size = _validate_positive_numeric_override(
        "colavla_overfit_size", overfit_size, integer=True
    ) or "32"
    default_train_run_id = train_run_id or (
        run_id if phase == "train" else f"colavla_nuscenes_upstream_{run_id.removeprefix('colavla_nuscenes_eval_upstream_')}"
    )
    default_checkpoint = checkpoint_path or f"{output_root}/{default_train_run_id}/iter_2000.pth"
    default_resume_from = resume_from if phase == "train" else ""
    train_checkpoint_interval_export = (
        f'export STARVLA_COLAVLA_CHECKPOINT_INTERVAL="${{STARVLA_COLAVLA_CHECKPOINT_INTERVAL:-{default_checkpoint_interval}}}"; '
        if default_checkpoint_interval
        else 'export STARVLA_COLAVLA_CHECKPOINT_INTERVAL="${STARVLA_COLAVLA_CHECKPOINT_INTERVAL:-$STARVLA_COLAVLA_EVAL_INTERVAL}"; '
    )
    final_checkpoint_gate = (
        ['echo "[colavla-eval] released final checkpoint allowed only for evaluator/L2 sanity; not training evidence"']
        if phase == "eval" and allow_released_eval_checkpoint
        else [
            'check_absent "$ARTIFACT_ROOT/final_weights/colavla_iter8790.pth"',
            'check_absent "$ALG_ROOT/ckpts/colavla_iter8790.pth"',
        ]
    )
    if phase == "train":
        train_command_without_resume = (
            '"$ENV/bin/python" -m torch.distributed.run '
            f"--nproc_per_node {shlex.quote(str(worker_gpu))} "
            "--nnodes \"${MLP_WORKER_NUM:-1}\" "
            "--node_rank \"${MLP_ROLE_INDEX:-0}\" "
            "--master_addr \"${MLP_WORKER_0_HOST:-127.0.0.1}\" "
            "--master_port \"${MLP_WORKER_0_PORT:-29501}\" "
            '--log-dir "$WORK_DIR/torchrun_logs" '
            "--redirects 3 "
            "--tee 3 "
            "tools/train.py "
            '"$PATCHED_CFG" '
            "--seed 0 "
            "--launcher pytorch "
            '--work-dir "$WORK_DIR"'
        )
        train_command_with_resume = (
            '"$ENV/bin/python" -m torch.distributed.run '
            f"--nproc_per_node {shlex.quote(str(worker_gpu))} "
            "--nnodes \"${MLP_WORKER_NUM:-1}\" "
            "--node_rank \"${MLP_ROLE_INDEX:-0}\" "
            "--master_addr \"${MLP_WORKER_0_HOST:-127.0.0.1}\" "
            "--master_port \"${MLP_WORKER_0_PORT:-29501}\" "
            '--log-dir "$WORK_DIR/torchrun_logs" '
            "--redirects 3 "
            "--tee 3 "
            "tools/train.py "
            '"$PATCHED_CFG" '
            '--resume-from "$RESUME_CKPT" '
            "--seed 0 "
            "--launcher pytorch "
            '--work-dir "$WORK_DIR"'
        )
        launch_command = [
            'echo "[colavla-train] launching upstream ColaVLA full nuScenes training run_id=$RUN_ID"',
            'if [ -n "$RESUME_CKPT" ]; then echo "[colavla-train] resume_from=$RESUME_CKPT"; fi',
            f'if [ -n "$RESUME_CKPT" ]; then {train_command_with_resume}; else {train_command_without_resume}; fi',
        ]
    else:
        launch_command = [
            'rm -rf "$ALG_ROOT/results_planning/$RUN_ID"',
            'echo "[colavla-eval] launching upstream ColaVLA format-only inference run_id=$RUN_ID checkpoint=$EVAL_CKPT"',
            (
                '"$ENV/bin/python" -m torch.distributed.run '
                f"--nproc_per_node {shlex.quote(str(worker_gpu))} "
                "--nnodes \"${MLP_WORKER_NUM:-1}\" "
                "--node_rank \"${MLP_ROLE_INDEX:-0}\" "
                "--master_addr \"${MLP_WORKER_0_HOST:-127.0.0.1}\" "
                "--master_port \"${MLP_WORKER_0_PORT:-29501}\" "
                '--log-dir "$WORK_DIR/torchrun_eval_logs" '
                "--redirects 3 "
                "--tee 3 "
                "tools/test.py "
                '"$PATCHED_CFG" '
                '"$EVAL_CKPT" '
                "--launcher pytorch "
                "--format-only"
            ),
            'PRED_DIR="$ALG_ROOT/results_planning/$RUN_ID/vla_results"',
            'PRED_SUMMARY="$WORK_DIR/colavla_prediction_summary.json"',
            "export PRED_DIR PRED_SUMMARY",
            '"$ENV/bin/python" - <<\'PY\'',
            "import glob",
            "import json",
            "import math",
            "import os",
            "import pickle",
            "from pathlib import Path",
            "",
            "def flatten_numbers(value):",
            "    if isinstance(value, (int, float)):",
            "        yield float(value)",
            "    elif hasattr(value, 'tolist'):",
            "        yield from flatten_numbers(value.tolist())",
            "    elif isinstance(value, (list, tuple)):",
            "        for item in value:",
            "            yield from flatten_numbers(item)",
            "    elif isinstance(value, dict):",
            "        for item in value.values():",
            "            yield from flatten_numbers(item)",
            "",
            "pred_dir = Path(os.environ['PRED_DIR'])",
            "summary_path = Path(os.environ['PRED_SUMMARY'])",
            "min_predictions = int(os.environ.get('STARVLA_COLAVLA_MIN_PREDICTIONS', '5000'))",
            "pkl_paths = sorted(pred_dir.glob('*.pkl'))",
            "acc_paths = sorted(pred_dir.glob('*_classify_acc.txt'))",
            "empty_files = 0",
            "nonfinite_files = 0",
            "max_abs_values = []",
            "examples = []",
            "for path in pkl_paths:",
            "    with path.open('rb') as handle:",
            "        value = pickle.load(handle)",
            "    numbers = list(flatten_numbers(value))",
            "    if len(examples) < 3:",
            "        examples.append(repr(value)[:240])",
            "    if not numbers:",
            "        empty_files += 1",
            "        continue",
            "    finite = [number for number in numbers if math.isfinite(number)]",
            "    if len(finite) != len(numbers):",
            "        nonfinite_files += 1",
            "    if finite:",
            "        max_abs_values.append(max(abs(number) for number in finite))",
            "summary = {",
            "    'pred_dir': str(pred_dir),",
            "    'pkl_count': len(pkl_paths),",
            "    'classification_count': len(acc_paths),",
            "    'empty_files': empty_files,",
            "    'nonfinite_files': nonfinite_files,",
            "    'max_abs_min': min(max_abs_values) if max_abs_values else None,",
            "    'max_abs_max': max(max_abs_values) if max_abs_values else None,",
            "    'examples': examples,",
            "}",
            "summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\\n', encoding='utf-8')",
            "print('[colavla-gate] prediction_summary', json.dumps(summary, sort_keys=True), flush=True)",
            "if len(pkl_paths) < min_predictions:",
            "    raise SystemExit(f'[colavla-error] too few planning prediction pkl files: {len(pkl_paths)} < {min_predictions}')",
            "if empty_files:",
            "    raise SystemExit('[colavla-error] empty trajectory predictions')",
            "if nonfinite_files:",
            "    raise SystemExit('[colavla-error] non-finite trajectory predictions')",
            "PY",
            'echo "[colavla-eval] computing upstream planning L2 metrics"',
            (
                '"$ENV/bin/python" evaluation/eval_planning_pkl.py '
                '--base_path="$NUSCENES_ROOT" '
                '--anno_path="$ARTIFACT_ROOT/data_files/nuscenes3d_occ_ego_temporal_infos_val_classv3.pkl" '
                '--pred_path="results_planning/$RUN_ID/vla_results" '
                "--eval_classification "
                '> "$WORK_DIR/colavla_planning_eval.txt"'
            ),
            'cat "$WORK_DIR/colavla_planning_eval.txt"',
            'check_file "$WORK_DIR/colavla_planning_eval.txt"',
            '"$ENV/bin/python" - <<\'PY\'',
            "import json",
            "import math",
            "import os",
            "import re",
            "from pathlib import Path",
            "",
            "metric_path = Path(os.environ['WORK_DIR']) / 'colavla_planning_eval.txt'",
            "text = metric_path.read_text(encoding='utf-8')",
            "metrics = {}",
            "for key in ('mean_l2', 'l2_1s', 'l2_2s', 'l2_3s'):",
            "    match = re.search(rf'^{key}:\\s*([^\\n]+)', text, re.MULTILINE)",
            "    if not match:",
            "        raise SystemExit(f'[colavla-error] missing metric {key}')",
            "    value = float(match.group(1))",
            "    if not math.isfinite(value):",
            "        raise SystemExit(f'[colavla-error] non-finite metric {key}={value}')",
            "    metrics[key] = value",
            "max_mean_l2_text = os.environ.get('STARVLA_COLAVLA_EVAL_MAX_MEAN_L2', '')",
            "max_l2_3s_text = os.environ.get('STARVLA_COLAVLA_EVAL_MAX_L2_3S', '')",
            "gate_failures = []",
            "if max_mean_l2_text:",
            "    max_mean_l2 = float(max_mean_l2_text)",
            "    metrics['max_mean_l2_gate'] = max_mean_l2",
            "    if metrics['mean_l2'] > max_mean_l2:",
            "        gate_failures.append(f'mean_l2 gate failed: {metrics[\"mean_l2\"]} > {max_mean_l2}')",
            "if max_l2_3s_text:",
            "    max_l2_3s = float(max_l2_3s_text)",
            "    metrics['max_l2_3s_gate'] = max_l2_3s",
            "    if metrics['l2_3s'] > max_l2_3s:",
            "        gate_failures.append(f'l2_3s gate failed: {metrics[\"l2_3s\"]} > {max_l2_3s}')",
            "metrics['metric_gate_passed'] = not gate_failures",
            "if gate_failures:",
            "    metrics['metric_gate_failures'] = gate_failures",
            "summary_path = Path(os.environ['WORK_DIR']) / 'colavla_metric_summary.json'",
            "summary_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + '\\n', encoding='utf-8')",
            "print('[colavla-gate] metric_summary', json.dumps(metrics, sort_keys=True), flush=True)",
            "if gate_failures:",
            "    raise SystemExit('[colavla-error] ' + '; '.join(gate_failures))",
            "PY",
            'echo "[colavla-done] evaluation finished; metrics=$WORK_DIR/colavla_planning_eval.txt"',
        ]
    if phase == "overfit":
        use_single_process_overfit = str(worker_gpu) == "1"
        overfit_train_command = (
            '"$ENV/bin/python" tools/train.py '
            '"$PATCHED_CFG" '
            "--seed 0 "
            '--work-dir "$WORK_DIR"'
            if use_single_process_overfit
            else (
                '"$ENV/bin/python" -m torch.distributed.run '
                f"--nproc_per_node {shlex.quote(str(worker_gpu))} "
                "--nnodes \"${MLP_WORKER_NUM:-1}\" "
                "--node_rank \"${MLP_ROLE_INDEX:-0}\" "
                "--master_addr \"${MLP_WORKER_0_HOST:-127.0.0.1}\" "
                "--master_port \"${MLP_WORKER_0_PORT:-29501}\" "
                '--log-dir "$WORK_DIR/torchrun_logs" '
                "--redirects 3 "
                "--tee 3 "
                "tools/train.py "
                '"$PATCHED_CFG" '
                "--seed 0 "
                "--launcher pytorch "
                '--work-dir "$WORK_DIR"'
            )
        )
        overfit_eval_command = (
            '"$ENV/bin/python" -m torch.distributed.run '
            f"--nproc_per_node {shlex.quote(str(worker_gpu))} "
            "--nnodes \"${MLP_WORKER_NUM:-1}\" "
            "--node_rank \"${MLP_ROLE_INDEX:-0}\" "
            "--master_addr \"${MLP_WORKER_0_HOST:-127.0.0.1}\" "
            "--master_port \"${MLP_WORKER_0_PORT:-29501}\" "
            '--log-dir "$WORK_DIR/torchrun_overfit_eval_logs" '
            "--redirects 3 "
            "--tee 3 "
            "tools/test.py "
            '"$PATCHED_CFG" '
            '"$EVAL_CKPT" '
            "--launcher pytorch "
            "--format-only"
        )
        launch_command = [
            'rm -rf "$ALG_ROOT/results_planning/$RUN_ID"',
            'echo "[colavla-overfit] launching upstream ColaVLA train=eval overfit run_id=$RUN_ID size=$STARVLA_COLAVLA_OVERFIT_SIZE max_iters=$STARVLA_COLAVLA_MAX_ITERS"',
            overfit_train_command,
            'FINAL_CKPT="$WORK_DIR/iter_${STARVLA_COLAVLA_MAX_ITERS}.pth"',
            'if [ ! -s "$FINAL_CKPT" ]; then FINAL_CKPT="$(ls -1 "$WORK_DIR"/iter_*.pth 2>/dev/null | sort -V | tail -n 1)"; fi',
            'check_file "$FINAL_CKPT"',
            'EVAL_CKPT="$FINAL_CKPT"',
            'export EVAL_CKPT',
            'rm -rf "$ALG_ROOT/results_planning/$RUN_ID"',
            'echo "[colavla-overfit] evaluating overfit checkpoint=$EVAL_CKPT on the same subset"',
            overfit_eval_command,
            'PRED_DIR="$ALG_ROOT/results_planning/$RUN_ID/vla_results"',
            'PRED_COUNT="$(find "$PRED_DIR" -maxdepth 1 -type f -name \'*.pkl\' | wc -l | tr -d \' \')"',
            'echo "[colavla-overfit-gate] prediction_count=$PRED_COUNT min=$STARVLA_COLAVLA_MIN_PREDICTIONS dir=$PRED_DIR"',
            'if [ "$PRED_COUNT" -lt "$STARVLA_COLAVLA_MIN_PREDICTIONS" ]; then echo "[colavla-overfit-error] too few planning prediction pkl files" >&2; exit 21; fi',
            'echo "[colavla-overfit] computing upstream planning L2 metrics"',
            (
                '"$ENV/bin/python" evaluation/eval_planning_pkl.py '
                '--base_path="$NUSCENES_ROOT" '
                '--anno_path="$STARVLA_COLAVLA_OVERFIT_VAL_INFO" '
                '--pred_path="results_planning/$RUN_ID/vla_results" '
                "--eval_classification "
                '> "$WORK_DIR/colavla_overfit_planning_eval.txt"'
            ),
            'cat "$WORK_DIR/colavla_overfit_planning_eval.txt"',
            'check_file "$WORK_DIR/colavla_overfit_planning_eval.txt"',
            '"$ENV/bin/python" - <<\'PY\'',
            "import json",
            "import math",
            "import os",
            "import re",
            "from pathlib import Path",
            "",
            "metric_path = Path(os.environ['WORK_DIR']) / 'colavla_overfit_planning_eval.txt'",
            "text = metric_path.read_text(encoding='utf-8')",
            "metrics = {}",
            "for key in ('mean_l2', 'l2_1s', 'l2_2s', 'l2_3s'):",
            "    match = re.search(rf'^{key}:\\s*([^\\n]+)', text, re.MULTILINE)",
            "    if not match:",
            "        raise SystemExit(f'[colavla-overfit-error] missing metric {key}')",
            "    value = float(match.group(1))",
            "    if not math.isfinite(value):",
            "        raise SystemExit(f'[colavla-overfit-error] non-finite metric {key}={value}')",
            "    metrics[key] = value",
            "max_mean_l2 = float(os.environ.get('STARVLA_COLAVLA_OVERFIT_MAX_MEAN_L2', '1.5'))",
            "max_l2_3s = float(os.environ.get('STARVLA_COLAVLA_OVERFIT_MAX_L2_3S', '2.0'))",
            "metrics['max_mean_l2_gate'] = max_mean_l2",
            "metrics['max_l2_3s_gate'] = max_l2_3s",
            "summary_path = Path(os.environ['WORK_DIR']) / 'colavla_overfit_metric_summary.json'",
            "summary_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + '\\n', encoding='utf-8')",
            "print('[colavla-overfit-gate] metric_summary', json.dumps(metrics, sort_keys=True), flush=True)",
            "if metrics['mean_l2'] > max_mean_l2:",
            "    raise SystemExit(f'[colavla-overfit-error] mean_l2 gate failed: {metrics[\"mean_l2\"]} > {max_mean_l2}')",
            "if metrics['l2_3s'] > max_l2_3s:",
            "    raise SystemExit(f'[colavla-overfit-error] l2_3s gate failed: {metrics[\"l2_3s\"]} > {max_l2_3s}')",
            "PY",
            'echo "[colavla-overfit-done] overfit finished; metrics=$WORK_DIR/colavla_overfit_planning_eval.txt"',
        ]
    return "\n".join(
        [
            "set -eu",
            "echo \"[colavla-start] $(date -Iseconds) host=$(hostname)\"",
            f"ROOT={_quote(code_root)}",
            f"ENV={_quote(env_path)}",
            f"MMLAB_ROOT={_quote(mmlab_root)}",
            f"NUSCENES_ROOT={_quote(nuscenes_root)}",
            f"ARTIFACT_ROOT={_quote(artifact_root)}",
            f"OUTPUT_ROOT={_quote(output_root)}",
            f"RUN_ID={_quote(run_id)}",
            f"COLAVLA_PHASE={_quote(phase)}",
            f'TRAIN_RUN_ID="${{STARVLA_COLAVLA_TRAIN_RUN_ID:-{_shell_parameter_default(default_train_run_id)}}}"',
            f'EVAL_CKPT="${{STARVLA_COLAVLA_EVAL_CKPT:-{_shell_parameter_default(default_checkpoint)}}}"',
            f'RESUME_CKPT="${{STARVLA_COLAVLA_RESUME_FROM:-{_shell_parameter_default(default_resume_from)}}}"',
            'ALG_ROOT="$ROOT/third_party/colavla"',
            'CFG="$ALG_ROOT/%s"' % config_path,
            'WORK_DIR="$OUTPUT_ROOT/$RUN_ID"',
            'PATCHED_CFG="$ALG_ROOT/projects/configs/${RUN_ID}_starvla_dwc.py"',
            'PATCHED_CFG_EVIDENCE="$WORK_DIR/colavla_starvla_dwc.py"',
            'RUNTIME_SHIMS="$WORK_DIR/starvla_runtime_shims"',
            'SOURCE_MANIFEST="$ROOT/starvla_upstream_source_manifest.json"',
            'OPENLANE_DEPS="$ARTIFACT_ROOT/openlane_python_deps_nodeps"',
            'COLAVLA_DEPS="$ARTIFACT_ROOT/colavla_python_deps"',
            f"export STARVLA_COLAVLA_NUM_GPUS={shlex.quote(str(worker_gpu))}",
            'if [ "$COLAVLA_PHASE" = "overfit" ]; then '
            'export STARVLA_COLAVLA_OVERFIT=1; '
            f'export STARVLA_COLAVLA_OVERFIT_SIZE="${{STARVLA_COLAVLA_OVERFIT_SIZE:-{default_overfit_size}}}"; '
            'export STARVLA_COLAVLA_BATCH_SIZE="${STARVLA_COLAVLA_BATCH_SIZE:-1}"; '
            'export STARVLA_COLAVLA_WORKERS_PER_GPU="${STARVLA_COLAVLA_WORKERS_PER_GPU:-0}"; '
            f'export STARVLA_COLAVLA_MAX_ITERS="${{STARVLA_COLAVLA_MAX_ITERS:-{default_max_iters}}}"; '
            'export STARVLA_COLAVLA_TRAIN_SAMPLE_COUNT="${STARVLA_COLAVLA_TRAIN_SAMPLE_COUNT:-$STARVLA_COLAVLA_OVERFIT_SIZE}"; '
            'export STARVLA_COLAVLA_MIN_DATASET_SIZE="${STARVLA_COLAVLA_MIN_DATASET_SIZE:-$STARVLA_COLAVLA_OVERFIT_SIZE}"; '
            'export STARVLA_COLAVLA_MIN_PREDICTIONS="${STARVLA_COLAVLA_MIN_PREDICTIONS:-$STARVLA_COLAVLA_OVERFIT_SIZE}"; '
            f'export STARVLA_COLAVLA_EVAL_INTERVAL="${{STARVLA_COLAVLA_EVAL_INTERVAL:-{default_eval_interval}}}"; '
            f'export STARVLA_COLAVLA_CHECKPOINT_INTERVAL="${{STARVLA_COLAVLA_CHECKPOINT_INTERVAL:-{default_checkpoint_interval or "100"}}}"; '
            'else '
            'export STARVLA_COLAVLA_MIN_PREDICTIONS="${STARVLA_COLAVLA_MIN_PREDICTIONS:-5000}"; '
            f'export STARVLA_COLAVLA_MAX_ITERS="${{STARVLA_COLAVLA_MAX_ITERS:-{default_max_iters}}}"; '
            f'export STARVLA_COLAVLA_EVAL_INTERVAL="${{STARVLA_COLAVLA_EVAL_INTERVAL:-{default_eval_interval}}}"; '
            f'{train_checkpoint_interval_export}'
            'fi',
            'export STARVLA_COLAVLA_DISABLE_FLASH_ATTN="${STARVLA_COLAVLA_DISABLE_FLASH_ATTN:-1}"',
            'export STARVLA_COLAVLA_DISABLE_OPTIONAL_CUDA_EXTS="${STARVLA_COLAVLA_DISABLE_OPTIONAL_CUDA_EXTS:-1}"',
            'export STARVLA_DISABLE_MMCV_OPTIONAL_EXTS="${STARVLA_DISABLE_MMCV_OPTIONAL_EXTS:-1}"',
            'export STARVLA_MMCV_EXT_FOCAL_LOSS_FALLBACK="${STARVLA_MMCV_EXT_FOCAL_LOSS_FALLBACK:-1}"',
            'export STARVLA_COLAVLA_TRACE_LOAD_MODEL="${STARVLA_COLAVLA_TRACE_LOAD_MODEL:-1}"',
            'export STARVLA_COLAVLA_FORCE_FP32_OPTIMIZER="${STARVLA_COLAVLA_FORCE_FP32_OPTIMIZER:-1}"',
            f'export STARVLA_COLAVLA_LR_SCALE="${{STARVLA_COLAVLA_LR_SCALE:-{default_lr_scale}}}"',
            f'export STARVLA_COLAVLA_GRAD_CLIP="${{STARVLA_COLAVLA_GRAD_CLIP:-{default_grad_clip}}}"',
            'export STARVLA_COLAVLA_EVAL_MAX_MEAN_L2="${STARVLA_COLAVLA_EVAL_MAX_MEAN_L2:-1.5}"',
            'export STARVLA_COLAVLA_EVAL_MAX_L2_3S="${STARVLA_COLAVLA_EVAL_MAX_L2_3S:-2.0}"',
            'export STARVLA_REQUIRE_UPSTREAM_SOURCE_MANIFEST="${STARVLA_REQUIRE_UPSTREAM_SOURCE_MANIFEST:-1}"',
            "export ROOT ENV MMLAB_ROOT NUSCENES_ROOT ARTIFACT_ROOT OUTPUT_ROOT ALG_ROOT WORK_DIR RUNTIME_SHIMS SOURCE_MANIFEST",
            "export RUN_ID COLAVLA_PHASE TRAIN_RUN_ID EVAL_CKPT RESUME_CKPT PATCHED_CFG PATCHED_CFG_EVIDENCE OPENLANE_DEPS COLAVLA_DEPS STARVLA_COLAVLA_FORCE_FP32_OPTIMIZER STARVLA_COLAVLA_MAX_ITERS STARVLA_COLAVLA_EVAL_INTERVAL STARVLA_COLAVLA_CHECKPOINT_INTERVAL STARVLA_COLAVLA_LR_SCALE STARVLA_COLAVLA_GRAD_CLIP STARVLA_COLAVLA_MIN_PREDICTIONS STARVLA_COLAVLA_EVAL_MAX_MEAN_L2 STARVLA_COLAVLA_EVAL_MAX_L2_3S STARVLA_DISABLE_MMCV_OPTIONAL_EXTS STARVLA_MMCV_EXT_FOCAL_LOSS_FALLBACK",
            "check_file() { if [ ! -s \"$1\" ]; then echo \"[colavla-error] missing file: $1\" >&2; exit 10; fi; echo \"[colavla-check] file ok: $1\"; }",
            "check_dir() { if [ ! -d \"$1\" ]; then echo \"[colavla-error] missing dir: $1\" >&2; exit 11; fi; echo \"[colavla-check] dir ok: $1\"; }",
            "check_absent() { if [ -e \"$1\" ]; then echo \"[colavla-error] forbidden final checkpoint present: $1\" >&2; exit 12; fi; }",
            'check_dir "$ALG_ROOT"',
            'if [ "$STARVLA_REQUIRE_UPSTREAM_SOURCE_MANIFEST" = "1" ]; then check_file "$SOURCE_MANIFEST"; fi',
            'if [ -s "$SOURCE_MANIFEST" ]; then "$ENV/bin/python" - <<\'PY\'\n'
            'import json\n'
            'import os\n'
            'from pathlib import Path\n'
            '\n'
            'manifest_path = Path(os.environ["SOURCE_MANIFEST"])\n'
            'manifest = json.loads(manifest_path.read_text(encoding="utf-8"))\n'
            'expected_remote = "https://github.com/pqh22/ColaVLA"\n'
            'expected_root = "third_party/colavla"\n'
            'if manifest.get("algorithm") != "colavla":\n'
            '    raise SystemExit(f"[colavla-error] source manifest algorithm mismatch: {manifest.get(\'algorithm\')}")\n'
            'if manifest.get("upstream_root") != expected_root:\n'
            '    raise SystemExit(f"[colavla-error] source manifest root mismatch: {manifest.get(\'upstream_root\')}")\n'
            'if manifest.get("source_remote") != expected_remote:\n'
            '    raise SystemExit(f"[colavla-error] source manifest remote mismatch: {manifest.get(\'source_remote\')}")\n'
            'if not manifest.get("source_revision"):\n'
            '    raise SystemExit("[colavla-error] source manifest missing upstream revision")\n'
            'if manifest.get("missing_required_paths"):\n'
            '    raise SystemExit(f"[colavla-error] source manifest missing required paths: {manifest[\'missing_required_paths\']}")\n'
            'if manifest.get("private_path_violations"):\n'
            '    raise SystemExit(f"[colavla-error] source manifest private path violations: {manifest[\'private_path_violations\'][:3]}")\n'
            'print("[colavla-source] manifest ok", json.dumps({"source_remote": manifest.get("source_remote"), "source_revision": manifest.get("source_revision"), "files_copied": manifest.get("files_copied")}, sort_keys=True), flush=True)\n'
            'PY\n'
            'fi',
            'check_file "$ENV/bin/python"',
            'check_file "$CFG"',
            'check_dir "$MMLAB_ROOT/mmcv-1.7.2"',
            'check_dir "$MMLAB_ROOT/mmdetection3d-1.0.0rc6"',
            'check_dir "$NUSCENES_ROOT/samples"',
            'check_dir "$NUSCENES_ROOT/sweeps"',
            'check_dir "$NUSCENES_ROOT/maps"',
            'check_dir "$NUSCENES_ROOT/v1.0-trainval"',
            'check_file "$ARTIFACT_ROOT/pretrain_weights/merge_trajproj.pth"',
            'check_dir "$ARTIFACT_ROOT/pretrain_weights/pretrain_qformer"',
            'check_file "$ARTIFACT_ROOT/pretrain_weights/pretrain_qformer/config.json"',
            'check_file "$ARTIFACT_ROOT/pretrain_weights/pretrain_qformer/pytorch_model-00001-of-00002.bin"',
            'check_file "$ARTIFACT_ROOT/pretrain_weights/pretrain_qformer/pytorch_model-00002-of-00002.bin"',
            'check_file "$ARTIFACT_ROOT/pretrain_weights/pretrain_qformer/pytorch_model.bin.index.json"',
            'check_file "$ARTIFACT_ROOT/pretrain_weights/traj_queries.pt"',
            'check_file "$ARTIFACT_ROOT/data_files/nuscenes3d_occ_ego_temporal_infos_train_classv3.pkl"',
            'check_file "$ARTIFACT_ROOT/data_files/nuscenes3d_occ_ego_temporal_infos_val_classv3.pkl"',
            'check_file "$ARTIFACT_ROOT/data_files/kmeans_plan_36.npy"',
            'check_file "$ARTIFACT_ROOT/data_files/closest_train_indices_36.pkl"',
            'check_file "$ARTIFACT_ROOT/data_files/topk_indices_dict_train.pkl"',
            'check_file "$ARTIFACT_ROOT/data_files/data_dict_subset_B_train.pkl"',
            'check_file "$ARTIFACT_ROOT/data_files/data_dict_subset_B_val.pkl"',
            'check_dir "$ALG_ROOT/OpenLane-V2/openlanev2"',
            'check_dir "$OPENLANE_DEPS/ortools"',
            'check_dir "$OPENLANE_DEPS/similaritymeasures"',
            'check_dir "$OPENLANE_DEPS/iso3166"',
            'check_dir "$COLAVLA_DEPS/transformers"',
            'check_dir "$COLAVLA_DEPS/tokenizers"',
            'check_dir "$COLAVLA_DEPS/huggingface_hub"',
            *final_checkpoint_gate,
            'if [ "$COLAVLA_PHASE" = "eval" ]; then check_file "$EVAL_CKPT"; fi',
            'if [ "$COLAVLA_PHASE" = "train" ] && [ -n "$RESUME_CKPT" ]; then check_file "$RESUME_CKPT"; fi',
            'mkdir -p "$ROOT/third_party" "$ALG_ROOT/ckpts" "$ALG_ROOT/data" "$WORK_DIR" "$WORK_DIR/torchrun_logs" "$RUNTIME_SHIMS"',
            _write_colavla_runtime_shims(),
            'if [ -L "$ROOT/third_party/mmdetection3d" ]; then rm -f "$ROOT/third_party/mmdetection3d"; fi',
            'if [ -L "$ROOT/third_party/mmcv" ]; then rm -f "$ROOT/third_party/mmcv"; fi',
            'ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ROOT/third_party/mmdetection3d"',
            'ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ROOT/third_party/mmcv"',
            'if [ -L "$ALG_ROOT/data/nuscenes" ] || [ -f "$ALG_ROOT/data/nuscenes" ]; then rm -f "$ALG_ROOT/data/nuscenes"; fi',
            'mkdir -p "$ALG_ROOT/data/nuscenes"',
            'for name in maps samples sweeps v1.0-trainval can_bus gts; do if [ -e "$NUSCENES_ROOT/$name" ]; then ln -sfn "$NUSCENES_ROOT/$name" "$ALG_ROOT/data/nuscenes/$name"; fi; done',
            'for file in "$ARTIFACT_ROOT"/data_files/*; do if [ -e "$file" ]; then ln -sfn "$file" "$ALG_ROOT/data/nuscenes/$(basename "$file")"; fi; done',
            'ln -sfn "$ARTIFACT_ROOT/data_files/data_dict_subset_B_val.pkl" "$ALG_ROOT/data/nuscenes/data_dict_sample.pkl"',
            'for ckpt_link in merge_trajproj.pth traj_queries.pt pretrain_qformer; do if [ -L "$ALG_ROOT/ckpts/$ckpt_link" ]; then rm -f "$ALG_ROOT/ckpts/$ckpt_link"; fi; done',
            'ln -sfn "$ARTIFACT_ROOT/pretrain_weights/merge_trajproj.pth" "$ALG_ROOT/ckpts/merge_trajproj.pth"',
            'ln -sfn "$ARTIFACT_ROOT/pretrain_weights/traj_queries.pt" "$ALG_ROOT/ckpts/traj_queries.pt"',
            'ln -sfn "$ARTIFACT_ROOT/pretrain_weights/pretrain_qformer" "$ALG_ROOT/ckpts/pretrain_qformer"',
            'mkdir -p "$ALG_ROOT/data/nuscenes/vqa/train" "$ALG_ROOT/data/nuscenes/desc/train" "$ALG_ROOT/data/nuscenes/conv/train" "$ALG_ROOT/data/nuscenes/keywords/train"',
            'if [ "$COLAVLA_PHASE" = "overfit" ]; then OVERFIT_DATA_DIR="$WORK_DIR/overfit_data"; mkdir -p "$OVERFIT_DATA_DIR"; export STARVLA_COLAVLA_OVERFIT_TRAIN_INFO="$OVERFIT_DATA_DIR/nuscenes3d_occ_ego_temporal_infos_overfit_train.pkl"; export STARVLA_COLAVLA_OVERFIT_VAL_INFO="$OVERFIT_DATA_DIR/nuscenes3d_occ_ego_temporal_infos_overfit_val.pkl"; fi',
            'if [ "$COLAVLA_PHASE" = "overfit" ]; then "$ENV/bin/python" - <<\'PY\'\n'
            'import copy\n'
            'import json\n'
            'import os\n'
            'import pickle\n'
            'from collections import defaultdict\n'
            'from pathlib import Path\n'
            '\n'
            'import numpy as np\n'
            '\n'
            'artifact_root = Path(os.environ["ARTIFACT_ROOT"])\n'
            'size = int(os.environ["STARVLA_COLAVLA_OVERFIT_SIZE"])\n'
            'source_path = artifact_root / "data_files/nuscenes3d_occ_ego_temporal_infos_train_classv3.pkl"\n'
            'closest_path = artifact_root / "data_files/closest_train_indices_36.pkl"\n'
            'topk_path = artifact_root / "data_files/topk_indices_dict_train.pkl"\n'
            'lane_path = artifact_root / "data_files/data_dict_subset_B_train.pkl"\n'
            'payload = pickle.load(source_path.open("rb"))\n'
            'infos = list(payload["infos"])\n'
            'closest = pickle.load(closest_path.open("rb"))\n'
            'topk = pickle.load(topk_path.open("rb"))\n'
            'lane = pickle.load(lane_path.open("rb"))\n'
            '\n'
            'def has_key(mapping, key):\n'
            '    return not isinstance(mapping, dict) or key in mapping\n'
            '\n'
            'def is_valid(info):\n'
            '    token = info.get("token")\n'
            '    lane_key = info.get("lane_info")\n'
            '    mask = np.asarray(info.get("gt_planning_mask", []))\n'
            '    return bool(token) and mask.size > 0 and bool(mask.all()) and has_key(closest, token) and has_key(topk, token) and has_key(lane, lane_key)\n'
            '\n'
            'eligible = [info for info in infos if is_valid(info)]\n'
            'by_scene = defaultdict(list)\n'
            'for info in sorted(eligible, key=lambda row: row.get("timestamp", 0)):\n'
            '    by_scene[info.get("scene_token", "")].append(info)\n'
            'chosen = []\n'
            'for scene_infos in by_scene.values():\n'
            '    if len(scene_infos) >= size:\n'
            '        chosen = scene_infos[:size]\n'
            '        break\n'
            'if not chosen:\n'
            '    chosen = eligible[:size]\n'
            'if len(chosen) < size:\n'
            '    raise SystemExit(f"[colavla-overfit-error] not enough valid train infos: {len(chosen)} < {size}")\n'
            'subset_payload = copy.deepcopy(payload)\n'
            'subset_payload["infos"] = chosen\n'
            'subset_payload["metadata"] = dict(subset_payload.get("metadata", {}), starvla_overfit_size=size, starvla_overfit_train_equals_val=True)\n'
            'train_path = Path(os.environ["STARVLA_COLAVLA_OVERFIT_TRAIN_INFO"])\n'
            'val_path = Path(os.environ["STARVLA_COLAVLA_OVERFIT_VAL_INFO"])\n'
            'for path in (train_path, val_path):\n'
            '    with path.open("wb") as handle:\n'
            '        pickle.dump(subset_payload, handle, protocol=pickle.HIGHEST_PROTOCOL)\n'
            'manifest = {\n'
            '    "size": size,\n'
            '    "source_path": str(source_path),\n'
            '    "train_info": str(train_path),\n'
            '    "val_info": str(val_path),\n'
            '    "scene_tokens": sorted({str(info.get("scene_token", "")) for info in chosen}),\n'
            '    "tokens": [info["token"] for info in chosen],\n'
            '}\n'
            'manifest_path = train_path.with_suffix(".manifest.json")\n'
            'manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\\n", encoding="utf-8")\n'
            'print("[colavla-overfit-gate] subset_manifest", json.dumps({k: manifest[k] for k in ("size", "train_info", "val_info", "scene_tokens")}, sort_keys=True), flush=True)\n'
            'PY\n'
            'fi',
            'cd "$ALG_ROOT"',
            'export PYTHONUNBUFFERED=1',
            'export PYTHONFAULTHANDLER=1',
            'export PYTHONPATH="$RUNTIME_SHIMS:$COLAVLA_DEPS:$OPENLANE_DEPS:$MMLAB_ROOT/mmcv-1.7.2:$MMLAB_ROOT/mmdetection3d-1.0.0rc6:$ALG_ROOT:$ALG_ROOT/OpenLane-V2:${PYTHONPATH:-}"',
            'export TOKENIZERS_PARALLELISM=false',
            'export _CHECK_PEFT="${_CHECK_PEFT:-0}"',
            'export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"',
            'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"',
            'export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"',
            'export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"',
            'export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"',
            'echo "[colavla-env] MLP_WORKER_NUM=${MLP_WORKER_NUM:-unset} MLP_ROLE_INDEX=${MLP_ROLE_INDEX:-unset} MLP_WORKER_0_HOST=${MLP_WORKER_0_HOST:-unset} MLP_WORKER_0_PORT=${MLP_WORKER_0_PORT:-unset}"',
            'echo "[colavla-env] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"',
            'free -h || true',
            'df -h "$WORK_DIR" || true',
            'ulimit -a || true',
            _torch_ppu_probe(env_python='"$ENV/bin/python"'),
            _patch_mmcv_optional_ops_guard("colavla"),
            _patch_mmdet_focal_loss_torch_fallback(),
            _patch_mmcv_checkpoint_state_dict_precedence("colavla"),
            _patch_colavla_disable_flash_attention(),
            _patch_colavla_llama_attention_mask_compat(),
            *([] if phase == "overfit" else [_patch_colavla_trace_load_model()]),
            _patch_colavla_disable_optional_cuda_extensions(),
            _patch_mmdet3d_numpy_bool_alias(),
            _patch_colavla_openlane_ortools(),
            _patch_colavla_eval_shapely2_compat(),
            _patch_colavla_lazy_ipdb_import(),
            _patch_colavla_lane_parameterization_ann_info_sync(),
            _patch_colavla_pureqa_unused_artifacts(),
            _patch_colavla_config(),
            '"$ENV/bin/python" - <<\'PY\'',
            "import importlib",
            "import os",
            "from mmcv import Config",
            "from mmdet.datasets import build_dataset",
            "",
            "cfg = Config.fromfile(os.environ['PATCHED_CFG'])",
            "if cfg.get('custom_imports', None):",
            "    from mmcv.utils import import_modules_from_strings",
            "    import_modules_from_strings(**cfg['custom_imports'])",
            "if getattr(cfg, 'plugin', False):",
            "    importlib.import_module('.'.join(os.path.dirname(cfg.plugin_dir).split('/')))",
            "print('[colavla-gate] load_from', cfg.get('load_from', None), flush=True)",
            "print('[colavla-gate] resume_from_env', os.environ.get('RESUME_CKPT', ''), 'cfg_resume_from', cfg.get('resume_from', None), flush=True)",
            "print('[colavla-gate] optimizer_lr', cfg.optimizer.get('lr', None), 'optimizer_config', cfg.optimizer_config, flush=True)",
            "print('[colavla-gate] runner', cfg.runner, 'evaluation_interval', cfg.evaluation.interval, 'checkpoint_interval', cfg.checkpoint_config.interval, flush=True)",
            "if cfg.get('load_from', None) != 'ckpts/merge_trajproj.pth':",
            "    raise SystemExit('[colavla-error] unexpected load_from value')",
            "expected_max_iters = int(os.environ['STARVLA_COLAVLA_MAX_ITERS'])",
            "if int(cfg.runner.max_iters) != expected_max_iters:",
            "    raise SystemExit(f'[colavla-error] runner max_iters mismatch: {cfg.runner.max_iters} != {expected_max_iters}')",
            "expected_eval_interval = int(os.environ['STARVLA_COLAVLA_EVAL_INTERVAL'])",
            "if int(cfg.evaluation.interval) != expected_eval_interval:",
            "    raise SystemExit(f'[colavla-error] eval interval mismatch: {cfg.evaluation.interval} != {expected_eval_interval}')",
            "expected_checkpoint_interval = int(os.environ['STARVLA_COLAVLA_CHECKPOINT_INTERVAL'])",
            "if int(cfg.checkpoint_config.interval) != expected_checkpoint_interval:",
            "    raise SystemExit(f'[colavla-error] checkpoint interval mismatch: {cfg.checkpoint_config.interval} != {expected_checkpoint_interval}')",
            "dataset_cfg = cfg.data.val if os.environ.get('COLAVLA_PHASE') == 'eval' else cfg.data.train",
            "if os.environ.get('COLAVLA_PHASE') == 'eval':",
            "    dataset_cfg = dataset_cfg.copy()",
            "    dataset_cfg.test_mode = True",
            "ds = build_dataset(dataset_cfg)",
            "print('[colavla-gate] dataset', type(ds).__name__, 'len', len(ds), flush=True)",
            "if os.environ.get('COLAVLA_PHASE') == 'overfit':",
            "    minimum = int(os.environ['STARVLA_COLAVLA_MIN_DATASET_SIZE'])",
            "else:",
            "    minimum = 5000 if os.environ.get('COLAVLA_PHASE') == 'eval' else 28000",
            "if len(ds) < minimum:",
            "    raise SystemExit('[colavla-error] full nuScenes dataset is too small')",
            "PY",
            *launch_command,
        ]
    )


def _default_colavla_lr_scale(worker_gpu: str) -> str:
    try:
        gpu_count = float(worker_gpu)
    except ValueError:
        return ""
    if gpu_count <= 0:
        return ""
    linear_scale = gpu_count / 16.0
    if gpu_count >= 16:
        return ""
    return f"{linear_scale * 0.2:.12g}"


def _validate_positive_numeric_override(name: str, value: str, *, integer: bool = False) -> str:
    if not value:
        return ""
    try:
        parsed = int(value) if integer else float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    if integer and str(parsed) != value:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _default_colavla_grad_clip(worker_gpu: str) -> str:
    try:
        gpu_count = float(worker_gpu)
    except ValueError:
        return "10"
    return "10" if gpu_count >= 16 else "1"


def _build_autovla_command(
    *,
    code_root: str,
    env_path: str,
    mmlab_root: str,
    nuscenes_root: str,
    artifact_root: str,
    output_root: str,
    run_id: str,
    worker_gpu: str,
    phase: AutoVLAPhase,
    data_run_id: str = "",
    sft_run_id: str = "",
    checkpoint_path: str = "",
) -> str:
    del mmlab_root
    if phase not in {"full", "data", "sft", "eval"}:
        raise ValueError(f"unsupported AutoVLA phase: {phase}")
    run_data = phase in {"full", "data"}
    run_sft = phase in {"full", "sft"}
    run_eval = phase in {"full", "eval"}
    commands = [
        "set -eu",
        "echo \"[autovla-start] $(date -Iseconds) host=$(hostname)\"",
        f"ROOT={_quote(code_root)}",
        f"ENV={_quote(env_path)}",
        f"NUSCENES_ROOT={_quote(nuscenes_root)}",
        f"ARTIFACT_ROOT={_quote(artifact_root)}",
        f"OUTPUT_ROOT={_quote(output_root)}",
        f"RUN_ID={_quote(run_id)}",
        f"AUTOVLA_PHASE={_quote(phase)}",
        'ALG_ROOT="$ROOT/third_party/autovla"',
        'WORK_DIR="$OUTPUT_ROOT/$RUN_ID"',
        'RUNTIME_SHIMS="$WORK_DIR/starvla_runtime_shims"',
        f'DATA_RUN_ID="${{STARVLA_AUTOVLA_DATA_RUN_ID:-{_shell_parameter_default(data_run_id)}}}"',
        'if [ -z "$DATA_RUN_ID" ]; then case "$AUTOVLA_PHASE:$RUN_ID" in '
        'sft:autovla_nuscenes_sft_upstream_*) DATA_RUN_ID="autovla_nuscenes_data_upstream_${RUN_ID#autovla_nuscenes_sft_upstream_}" ;; '
        'eval:autovla_nuscenes_eval_upstream_*) DATA_RUN_ID="autovla_nuscenes_data_upstream_${RUN_ID#autovla_nuscenes_eval_upstream_}" ;; '
        '*) DATA_RUN_ID="$RUN_ID" ;; esac; fi',
        'DATA_WORK_DIR="$OUTPUT_ROOT/$DATA_RUN_ID"',
        f'SFT_RUN_ID="${{STARVLA_AUTOVLA_SFT_RUN_ID:-{_shell_parameter_default(sft_run_id)}}}"',
        'if [ -z "$SFT_RUN_ID" ]; then case "$AUTOVLA_PHASE:$RUN_ID" in '
        'eval:autovla_nuscenes_eval_upstream_*) SFT_RUN_ID="autovla_nuscenes_sft_upstream_${RUN_ID#autovla_nuscenes_eval_upstream_}" ;; '
        '*) SFT_RUN_ID="$RUN_ID" ;; esac; fi',
        'SFT_WORK_DIR="$OUTPUT_ROOT/$SFT_RUN_ID"',
        'TRAIN_JSON_DIR="${STARVLA_AUTOVLA_TRAIN_JSON_DIR:-$DATA_WORK_DIR/data/nuscenes_train}"',
        'VAL_JSON_DIR="${STARVLA_AUTOVLA_VAL_JSON_DIR:-$DATA_WORK_DIR/data/nuscenes_val}"',
        'CODEBOOK_PATH="${STARVLA_AUTOVLA_CODEBOOK_PATH:-$DATA_WORK_DIR/codebook_cache/agent_vocab.pkl}"',
        'AUTOVLA_MIN_TRAIN_JSON="${STARVLA_AUTOVLA_MIN_TRAIN_JSON:-19000}"',
        'AUTOVLA_MIN_VAL_JSON="${STARVLA_AUTOVLA_MIN_VAL_JSON:-5000}"',
        'PATCHED_CFG="$ALG_ROOT/config/training/${RUN_ID}.yaml"',
        'PATCHED_CFG_EVIDENCE="$WORK_DIR/qwen2.5-vl-3B-nusc-sft-starvla.yaml"',
        'SEG_DATA_PATH="${STARVLA_AUTOVLA_SEG_DATA_PATH:-$ARTIFACT_ROOT/nusc_eval_seg}"',
        'DRIVELM_PATH="${STARVLA_AUTOVLA_DRIVELM_PATH:-$ARTIFACT_ROOT/drivelm/v1_1_train_nus.json}"',
        f'CHECKPOINT_PATH="${{STARVLA_AUTOVLA_CHECKPOINT:-{_shell_parameter_default(checkpoint_path)}}}"',
        f"export STARVLA_AUTOVLA_NUM_GPUS={shlex.quote(str(worker_gpu))}",
        "check_file() { if [ ! -s \"$1\" ]; then echo \"[autovla-error] missing file: $1\" >&2; exit 10; fi; echo \"[autovla-check] file ok: $1\"; }",
        "check_dir() { if [ ! -d \"$1\" ]; then echo \"[autovla-error] missing dir: $1\" >&2; exit 11; fi; echo \"[autovla-check] dir ok: $1\"; }",
        "check_absent() { if [ -e \"$1\" ]; then echo \"[autovla-error] forbidden final checkpoint present: $1\" >&2; exit 12; fi; }",
        "json_count() { find \"$1\" -maxdepth 1 -type f -name '*.json' 2>/dev/null | wc -l | tr -d ' '; }",
        "wait_for_autovla_data_ready() { "
        "wait_seconds=\"${STARVLA_AUTOVLA_WAIT_SECONDS:-14400}\"; "
        "interval_seconds=\"${STARVLA_AUTOVLA_WAIT_INTERVAL_SECONDS:-120}\"; "
        "deadline=$(( $(date +%s) + wait_seconds )); "
        "while true; do "
        "train_count=$(json_count \"$TRAIN_JSON_DIR\"); "
        "val_count=$(json_count \"$VAL_JSON_DIR\"); "
        "codebook_state=missing; [ -s \"$CODEBOOK_PATH\" ] && codebook_state=ready; "
        "echo \"[autovla-wait] train_json=$train_count val_json=$val_count codebook=$codebook_state\"; "
        "if [ \"$train_count\" -ge \"$AUTOVLA_MIN_TRAIN_JSON\" ] && [ \"$val_count\" -ge \"$AUTOVLA_MIN_VAL_JSON\" ] && [ -s \"$CODEBOOK_PATH\" ]; then "
        "echo \"[autovla-wait] data artifacts ready\"; return 0; fi; "
        "if [ \"$wait_seconds\" -le 0 ] || [ \"$(date +%s)\" -ge \"$deadline\" ]; then "
        "echo \"[autovla-error] data artifacts not ready before SFT/eval\" >&2; return 16; fi; "
        "sleep \"$interval_seconds\"; "
        "done; }",
        'check_dir "$ALG_ROOT"',
        'check_file "$ENV/bin/python"',
        'check_file "$ALG_ROOT/tools/preprocessing/nusc_sample_generation.py"',
        'check_file "$ALG_ROOT/tools/action_token/action_token_cluster.py"',
        'check_file "$ALG_ROOT/tools/run_sft.py"',
        'check_file "$ALG_ROOT/tools/eval/nusc_eval.py"',
        'check_file "$ALG_ROOT/config/eval/qwen2.5-vl-3B-nusc-sft-eval.yaml"',
        'check_dir "$NUSCENES_ROOT/samples"',
        'check_dir "$NUSCENES_ROOT/sweeps"',
        'check_dir "$NUSCENES_ROOT/maps"',
        'check_dir "$NUSCENES_ROOT/v1.0-trainval"',
        'check_absent "$ARTIFACT_ROOT/final_weights"',
        'check_absent "$ARTIFACT_ROOT/autovla_final.ckpt"',
        'if [ "$AUTOVLA_PHASE" != "data" ]; then '
        'for candidate in "${STARVLA_AUTOVLA_QWEN25_VL_PATH:-}" "$ARTIFACT_ROOT/Qwen2.5-VL-3B-Instruct"; do '
        'if [ -n "$candidate" ] && [ -s "$candidate/config.json" ]; then QWEN25_VL_PATH="$candidate"; break; fi; done; '
        'if [ -z "${QWEN25_VL_PATH:-}" ]; then echo "[autovla-error] missing Qwen2.5-VL-3B-Instruct base model" >&2; exit 13; fi; '
        'else QWEN25_VL_PATH="${STARVLA_AUTOVLA_QWEN25_VL_PATH:-$ARTIFACT_ROOT/Qwen2.5-VL-3B-Instruct}"; fi',
        'export ROOT ENV NUSCENES_ROOT ARTIFACT_ROOT OUTPUT_ROOT RUN_ID AUTOVLA_PHASE ALG_ROOT WORK_DIR RUNTIME_SHIMS DATA_RUN_ID DATA_WORK_DIR SFT_RUN_ID SFT_WORK_DIR TRAIN_JSON_DIR VAL_JSON_DIR CODEBOOK_PATH AUTOVLA_MIN_TRAIN_JSON AUTOVLA_MIN_VAL_JSON PATCHED_CFG PATCHED_CFG_EVIDENCE SEG_DATA_PATH DRIVELM_PATH CHECKPOINT_PATH QWEN25_VL_PATH',
        'mkdir -p "$WORK_DIR" "$RUNTIME_SHIMS" "$TRAIN_JSON_DIR" "$VAL_JSON_DIR" "$(dirname "$CODEBOOK_PATH")" "$ALG_ROOT/config/training"',
        'cd "$ALG_ROOT"',
        'export PYTHONUNBUFFERED=1',
        'export PYTHONFAULTHANDLER=1',
        'export PYTHONPATH="$RUNTIME_SHIMS:$ALG_ROOT:$ALG_ROOT/navsim:${PYTHONPATH:-}"',
        'export TOKENIZERS_PARALLELISM=false',
        'export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python',
        'export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"',
        'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"',
        'export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"',
        'export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"',
        'export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"',
        _torch_ppu_probe(env_python='"$ENV/bin/python"', label="autovla"),
        _write_autovla_runtime_shims(),
        _patch_autovla_optional_pdm_reward_import(),
        _patch_autovla_action_token_cluster_lightning_fallback(),
        _patch_autovla_action_token_cluster_empty_guard(),
        _patch_autovla_run_sft_save_dir(),
        _patch_autovla_run_sft_ppu_trainer(),
        _patch_autovla_training_config(),
    ]
    if run_data:
        commands.extend(
            [
                'DRIVELM_ARG=""',
                'if [ -s "$DRIVELM_PATH" ]; then DRIVELM_ARG="--drivelm_path $DRIVELM_PATH"; echo "[autovla-data] using DriveLM annotations: $DRIVELM_PATH"; else echo "[autovla-data] DriveLM annotations not present; generating action-only nuScenes JSON"; fi',
                'if [ "$(json_count "$TRAIN_JSON_DIR")" -lt "$AUTOVLA_MIN_TRAIN_JSON" ]; then "$ENV/bin/python" tools/preprocessing/nusc_sample_generation.py --nuscenes_path "$NUSCENES_ROOT" --output_dir "$TRAIN_JSON_DIR" --split train --version v1.0-trainval $DRIVELM_ARG; else echo "[autovla-data] reuse train json dir: $TRAIN_JSON_DIR"; fi',
                'if [ "$(json_count "$VAL_JSON_DIR")" -lt "$AUTOVLA_MIN_VAL_JSON" ]; then "$ENV/bin/python" tools/preprocessing/nusc_sample_generation.py --nuscenes_path "$NUSCENES_ROOT" --output_dir "$VAL_JSON_DIR" --split val --version v1.0-trainval; else echo "[autovla-data] reuse val json dir: $VAL_JSON_DIR"; fi',
                'if [ ! -s "$CODEBOOK_PATH" ]; then "$ENV/bin/python" tools/action_token/action_token_cluster.py --data_path "$TRAIN_JSON_DIR" --output "$CODEBOOK_PATH" --num_cluster "${STARVLA_AUTOVLA_NUM_CLUSTER:-2048}" --n_trajs "${STARVLA_AUTOVLA_N_TRAJS:-2048000}" --tol_dist "${STARVLA_AUTOVLA_TOL_DIST:-0.05}"; else echo "[autovla-data] reuse action codebook: $CODEBOOK_PATH"; fi',
            ]
        )
    else:
        commands.extend(
            [
                'wait_for_autovla_data_ready',
                'check_dir "$TRAIN_JSON_DIR"',
                'check_dir "$VAL_JSON_DIR"',
                'check_file "$CODEBOOK_PATH"',
            ]
        )
    commands.extend(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import os",
            "from pathlib import Path",
            "",
            "checks = [",
            "    ('train', Path(os.environ['TRAIN_JSON_DIR']), int(os.environ['AUTOVLA_MIN_TRAIN_JSON'])),",
            "    ('val', Path(os.environ['VAL_JSON_DIR']), int(os.environ['AUTOVLA_MIN_VAL_JSON'])),",
            "]",
            "for name, path, minimum in checks:",
            "    count = len(list(path.glob('*.json')))",
            "    print('[autovla-gate]', name, 'json_rows', count, flush=True)",
            "    if count < minimum:",
            "        raise SystemExit(f'[autovla-error] {name} json rows too small')",
            "codebook = Path(os.environ['CODEBOOK_PATH'])",
            "if not codebook.is_file() or codebook.stat().st_size <= 0:",
            "    raise SystemExit(f'[autovla-error] missing action codebook: {codebook}')",
            "print('[autovla-gate] codebook_bytes', codebook.stat().st_size, flush=True)",
            "PY",
        ]
    )
    if run_data and not run_sft and not run_eval:
        commands.append('echo "[autovla-done] data prep finished; SFT phase should use --algorithm autovla_sft"')
    if run_sft:
        commands.extend(
            [
                '"$ENV/bin/python" - <<\'PY\'',
                "import importlib",
                "import os",
                "import torch",
                "",
                "required = ['transformers', 'pytorch_lightning', 'qwen_vl_utils', 'nuplan', 'nuscenes', 'yaml']",
                "for name in required:",
                "    importlib.import_module(name)",
                "print('[autovla-gate] imports ok', flush=True)",
                "print('[autovla-gate] torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'count', torch.cuda.device_count(), flush=True)",
                "print('[autovla-gate] qwen2_5_vl_path', os.environ['QWEN25_VL_PATH'], flush=True)",
                "PY",
                'echo "[autovla-train] launching upstream AutoVLA SFT run_id=$RUN_ID"',
                '"$ENV/bin/python" tools/run_sft.py --config "training/${RUN_ID}"',
                'echo "[autovla-train] SFT finished; checkpoints should be under $WORK_DIR/sft"',
            ]
        )
    if run_eval:
        commands.extend(
            [
                'if [ -z "$CHECKPOINT_PATH" ]; then CHECKPOINT_PATH=$(find "$WORK_DIR/sft" "$SFT_WORK_DIR/sft" "$ALG_ROOT/runs/sft" -type f -name "*.ckpt" 2>/dev/null | sort | tail -n 1 || true); fi',
                'if [ -z "$CHECKPOINT_PATH" ]; then echo "[autovla-error] missing checkpoint for evaluation" >&2; exit 14; fi',
                'check_file "$CHECKPOINT_PATH"',
                'check_dir "$SEG_DATA_PATH"',
                'if [ "$(find "$SEG_DATA_PATH" -maxdepth 1 -type f -name "*.pt" | head -n 1 | wc -l | tr -d " ")" = "0" ]; then echo "[autovla-error] missing nuScenes segmentation .pt files: $SEG_DATA_PATH" >&2; exit 15; fi',
                'echo "[autovla-eval] launching upstream AutoVLA nuScenes evaluation checkpoint=$CHECKPOINT_PATH"',
                '"$ENV/bin/python" tools/eval/nusc_eval.py --config "$PATCHED_CFG_EVIDENCE" --checkpoint "$CHECKPOINT_PATH" --seg_data_path "$SEG_DATA_PATH" --output "$WORK_DIR/nusc_planning_table.txt"',
                'echo "[autovla-done] evaluation finished; metrics=$WORK_DIR/nusc_planning_table.txt"',
            ]
        )
    return "\n".join(commands)


def _build_fsdrive_command(
    *,
    code_root: str,
    env_path: str,
    mmlab_root: str,
    nuscenes_root: str,
    artifact_root: str,
    output_root: str,
    run_id: str,
    worker_gpu: str,
    phase: FSDrivePhase = "full",
    train_run_id: str = "",
    model_path: str = "",
) -> str:
    if phase not in {"full", "data", "train", "eval"}:
        raise ValueError(f"unsupported FSDrive phase: {phase}")
    run_data = phase in {"full", "data"}
    run_train = phase in {"full", "train"}
    run_eval = phase == "eval"
    default_train_run_id = train_run_id or (
        run_id
        if phase in {"full", "train"}
        else f"fsdrive_nuscenes_train_upstream_{run_id.removeprefix('fsdrive_nuscenes_eval_upstream_')}"
    )
    default_model_path = model_path or f"{output_root}/{default_train_run_id}/sft"
    commands = [
        "set -eu",
        "echo \"[fsdrive-start] $(date -Iseconds) host=$(hostname)\"",
        f"ROOT={_quote(code_root)}",
        f"ENV={_quote(env_path)}",
        f"MMLAB_ROOT={_quote(mmlab_root)}",
        f"NUSCENES_ROOT={_quote(nuscenes_root)}",
        f"ARTIFACT_ROOT={_quote(artifact_root)}",
        f"OUTPUT_ROOT={_quote(output_root)}",
        f"RUN_ID={_quote(run_id)}",
        f"FSDRIVE_PHASE={_quote(phase)}",
        'ALG_ROOT="$ROOT/third_party/fsdrive"',
        'LF_ROOT="$ALG_ROOT/LLaMA-Factory"',
        'WORK_DIR="$OUTPUT_ROOT/$RUN_ID"',
        'PRETRAIN_CFG="$WORK_DIR/pretrain_starvla_dwc.yaml"',
        'SFT_CFG="$WORK_DIR/sft_starvla_dwc.yaml"',
        'MOVQGAN_CKPT="$ARTIFACT_ROOT/movqgan/movqgan_270M.ckpt"',
        'SOURCE_INFOS="$ARTIFACT_ROOT/source_infos"',
        'LF_DEPS="$ARTIFACT_ROOT/llamafactory_python_deps"',
        f"FSDRIVE_TRAIN_RUN_ID={_quote(default_train_run_id)}",
        f"EVAL_MODEL_PATH={_quote(default_model_path)}",
        f"export NPROC_PER_NODE={shlex.quote(str(worker_gpu))}",
        "export FORCE_TORCHRUN=1 NNODES=\"${MLP_WORKER_NUM:-1}\" NODE_RANK=\"${MLP_ROLE_INDEX:-0}\"",
        "export MASTER_ADDR=\"${MLP_WORKER_0_HOST:-127.0.0.1}\" MASTER_PORT=\"${MLP_WORKER_0_PORT:-29511}\"",
        "check_file() { if [ ! -s \"$1\" ]; then echo \"[fsdrive-error] missing file: $1\" >&2; exit 10; fi; echo \"[fsdrive-check] file ok: $1\"; }",
        "check_dir() { if [ ! -d \"$1\" ]; then echo \"[fsdrive-error] missing dir: $1\" >&2; exit 11; fi; echo \"[fsdrive-check] dir ok: $1\"; }",
        "check_absent() { if [ -e \"$1\" ]; then echo \"[fsdrive-error] forbidden final checkpoint present: $1\" >&2; exit 12; fi; }",
        "fsdrive_keepalive() { while true; do echo \"[fsdrive-keepalive] $(date -Iseconds) phase=$FSDRIVE_PHASE\"; "
        "for path in \"$ALG_ROOT/create_data/cached_nuscenes_info.pkl\" \"$ALG_ROOT/MoVQGAN/gt_indices_pretrain.json\" \"$ALG_ROOT/MoVQGAN/gt_indices_sft.json\" \"$LF_ROOT/data/pretrain_data.json\" \"$LF_ROOT/data/train_cot_motion.json\" \"$LF_ROOT/data/val_cot_motion.json\"; do "
        "if [ -e \"$path\" ]; then ls -lh \"$path\" || true; fi; done; sleep 60; done; }",
        "start_fsdrive_keepalive() { fsdrive_keepalive & FSDRIVE_KEEPALIVE_PID=$!; }",
        "stop_fsdrive_keepalive() { if [ -n \"${FSDRIVE_KEEPALIVE_PID:-}\" ]; then kill \"$FSDRIVE_KEEPALIVE_PID\" >/dev/null 2>&1 || true; wait \"$FSDRIVE_KEEPALIVE_PID\" >/dev/null 2>&1 || true; fi; }",
        "trap stop_fsdrive_keepalive EXIT INT TERM",
        'check_dir "$ALG_ROOT"',
        'check_dir "$LF_ROOT"',
        'check_file "$ENV/bin/python"',
        'check_dir "$NUSCENES_ROOT/samples"',
        'check_dir "$NUSCENES_ROOT/sweeps"',
        'check_dir "$NUSCENES_ROOT/maps"',
        'check_dir "$NUSCENES_ROOT/v1.0-trainval"',
        'check_file "$MOVQGAN_CKPT"',
        'check_file "$SOURCE_INFOS/vad_nuscenes_infos_temporal_train.pkl"',
        'check_file "$SOURCE_INFOS/vad_nuscenes_infos_temporal_val.pkl"',
        'check_file "$SOURCE_INFOS/gt_traj.pkl"',
        'check_file "$SOURCE_INFOS/gt_traj_mask.pkl"',
        'check_file "$SOURCE_INFOS/uniad_gt_seg.pkl"',
        'check_file "$SOURCE_INFOS/stp3_gt_seg.pkl"',
        'check_dir "$LF_DEPS/transformers"',
        'check_dir "$LF_DEPS/tokenizers"',
        'check_dir "$LF_DEPS/accelerate"',
        'check_dir "$LF_DEPS/datasets"',
        'check_absent "$ARTIFACT_ROOT/final_weights"',
        'check_absent "$ARTIFACT_ROOT/fsdrive_sft"',
        'for candidate in "${STARVLA_FSDRIVE_QWEN2_VL_PATH:-}" "$ARTIFACT_ROOT/Qwen2-VL-2B-Instruct"; do '
        'if [ -n "$candidate" ] && [ -s "$candidate/config.json" ]; then QWEN2_VL_PATH="$candidate"; break; fi; done',
        'if [ -z "${QWEN2_VL_PATH:-}" ]; then echo "[fsdrive-error] missing Qwen2-VL-2B-Instruct base model" >&2; exit 13; fi',
        'export ROOT ENV MMLAB_ROOT NUSCENES_ROOT ARTIFACT_ROOT OUTPUT_ROOT RUN_ID FSDRIVE_PHASE ALG_ROOT LF_ROOT WORK_DIR PRETRAIN_CFG SFT_CFG MOVQGAN_CKPT SOURCE_INFOS LF_DEPS QWEN2_VL_PATH FSDRIVE_TRAIN_RUN_ID EVAL_MODEL_PATH',
        'echo "[fsdrive-check] phase=$FSDRIVE_PHASE qwen2_vl_path=$QWEN2_VL_PATH"',
        'mkdir -p "$WORK_DIR" "$LF_ROOT/data/nuscenes" "$ALG_ROOT/tools/data/metrics"',
        'for name in maps samples sweeps v1.0-trainval can_bus; do if [ -e "$NUSCENES_ROOT/$name" ]; then ln -sfn "$NUSCENES_ROOT/$name" "$LF_ROOT/data/nuscenes/$name"; fi; done',
        'ln -sfn "$SOURCE_INFOS/gt_traj.pkl" "$ALG_ROOT/tools/data/metrics/gt_traj.pkl"',
        'ln -sfn "$SOURCE_INFOS/gt_traj_mask.pkl" "$ALG_ROOT/tools/data/metrics/gt_traj_mask.pkl"',
        'ln -sfn "$SOURCE_INFOS/uniad_gt_seg.pkl" "$ALG_ROOT/tools/data/metrics/uniad_gt_seg.pkl"',
        'ln -sfn "$SOURCE_INFOS/stp3_gt_seg.pkl" "$ALG_ROOT/tools/data/metrics/stp3_gt_seg.pkl"',
        'cd "$ALG_ROOT"',
        'export PYTHONUNBUFFERED=1',
        'export PYTHONFAULTHANDLER=1',
        'export PYTHONPATH="$LF_DEPS:$LF_ROOT/src:$ALG_ROOT/MoVQGAN:$ALG_ROOT/create_data:$ALG_ROOT:${PYTHONPATH:-}"',
        'export PATH="$ENV/bin:$PATH"',
        'export TOKENIZERS_PARALLELISM=false',
        'export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python',
        'export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"',
        'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"',
        'export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"',
        'export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"',
        'export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"',
        'export STARVLA_FSDRIVE_MOVQGAN_CKPT="$MOVQGAN_CKPT"',
        _torch_ppu_probe(env_python='"$ENV/bin/python"', label="fsdrive"),
        _patch_fsdrive_movqgan_loader(),
    ]
    if run_data:
        commands.append(_generate_fsdrive_cached_info())
    else:
        commands.append('check_file "$ALG_ROOT/create_data/cached_nuscenes_info.pkl"')
    commands.extend(
        [
            _patch_fsdrive_dataset_info(),
            _patch_fsdrive_llamafactory_headless_cli(),
            _patch_fsdrive_train_configs(),
            '"$ENV/bin/python" - <<\'PY\'',
            "import importlib",
            "import os",
            "from pathlib import Path",
            "import torch",
            "",
            "required = ['tiktoken', 'nuscenes', 'PIL', 'torchvision', 'yaml']",
            "for name in required:",
            "    importlib.import_module(name)",
            "print('[fsdrive-gate] imports ok', flush=True)",
            "print('[fsdrive-gate] torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'count', torch.cuda.device_count(), flush=True)",
            "print('[fsdrive-gate] qwen2_vl_path', os.environ['QWEN2_VL_PATH'], flush=True)",
            "print('[fsdrive-gate] movqgan_ckpt_size', Path(os.environ['STARVLA_FSDRIVE_MOVQGAN_CKPT']).stat().st_size, flush=True)",
            "PY",
            'if ! "$ENV/bin/python" -c "import llamafactory" >/dev/null 2>&1; then "$ENV/bin/python" -m pip install -e "$LF_ROOT" --no-build-isolation --no-deps; fi',
            '"$ENV/bin/python" -m llamafactory.cli version',
        ]
    )
    if run_data:
        commands.extend(
            [
                'start_fsdrive_keepalive',
                'if [ ! -s "$ALG_ROOT/MoVQGAN/gt_indices_pretrain.json" ]; then "$ENV/bin/python" MoVQGAN/pretrain_data.py; else echo "[fsdrive-data] reuse MoVQGAN/gt_indices_pretrain.json"; fi',
                'if [ ! -s "$ALG_ROOT/MoVQGAN/gt_indices_sft.json" ]; then "$ENV/bin/python" MoVQGAN/sft_data.py; else echo "[fsdrive-data] reuse MoVQGAN/gt_indices_sft.json"; fi',
                'if [ ! -s "$LF_ROOT/data/pretrain_data.json" ]; then "$ENV/bin/python" create_data/pretrain_data.py; else echo "[fsdrive-data] reuse pretrain_data.json"; fi',
                'if [ ! -s "$LF_ROOT/data/train_cot_motion.json" ]; then "$ENV/bin/python" create_data/sft_data.py --split train; else echo "[fsdrive-data] reuse train_cot_motion.json"; fi',
                'if [ ! -s "$LF_ROOT/data/val_cot_motion.json" ]; then "$ENV/bin/python" create_data/sft_data.py --split val; else echo "[fsdrive-data] reuse val_cot_motion.json"; fi',
                'stop_fsdrive_keepalive',
            ]
        )
    else:
        commands.extend(
            [
                'check_file "$ALG_ROOT/MoVQGAN/gt_indices_pretrain.json"',
                'check_file "$ALG_ROOT/MoVQGAN/gt_indices_sft.json"',
                'check_file "$LF_ROOT/data/pretrain_data.json"',
                'check_file "$LF_ROOT/data/train_cot_motion.json"',
                'check_file "$LF_ROOT/data/val_cot_motion.json"',
            ]
        )
    commands.extend(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import json",
            "from pathlib import Path",
            "",
            "checks = {",
            "    'pretrain_data': Path('LLaMA-Factory/data/pretrain_data.json'),",
            "    'train_cot_motion': Path('LLaMA-Factory/data/train_cot_motion.json'),",
            "    'val_cot_motion': Path('LLaMA-Factory/data/val_cot_motion.json'),",
            "}",
            "for name, path in checks.items():",
            "    rows = json.loads(path.read_text(encoding='utf-8'))",
            "    print('[fsdrive-gate]', name, 'rows', len(rows), flush=True)",
            "    if name == 'train_cot_motion' and len(rows) < 20000:",
            "        raise SystemExit('[fsdrive-error] train_cot_motion full train set too small')",
            "    if name == 'val_cot_motion' and len(rows) < 5000:",
            "        raise SystemExit('[fsdrive-error] val_cot_motion full val set too small')",
            "PY",
        ]
    )
    if run_data and not run_train:
        commands.append('echo "[fsdrive-done] data prep finished; training phase should use --algorithm fsdrive_train"')
    if run_train:
        commands.extend(
            [
                'echo "[fsdrive-train] launching upstream FSDrive pretrain run_id=$RUN_ID"',
                'cd "$LF_ROOT"',
                '"$ENV/bin/python" -m llamafactory.cli train "$PRETRAIN_CFG"',
                'echo "[fsdrive-train] launching upstream FSDrive SFT run_id=$RUN_ID"',
                '"$ENV/bin/python" -m llamafactory.cli train "$SFT_CFG"',
                'echo "[fsdrive-done] training finished; inference/eval should consume $WORK_DIR/sft"',
            ]
        )
    if run_eval:
        commands.extend(
            [
                'check_dir "$EVAL_MODEL_PATH"',
                'if [ ! -s "$EVAL_MODEL_PATH/config.json" ] && [ ! -s "$EVAL_MODEL_PATH/adapter_config.json" ]; then echo "[fsdrive-error] missing FSDrive eval model config under $EVAL_MODEL_PATH" >&2; exit 14; fi',
                '"$ENV/bin/python" - <<\'PY\'',
                "import importlib",
                "for name in ['vllm', 'llamafactory']:",
                "    importlib.import_module(name)",
                "print('[fsdrive-eval-gate] inference imports ok', flush=True)",
                "PY",
                'echo "[fsdrive-eval] launching upstream FSDrive vllm inference run_id=$RUN_ID model=$EVAL_MODEL_PATH"',
                'rm -f "$LF_ROOT/results.jsonl" "$LF_ROOT/eval_traj.json"',
                'cd "$LF_ROOT"',
                '"$ENV/bin/python" scripts/vllm_infer.py --model_name_or_path "$EVAL_MODEL_PATH" --dataset val_cot_motion --template qwen2_vl --cutoff_len 32768 --max_new_tokens 2048 --image_resolution 524288 --save_name results.jsonl --temperature 0.1 --top_p 0.1 --top_k 10',
                'check_file "$LF_ROOT/results.jsonl"',
                'cd "$ALG_ROOT"',
                '"$ENV/bin/python" tools/match.py --pred_trajs_path "$LF_ROOT/results.jsonl" --token_traj_path "$LF_ROOT/data/val_cot_motion.json"',
                'check_file "$LF_ROOT/eval_traj.json"',
                'cp "$LF_ROOT/results.jsonl" "$WORK_DIR/results.jsonl"',
                'cp "$LF_ROOT/eval_traj.json" "$WORK_DIR/eval_traj.json"',
                'echo "[fsdrive-eval] computing upstream UniAD L2/collision metrics"',
                '"$ENV/bin/python" tools/evaluation/evaluation.py --metric uniad --result_file "$LF_ROOT/eval_traj.json" | tee "$WORK_DIR/fsdrive_eval_uniad.txt"',
                'echo "[fsdrive-eval] computing upstream STP-3 L2/collision metrics"',
                '"$ENV/bin/python" tools/evaluation/evaluation.py --metric stp3 --result_file "$LF_ROOT/eval_traj.json" | tee "$WORK_DIR/fsdrive_eval_stp3.txt"',
                'echo "[fsdrive-done] evaluation finished; metrics=$WORK_DIR/fsdrive_eval_uniad.txt,$WORK_DIR/fsdrive_eval_stp3.txt"',
            ]
        )
    return "\n".join(commands)


def _build_onedrive_command(
    *,
    code_root: str,
    env_path: str,
    mmlab_root: str,
    nuscenes_root: str,
    artifact_root: str,
    output_root: str,
    run_id: str,
    worker_gpu: str,
    phase: OneDrivePhase,
) -> str:
    config_by_phase = {
        "stage1": "projects/configs/OneDrive/stage1_perception_pretrain.py",
        "stage2": "projects/configs/OneDrive/stage2_planning_adaptation.py",
        "stage3": "projects/configs/OneDrive/stage3_joint_training.py",
        "eval": "projects/configs/OneDrive/stage3_joint_training.py",
    }
    stage1_default = "onedrive_stage1_nuscenes_upstream_r1"
    stage2_default = "onedrive_stage2_nuscenes_upstream_r1"
    commands = [
        "set -eu",
        "echo \"[onedrive-start] $(date -Iseconds) host=$(hostname)\"",
        f"ROOT={_quote(code_root)}",
        f"ENV={_quote(env_path)}",
        f"MMLAB_ROOT={_quote(mmlab_root)}",
        f"NUSCENES_ROOT={_quote(nuscenes_root)}",
        f"ARTIFACT_ROOT={_quote(artifact_root)}",
        f"OUTPUT_ROOT={_quote(output_root)}",
        f"RUN_ID={_quote(run_id)}",
        f"ONEDRIVE_PHASE={_quote(phase)}",
        'ALG_ROOT="$ROOT/third_party/onedrive"',
        'COLAVLA_ROOT="${STARVLA_ONEDRIVE_COLAVLA_ROOT:-$ROOT/third_party/colavla}"',
        'CFG="$ALG_ROOT/%s"' % config_by_phase[phase],
        'WORK_DIR="$OUTPUT_ROOT/$RUN_ID"',
        'PATCHED_CFG="$ALG_ROOT/projects/configs/${RUN_ID}_starvla_dwc.py"',
        'PATCHED_CFG_EVIDENCE="$WORK_DIR/onedrive_starvla_dwc.py"',
        'DATA_NUSC_ROOT="${STARVLA_ONEDRIVE_DATA_NUSC_ROOT:-$ARTIFACT_ROOT/data_nusc}"',
        'DATA_NUSC_ZIP="${STARVLA_ONEDRIVE_DATA_NUSC_ZIP:-$ARTIFACT_ROOT/data_nusc.zip}"',
        'INTERNVL_ROOT="${STARVLA_ONEDRIVE_INTERNVL3_ROOT:-$ARTIFACT_ROOT/ckpts/InternVL3-1B}"',
        'OPENLANE_ROOT="${STARVLA_ONEDRIVE_OPENLANE_ROOT:-$COLAVLA_ROOT/OpenLane-V2}"',
        'OPENLANE_DEPS="${STARVLA_ONEDRIVE_OPENLANE_DEPS:-$ARTIFACT_ROOT/openlane_python_deps_nodeps}"',
        'if [ ! -d "$OPENLANE_DEPS/ortools" ] && [ -d "$(dirname "$ARTIFACT_ROOT")/colavla_artifacts/openlane_python_deps_nodeps/ortools" ]; then OPENLANE_DEPS="$(dirname "$ARTIFACT_ROOT")/colavla_artifacts/openlane_python_deps_nodeps"; fi',
        'KMEANS_PLAN6="${STARVLA_ONEDRIVE_KMEANS_PLAN6:-$ARTIFACT_ROOT/kmeans/kmeans_plan_6.npy}"',
        'UNIDRIVE_ROOT="$(dirname "$MMLAB_ROOT")"',
        'if [ ! -s "$KMEANS_PLAN6" ] && [ -s "$UNIDRIVE_ROOT/nuScenes/data/kmeans/kmeans_plan_6.npy" ]; then KMEANS_PLAN6="$UNIDRIVE_ROOT/nuScenes/data/kmeans/kmeans_plan_6.npy"; fi',
        f'PREV_STAGE1_CKPT="${{STARVLA_ONEDRIVE_STAGE1_CKPT:-$OUTPUT_ROOT/{stage1_default}/latest.pth}}"',
        f'PREV_STAGE2_CKPT="${{STARVLA_ONEDRIVE_STAGE2_CKPT:-$OUTPUT_ROOT/{stage2_default}/latest.pth}}"',
        'EVAL_CKPT="${STARVLA_ONEDRIVE_EVAL_CKPT:-$OUTPUT_ROOT/onedrive_stage3_nuscenes_upstream_r1/latest.pth}"',
        f"export STARVLA_ONEDRIVE_NUM_GPUS={shlex.quote(str(worker_gpu))}",
        "export ROOT ENV MMLAB_ROOT NUSCENES_ROOT ARTIFACT_ROOT OUTPUT_ROOT ALG_ROOT COLAVLA_ROOT OPENLANE_ROOT OPENLANE_DEPS WORK_DIR",
        "export RUN_ID ONEDRIVE_PHASE PATCHED_CFG PATCHED_CFG_EVIDENCE DATA_NUSC_ROOT DATA_NUSC_ZIP",
        "export INTERNVL_ROOT KMEANS_PLAN6 PREV_STAGE1_CKPT PREV_STAGE2_CKPT EVAL_CKPT",
        "check_file() { if [ ! -s \"$1\" ]; then echo \"[onedrive-error] missing file: $1\" >&2; exit 10; fi; echo \"[onedrive-check] file ok: $1\"; }",
        "check_dir() { if [ ! -d \"$1\" ]; then echo \"[onedrive-error] missing dir: $1\" >&2; exit 11; fi; echo \"[onedrive-check] dir ok: $1\"; }",
        "check_absent() { if [ -e \"$1\" ]; then echo \"[onedrive-error] forbidden upstream final checkpoint present: $1\" >&2; exit 12; fi; }",
        'check_dir "$ALG_ROOT"',
        'check_dir "$COLAVLA_ROOT/projects/mmdet3d_plugin/datasets"',
        'check_dir "$OPENLANE_ROOT/openlanev2"',
        'check_dir "$OPENLANE_DEPS/ortools"',
        'check_dir "$OPENLANE_DEPS/similaritymeasures"',
        'check_dir "$OPENLANE_DEPS/iso3166"',
        'check_file "$ENV/bin/python"',
        'check_file "$CFG"',
        'check_dir "$MMLAB_ROOT/mmcv-1.7.2"',
        'check_dir "$MMLAB_ROOT/mmdetection3d-1.0.0rc6"',
        'check_dir "$NUSCENES_ROOT/samples"',
        'check_dir "$NUSCENES_ROOT/sweeps"',
        'check_dir "$NUSCENES_ROOT/maps"',
        'check_dir "$NUSCENES_ROOT/v1.0-trainval"',
        'if [ ! -s "$DATA_NUSC_ROOT/nuscenes2d_ego_temporal_infos_train.pkl" ]; then check_file "$DATA_NUSC_ZIP"; mkdir -p "$ARTIFACT_ROOT/data_nusc_extract"; unzip -q -o "$DATA_NUSC_ZIP" -d "$ARTIFACT_ROOT/data_nusc_extract"; FOUND_INFO="$(find "$ARTIFACT_ROOT/data_nusc_extract" -name nuscenes2d_ego_temporal_infos_train.pkl | head -n 1)"; if [ -z "$FOUND_INFO" ]; then echo "[onedrive-error] data_nusc.zip did not contain nuscenes2d info files" >&2; exit 13; fi; DATA_NUSC_ROOT="$(dirname "$FOUND_INFO")"; export DATA_NUSC_ROOT; fi',
        'check_file "$DATA_NUSC_ROOT/nuscenes2d_ego_temporal_infos_train.pkl"',
        'check_file "$DATA_NUSC_ROOT/nuscenes2d_ego_temporal_infos_val.pkl"',
        'check_file "$DATA_NUSC_ROOT/lane_obj_train.pkl"',
        'check_file "$DATA_NUSC_ROOT/data_dict_subset_B_val.pkl"',
        'check_file "$KMEANS_PLAN6"',
        'check_dir "$DATA_NUSC_ROOT/vqa/train"',
        'check_dir "$DATA_NUSC_ROOT/desc/train"',
        'check_dir "$DATA_NUSC_ROOT/conv/train"',
        'check_dir "$DATA_NUSC_ROOT/keywords/train"',
        'check_dir "$DATA_NUSC_ROOT/vqa/val"',
        'check_dir "$DATA_NUSC_ROOT/conv/val"',
        'check_dir "$DATA_NUSC_ROOT/eval_cf"',
        'check_dir "$INTERNVL_ROOT"',
        'check_file "$INTERNVL_ROOT/config.json"',
        'check_file "$INTERNVL_ROOT/tokenizer_config.json"',
        'if [ ! -s "$INTERNVL_ROOT/model.safetensors" ] && [ ! -s "$INTERNVL_ROOT/pytorch_model.bin.index.json" ] && [ ! -s "$INTERNVL_ROOT/model.safetensors.index.json" ]; then echo "[onedrive-error] missing InternVL3 model weights" >&2; exit 14; fi',
        'check_absent "$ARTIFACT_ROOT/final_weights/onedrive_stage3.pth"',
        'check_absent "$ALG_ROOT/ckpts/onedrive_stage3.pth"',
        'if [ "$ONEDRIVE_PHASE" = "stage2" ]; then check_file "$PREV_STAGE1_CKPT"; fi',
        'if [ "$ONEDRIVE_PHASE" = "stage3" ]; then check_file "$PREV_STAGE2_CKPT"; fi',
        'if [ "$ONEDRIVE_PHASE" = "eval" ]; then check_file "$EVAL_CKPT"; fi',
        'mkdir -p "$WORK_DIR" "$ALG_ROOT/data/nuscenes" "$ALG_ROOT/ckpts" "$ALG_ROOT/other" "$ROOT/third_party"',
        'ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ROOT/third_party/mmdetection3d"',
        'ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ROOT/third_party/mmcv"',
        'ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ROOT/mmdetection3d"',
        'ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ROOT/mmcv"',
        'ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ALG_ROOT/mmdetection3d"',
        'ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ALG_ROOT/mmcv"',
        'ln -sfn "$COLAVLA_ROOT/projects/mmdet3d_plugin/datasets" "$ALG_ROOT/projects/mmdet3d_plugin/datasets"',
        'ln -sfn "$OPENLANE_ROOT" "$ALG_ROOT/OpenLane-V2"',
        'if [ -d "$COLAVLA_ROOT/projects/mmdet3d_plugin/models/backbones/layers" ]; then mkdir -p "$ALG_ROOT/projects/mmdet3d_plugin/models/backbones"; ln -sfn "$COLAVLA_ROOT/projects/mmdet3d_plugin/models/backbones/layers" "$ALG_ROOT/projects/mmdet3d_plugin/models/backbones/layers"; fi',
        'if [ -d "$COLAVLA_ROOT/projects/mmdet3d_plugin/models/backbones/utils" ]; then mkdir -p "$ALG_ROOT/projects/mmdet3d_plugin/models/backbones"; ln -sfn "$COLAVLA_ROOT/projects/mmdet3d_plugin/models/backbones/utils" "$ALG_ROOT/projects/mmdet3d_plugin/models/backbones/utils"; fi',
        'for name in maps samples sweeps v1.0-trainval can_bus gts; do if [ -e "$NUSCENES_ROOT/$name" ]; then ln -sfn "$NUSCENES_ROOT/$name" "$ALG_ROOT/data/nuscenes/$name"; fi; done',
        'for name in nuscenes2d_ego_temporal_infos_train.pkl nuscenes2d_ego_temporal_infos_val.pkl lane_obj_train.pkl data_dict_subset_B_val.pkl; do ln -sfn "$DATA_NUSC_ROOT/$name" "$ALG_ROOT/data/nuscenes/$name"; done',
        'for name in data_dict_sample.pkl data_dict_subset_B.json data_dict_subset_B_train.pkl; do if [ -s "$DATA_NUSC_ROOT/$name" ]; then ln -sfn "$DATA_NUSC_ROOT/$name" "$ALG_ROOT/data/nuscenes/$name"; fi; done',
        'for name in vqa desc conv keywords eval_cf; do if [ -e "$DATA_NUSC_ROOT/$name" ]; then ln -sfn "$DATA_NUSC_ROOT/$name" "$ALG_ROOT/data/nuscenes/$name"; fi; done',
        'ln -sfn "$INTERNVL_ROOT" "$ALG_ROOT/ckpts/InternVL3-1B"',
        'ln -sfn "$KMEANS_PLAN6" "$ALG_ROOT/other/kmeans_plan_6.npy"',
        'cd "$ALG_ROOT"',
        'export PYTHONUNBUFFERED=1',
        'export PYTHONFAULTHANDLER=1',
        'export PYTHONPATH="$OPENLANE_DEPS:$OPENLANE_ROOT:$MMLAB_ROOT/mmcv-1.7.2:$MMLAB_ROOT/mmdetection3d-1.0.0rc6:$ALG_ROOT:$ALG_ROOT/OpenLane-V2:${PYTHONPATH:-}"',
        'export TOKENIZERS_PARALLELISM=false',
        'export _CHECK_PEFT="${_CHECK_PEFT:-0}"',
        'export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"',
        'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"',
        'export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"',
        'export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"',
        'export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"',
        _torch_ppu_probe(env_python='"$ENV/bin/python"', label="onedrive"),
        _patch_mmcv_checkpoint_state_dict_precedence("onedrive"),
        _patch_mmdet3d_numpy_bool_alias(),
        _patch_onedrive_train_tokenizer_save(),
        _patch_onedrive_qwen_flash_attention_import(),
        _patch_onedrive_config(),
        '"$ENV/bin/python" - <<\'PY\'',
        "import importlib",
        "import os",
        "import pickle",
        "from pathlib import Path",
        "from mmcv import Config",
        "from mmdet.datasets import build_dataset",
        "",
        "cfg = Config.fromfile(os.environ['PATCHED_CFG'])",
        "if cfg.get('custom_imports', None):",
        "    from mmcv.utils import import_modules_from_strings",
        "    import_modules_from_strings(**cfg['custom_imports'])",
        "if getattr(cfg, 'plugin', False):",
        "    plugin_dir = cfg.get('plugin_dir', 'projects/mmdet3d_plugin')",
        "    importlib.import_module('.'.join(os.path.dirname(plugin_dir).split('/')))",
        "print('[onedrive-gate] load_from', cfg.get('load_from', None), flush=True)",
        "expected = {'stage1': None, 'stage2': os.environ['PREV_STAGE1_CKPT'], 'stage3': os.environ['PREV_STAGE2_CKPT'], 'eval': os.environ['EVAL_CKPT']}[os.environ['ONEDRIVE_PHASE']]",
        "if cfg.get('load_from', None) != expected:",
        "    raise SystemExit(f'[onedrive-error] unexpected load_from: {cfg.get(\"load_from\", None)} expected {expected}')",
        "for filename, minimum in [('nuscenes2d_ego_temporal_infos_train.pkl', 28000), ('nuscenes2d_ego_temporal_infos_val.pkl', 5000)]:",
        "    path = Path('data/nuscenes') / filename",
        "    payload = pickle.load(path.open('rb'))",
        "    infos = payload.get('infos', payload) if isinstance(payload, dict) else payload",
        "    print('[onedrive-gate]', filename, 'rows', len(infos), flush=True)",
        "    if len(infos) < minimum:",
        "        raise SystemExit(f'[onedrive-error] {filename} rows too small')",
        "if os.environ['ONEDRIVE_PHASE'] != 'eval':",
        "    ds = build_dataset(cfg.data.train)",
        "    print('[onedrive-gate] dataset', type(ds).__name__, 'len', len(ds), flush=True)",
        "    if len(ds) < 28000:",
        "        raise SystemExit('[onedrive-error] full nuScenes train dataset is too small')",
        "PY",
    ]
    if phase == "eval":
        commands.extend(
            [
                'echo "[onedrive-eval] launching upstream OneDrive open-loop eval run_id=$RUN_ID checkpoint=$EVAL_CKPT"',
                (
                    '"$ENV/bin/python" -m torch.distributed.run '
                    f"--nproc_per_node {shlex.quote(str(worker_gpu))} "
                    "--nnodes \"${MLP_WORKER_NUM:-1}\" "
                    "--node_rank \"${MLP_ROLE_INDEX:-0}\" "
                    "--master_addr \"${MLP_WORKER_0_HOST:-127.0.0.1}\" "
                    "--master_port \"${MLP_WORKER_0_PORT:-29541}\" "
                    "tools/test.py "
                    '"$PATCHED_CFG" "$EVAL_CKPT" '
                    "--launcher pytorch "
                    "--eval bbox "
                    '--out "$WORK_DIR/results.pkl"'
                ),
                '"$ENV/bin/python" evaluation/eval_planning_e2e.py --pred_path "$WORK_DIR/stage3_saved/e2e_results" --base_path "$ALG_ROOT/data/nuscenes" --anno_path nuscenes2d_ego_temporal_infos_val.pkl',
                'echo "[onedrive-done] evaluation finished; results=$WORK_DIR/results.pkl"',
            ]
        )
    else:
        commands.extend(
            [
                'echo "[onedrive-train] launching upstream OneDrive $ONEDRIVE_PHASE full nuScenes training run_id=$RUN_ID"',
                (
                    '"$ENV/bin/python" -m torch.distributed.run '
                    f"--nproc_per_node {shlex.quote(str(worker_gpu))} "
                    "--nnodes \"${MLP_WORKER_NUM:-1}\" "
                    "--node_rank \"${MLP_ROLE_INDEX:-0}\" "
                    "--master_addr \"${MLP_WORKER_0_HOST:-127.0.0.1}\" "
                    "--master_port \"${MLP_WORKER_0_PORT:-29540}\" "
                    "tools/train.py "
                    '"$PATCHED_CFG" '
                    '--work-dir "$WORK_DIR" '
                    "--seed 0 "
                    "--launcher pytorch"
                ),
            ]
        )
    return "\n".join(commands)


def _build_sparseoccvla_stage1_command(
    *,
    code_root: str,
    env_path: str,
    mmlab_root: str,
    nuscenes_root: str,
    artifact_root: str,
    output_root: str,
    run_id: str,
    worker_gpu: str,
) -> str:
    config_path = "projects/configs/SparseOccVLA/sparseoccvla_stage1_4d_600q.py"
    cascade_name = "cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth"
    return "\n".join(
        [
            "set -eu",
            "echo \"[sparseoccvla-start] $(date -Iseconds) host=$(hostname)\"",
            f"ROOT={_quote(code_root)}",
            f"ENV={_quote(env_path)}",
            f"MMLAB_ROOT={_quote(mmlab_root)}",
            f"NUSCENES_ROOT={_quote(nuscenes_root)}",
            f"ARTIFACT_ROOT={_quote(artifact_root)}",
            f"OUTPUT_ROOT={_quote(output_root)}",
            f"RUN_ID={_quote(run_id)}",
            'ALG_ROOT="$ROOT/third_party/sparseoccvla"',
            'CFG="$ALG_ROOT/%s"' % config_path,
            'WORK_DIR="$OUTPUT_ROOT/$RUN_ID"',
            'PATCHED_CFG="$ALG_ROOT/projects/configs/${RUN_ID}_starvla_dwc.py"',
            'PATCHED_CFG_EVIDENCE="$WORK_DIR/sparseoccvla_stage1_starvla_dwc.py"',
            f'CASCADE_CKPT="$ARTIFACT_ROOT/ckpts/{cascade_name}"',
            'DATA_INFO_ROOT="$ARTIFACT_ROOT/data_infos"',
            'ADMLP_ROOT="${STARVLA_SPARSEOCCVLA_ADMLP_ROOT:-$ARTIFACT_ROOT/admlp}"',
            'INTERNVL_CODE_ROOT="$ALG_ROOT/projects/mmdet3d_plugin/models/internvl_chat"',
            f"export STARVLA_SPARSEOCCVLA_NUM_GPUS={shlex.quote(str(worker_gpu))}",
            "export ROOT ENV MMLAB_ROOT NUSCENES_ROOT ARTIFACT_ROOT OUTPUT_ROOT ALG_ROOT WORK_DIR",
            "export RUN_ID PATCHED_CFG PATCHED_CFG_EVIDENCE CASCADE_CKPT DATA_INFO_ROOT ADMLP_ROOT INTERNVL_CODE_ROOT",
            "check_file() { if [ ! -s \"$1\" ]; then echo \"[sparseoccvla-error] missing file: $1\" >&2; exit 10; fi; echo \"[sparseoccvla-check] file ok: $1\"; }",
            "check_dir() { if [ ! -d \"$1\" ]; then echo \"[sparseoccvla-error] missing dir: $1\" >&2; exit 11; fi; echo \"[sparseoccvla-check] dir ok: $1\"; }",
            "check_absent() { if [ -e \"$1\" ]; then echo \"[sparseoccvla-error] forbidden upstream final checkpoint present: $1\" >&2; exit 12; fi; }",
            'check_dir "$ALG_ROOT"',
            'check_file "$ENV/bin/python"',
            'check_file "$CFG"',
            'check_dir "$MMLAB_ROOT/mmcv-1.7.2"',
            'check_dir "$MMLAB_ROOT/mmdetection3d-1.0.0rc6"',
            'check_dir "$NUSCENES_ROOT/samples"',
            'check_dir "$NUSCENES_ROOT/sweeps"',
            'check_dir "$NUSCENES_ROOT/maps"',
            'check_dir "$NUSCENES_ROOT/v1.0-trainval"',
            'check_dir "$NUSCENES_ROOT/gts"',
            'check_dir "$INTERNVL_CODE_ROOT/internvl"',
            'check_file "$INTERNVL_CODE_ROOT/internvl/train/constants.py"',
            'check_file "$INTERNVL_CODE_ROOT/internvl/model/__init__.py"',
            'check_file "$CASCADE_CKPT"',
            'check_file "$ADMLP_ROOT/stp3_val/data_nuscene.pkl"',
            'check_absent "$ARTIFACT_ROOT/ckpts/stage1_4d_600q.pth"',
            'check_absent "$ARTIFACT_ROOT/ckpts/stage3_4d_600q_forecasting.pth"',
            'check_absent "$ALG_ROOT/ckpts/stage1_4d_600q.pth"',
            'check_absent "$ALG_ROOT/ckpts/stage3_4d_600q_forecasting.pth"',
            'mkdir -p "$WORK_DIR" "$ALG_ROOT/data/nuscenes" "$ALG_ROOT/ckpts" "$ROOT/third_party"',
            'ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ROOT/third_party/mmdetection3d"',
            'ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ROOT/third_party/mmcv"',
            'ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ROOT/mmdetection3d"',
            'ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ROOT/mmcv"',
            'ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ALG_ROOT/mmdetection3d"',
            'ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ALG_ROOT/mmcv"',
            'for name in maps samples sweeps v1.0-trainval can_bus gts; do if [ -e "$NUSCENES_ROOT/$name" ]; then ln -sfn "$NUSCENES_ROOT/$name" "$ALG_ROOT/data/nuscenes/$name"; fi; done',
            'ln -sfn "$CASCADE_CKPT" "$ALG_ROOT/ckpts/%s"' % cascade_name,
            'rm -rf "$ALG_ROOT/admlp"',
            'ln -sfn "$ADMLP_ROOT" "$ALG_ROOT/admlp"',
            'if [ -s "$DATA_INFO_ROOT/nuscenes2d_ego_temporal_infos_train.pkl" ]; then ln -sfn "$DATA_INFO_ROOT/nuscenes2d_ego_temporal_infos_train.pkl" "$ALG_ROOT/data/nuscenes/nuscenes2d_ego_temporal_infos_train.pkl"; fi',
            'if [ -s "$DATA_INFO_ROOT/nuscenes2d_ego_temporal_infos_val.pkl" ]; then ln -sfn "$DATA_INFO_ROOT/nuscenes2d_ego_temporal_infos_val.pkl" "$ALG_ROOT/data/nuscenes/nuscenes2d_ego_temporal_infos_val.pkl"; fi',
            'cd "$ALG_ROOT"',
            'export PYTHONUNBUFFERED=1',
            'export PYTHONFAULTHANDLER=1',
            'export PYTHONPATH="$INTERNVL_CODE_ROOT:$MMLAB_ROOT/mmcv-1.7.2:$MMLAB_ROOT/mmdetection3d-1.0.0rc6:$ALG_ROOT:${PYTHONPATH:-}"',
            'export TOKENIZERS_PARALLELISM=false',
            'export _CHECK_PEFT="${_CHECK_PEFT:-0}"',
            'export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"',
            'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"',
            'export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"',
            'export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"',
            'export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"',
            _torch_ppu_probe(env_python='"$ENV/bin/python"', label="sparseoccvla"),
            _patch_mmcv_checkpoint_state_dict_precedence("sparseoccvla"),
            _patch_sparseoccvla_lazy_decord_import(),
            _patch_sparseoccvla_config(),
            'if [ ! -s "$ALG_ROOT/data/nuscenes/nuscenes2d_ego_temporal_infos_train.pkl" ] || [ ! -s "$ALG_ROOT/data/nuscenes/nuscenes2d_ego_temporal_infos_val.pkl" ]; then '
            'echo "[sparseoccvla-data] generating nuscenes2d ego temporal infos from raw nuScenes"; '
            '"$ENV/bin/python" tools/create_data_nusc.py --root-path "$ALG_ROOT/data/nuscenes" --version v1.0 --max-sweeps 10 --extra-tag nuscenes2d_ego; '
            'fi',
            _patch_sparseoccvla_info_scene_names("sparseoccvla"),
            '"$ENV/bin/python" - <<\'PY\'',
            "import importlib",
            "import os",
            "import pickle",
            "from pathlib import Path",
            "from mmcv import Config",
            "from mmdet3d.datasets import build_dataset",
            "from mmdet3d.models import build_model",
            "",
            "for name in ['nuscenes', 'PIL', 'torchvision']:",
            "    importlib.import_module(name)",
            "admlp_path = Path('admlp/stp3_val/data_nuscene.pkl')",
            "if not admlp_path.is_file() or admlp_path.stat().st_size <= 0:",
            "    raise SystemExit(f'[sparseoccvla-error] missing SparseWorld ADMLP artifact: {admlp_path}')",
            "print('[sparseoccvla-gate] admlp data_nuscene bytes', admlp_path.stat().st_size, flush=True)",
            "for filename, minimum in [('nuscenes2d_ego_temporal_infos_train.pkl', 28000), ('nuscenes2d_ego_temporal_infos_val.pkl', 5000)]:",
            "    path = Path('data/nuscenes') / filename",
            "    if not path.is_file() or path.stat().st_size <= 0:",
            "        raise SystemExit(f'[sparseoccvla-error] missing generated info file: {path}')",
            "    payload = pickle.load(path.open('rb'))",
            "    infos = payload.get('infos', payload) if isinstance(payload, dict) else payload",
            "    print('[sparseoccvla-gate]', filename, 'rows', len(infos), flush=True)",
            "    if len(infos) < minimum:",
            "        raise SystemExit(f'[sparseoccvla-error] {filename} rows too small')",
            "cfg = Config.fromfile(os.environ['PATCHED_CFG'])",
            "if cfg.get('custom_imports', None):",
            "    from mmcv.utils import import_modules_from_strings",
            "    import_modules_from_strings(**cfg['custom_imports'])",
            "if getattr(cfg, 'plugin', False):",
            "    importlib.import_module('.'.join(os.path.dirname(cfg.plugin_dir).split('/')))",
            "print('[sparseoccvla-gate] load_from', cfg.get('load_from', None), flush=True)",
            "if cfg.get('load_from', None) != 'ckpts/%s':" % cascade_name,
            "    raise SystemExit('[sparseoccvla-error] unexpected load_from value')",
            "ds = build_dataset(cfg.data.train)",
            "print('[sparseoccvla-gate] dataset', type(ds).__name__, 'len', len(ds), flush=True)",
            "if len(ds) < 28000:",
            "    raise SystemExit('[sparseoccvla-error] full nuScenes train dataset is too small')",
            "model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))",
            "params = sum(p.numel() for p in model.parameters())",
            "trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)",
            "print('[sparseoccvla-gate] model', type(model).__name__, 'params', params, 'trainable', trainable, flush=True)",
            "PY",
            'echo "[sparseoccvla-train] launching upstream SparseOccVLA Stage1 full nuScenes/Occ3D training run_id=$RUN_ID"',
            (
                '"$ENV/bin/python" -m torch.distributed.run '
                f"--nproc_per_node {shlex.quote(str(worker_gpu))} "
                "--nnodes \"${MLP_WORKER_NUM:-1}\" "
                "--node_rank \"${MLP_ROLE_INDEX:-0}\" "
                "--master_addr \"${MLP_WORKER_0_HOST:-127.0.0.1}\" "
                "--master_port \"${MLP_WORKER_0_PORT:-29521}\" "
                "tools/train.py "
                '"$PATCHED_CFG" '
                '--work-dir "$WORK_DIR" '
                "--seed 0 "
                "--launcher pytorch"
            ),
        ]
    )


def _build_sparseoccvla_stage3_command(
    *,
    code_root: str,
    env_path: str,
    mmlab_root: str,
    nuscenes_root: str,
    artifact_root: str,
    output_root: str,
    run_id: str,
    worker_gpu: str,
) -> str:
    config_path = "projects/configs/SparseOccVLA/sparseoccvla_stage3_4d_600q_forecasting.py"
    default_stage1_run = "sparseoccvla_stage1_nuscenes_upstream_r1"
    return "\n".join(
        [
            "set -eu",
            "echo \"[sparseoccvla-stage3-start] $(date -Iseconds) host=$(hostname)\"",
            f"ROOT={_quote(code_root)}",
            f"ENV={_quote(env_path)}",
            f"MMLAB_ROOT={_quote(mmlab_root)}",
            f"NUSCENES_ROOT={_quote(nuscenes_root)}",
            f"ARTIFACT_ROOT={_quote(artifact_root)}",
            f"OUTPUT_ROOT={_quote(output_root)}",
            f"RUN_ID={_quote(run_id)}",
            'ALG_ROOT="$ROOT/third_party/sparseoccvla"',
            'CFG="$ALG_ROOT/%s"' % config_path,
            'WORK_DIR="$OUTPUT_ROOT/$RUN_ID"',
            'PATCHED_CFG="$ALG_ROOT/projects/configs/${RUN_ID}_starvla_dwc.py"',
            'PATCHED_CFG_EVIDENCE="$WORK_DIR/sparseoccvla_stage3_starvla_dwc.py"',
            f'STAGE1_CKPT="${{STARVLA_SPARSEOCCVLA_STAGE1_CKPT:-$OUTPUT_ROOT/{default_stage1_run}/latest.pth}}"',
            'INTERNVL_ROOT="${STARVLA_SPARSEOCCVLA_INTERNVL_ROOT:-$ARTIFACT_ROOT/ckpts/InternVL2-2B}"',
            'INTERNVL_CODE_ROOT="$ALG_ROOT/projects/mmdet3d_plugin/models/internvl_chat"',
            'TEXT_ASSET_ROOT="${STARVLA_SPARSEOCCVLA_TEXT_ASSET_ROOT:-$ARTIFACT_ROOT/data/nuscenes}"',
            'DATA_INFO_ROOT="$ARTIFACT_ROOT/data_infos"',
            'ADMLP_ROOT="${STARVLA_SPARSEOCCVLA_ADMLP_ROOT:-$ARTIFACT_ROOT/admlp}"',
            f"export STARVLA_SPARSEOCCVLA_NUM_GPUS={shlex.quote(str(worker_gpu))}",
            "export ROOT ENV MMLAB_ROOT NUSCENES_ROOT ARTIFACT_ROOT OUTPUT_ROOT ALG_ROOT WORK_DIR",
            "export RUN_ID PATCHED_CFG PATCHED_CFG_EVIDENCE STAGE1_CKPT INTERNVL_ROOT INTERNVL_CODE_ROOT TEXT_ASSET_ROOT DATA_INFO_ROOT ADMLP_ROOT",
            "check_file() { if [ ! -s \"$1\" ]; then echo \"[sparseoccvla-stage3-error] missing file: $1\" >&2; exit 10; fi; echo \"[sparseoccvla-stage3-check] file ok: $1\"; }",
            "check_dir() { if [ ! -d \"$1\" ]; then echo \"[sparseoccvla-stage3-error] missing dir: $1\" >&2; exit 11; fi; echo \"[sparseoccvla-stage3-check] dir ok: $1\"; }",
            "check_absent() { if [ -e \"$1\" ]; then echo \"[sparseoccvla-stage3-error] forbidden upstream final checkpoint present: $1\" >&2; exit 12; fi; }",
            "check_json_dir() { check_dir \"$1\"; count=$(find \"$1\" -maxdepth 1 -type f -name '*.json' | head -n 1 | wc -l | tr -d ' '); if [ \"$count\" = \"0\" ]; then echo \"[sparseoccvla-stage3-error] no json text assets in: $1\" >&2; exit 13; fi; echo \"[sparseoccvla-stage3-check] json assets ok: $1\"; }",
            'check_dir "$ALG_ROOT"',
            'check_file "$ENV/bin/python"',
            'check_file "$CFG"',
            'check_dir "$MMLAB_ROOT/mmcv-1.7.2"',
            'check_dir "$MMLAB_ROOT/mmdetection3d-1.0.0rc6"',
            'check_dir "$NUSCENES_ROOT/samples"',
            'check_dir "$NUSCENES_ROOT/sweeps"',
            'check_dir "$NUSCENES_ROOT/maps"',
            'check_dir "$NUSCENES_ROOT/v1.0-trainval"',
            'check_dir "$NUSCENES_ROOT/gts"',
            'check_file "$STAGE1_CKPT"',
            'check_dir "$INTERNVL_ROOT"',
            'check_file "$INTERNVL_ROOT/config.json"',
            'check_file "$INTERNVL_ROOT/tokenizer_config.json"',
            'if [ ! -s "$INTERNVL_ROOT/model.safetensors" ] && [ ! -s "$INTERNVL_ROOT/pytorch_model.bin.index.json" ] && [ ! -s "$INTERNVL_ROOT/model.safetensors.index.json" ]; then echo "[sparseoccvla-stage3-error] missing InternVL2-2B model weights" >&2; exit 14; fi',
            'check_dir "$INTERNVL_CODE_ROOT/internvl"',
            'check_file "$INTERNVL_CODE_ROOT/internvl/train/constants.py"',
            'check_file "$INTERNVL_CODE_ROOT/internvl/train/dataset.py"',
            'check_json_dir "$TEXT_ASSET_ROOT/desc/train"',
            'check_json_dir "$TEXT_ASSET_ROOT/conv/train"',
            'check_json_dir "$TEXT_ASSET_ROOT/keywords/train"',
            'if [ -d "$TEXT_ASSET_ROOT/proxy/train" ]; then check_json_dir "$TEXT_ASSET_ROOT/proxy/train"; elif [ -d "$TEXT_ASSET_ROOT/vqa/train" ]; then check_json_dir "$TEXT_ASSET_ROOT/vqa/train"; else echo "[sparseoccvla-stage3-error] missing proxy/train or vqa/train text assets" >&2; exit 15; fi',
            'check_file "$ADMLP_ROOT/stp3_val/data_nuscene.pkl"',
            'check_absent "$ARTIFACT_ROOT/ckpts/stage1_4d_600q.pth"',
            'check_absent "$ARTIFACT_ROOT/ckpts/stage3_4d_600q_forecasting.pth"',
            'check_absent "$ALG_ROOT/ckpts/stage1_4d_600q.pth"',
            'check_absent "$ALG_ROOT/ckpts/stage3_4d_600q_forecasting.pth"',
            'mkdir -p "$WORK_DIR" "$ALG_ROOT/data/nuscenes" "$ALG_ROOT/ckpts" "$ROOT/third_party"',
            'ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ROOT/third_party/mmdetection3d"',
            'ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ROOT/third_party/mmcv"',
            'ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ROOT/mmdetection3d"',
            'ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ROOT/mmcv"',
            'ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ALG_ROOT/mmdetection3d"',
            'ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ALG_ROOT/mmcv"',
            'ln -sfn "$INTERNVL_CODE_ROOT/internvl" "$ALG_ROOT/internvl"',
            'ln -sfn "$INTERNVL_ROOT" "$ALG_ROOT/ckpts/InternVL2-2B"',
            'rm -rf "$ALG_ROOT/admlp"',
            'ln -sfn "$ADMLP_ROOT" "$ALG_ROOT/admlp"',
            'for name in maps samples sweeps v1.0-trainval can_bus gts; do if [ -e "$NUSCENES_ROOT/$name" ]; then ln -sfn "$NUSCENES_ROOT/$name" "$ALG_ROOT/data/nuscenes/$name"; fi; done',
            'mkdir -p "$ALG_ROOT/data/nuscenes/proxy" "$ALG_ROOT/data/nuscenes/desc" "$ALG_ROOT/data/nuscenes/conv" "$ALG_ROOT/data/nuscenes/keywords"',
            'if [ -d "$TEXT_ASSET_ROOT/proxy/train" ]; then ln -sfn "$TEXT_ASSET_ROOT/proxy/train" "$ALG_ROOT/data/nuscenes/proxy/train"; else ln -sfn "$TEXT_ASSET_ROOT/vqa/train" "$ALG_ROOT/data/nuscenes/proxy/train"; fi',
            'ln -sfn "$TEXT_ASSET_ROOT/desc/train" "$ALG_ROOT/data/nuscenes/desc/train"',
            'ln -sfn "$TEXT_ASSET_ROOT/conv/train" "$ALG_ROOT/data/nuscenes/conv/train"',
            'ln -sfn "$TEXT_ASSET_ROOT/keywords/train" "$ALG_ROOT/data/nuscenes/keywords/train"',
            'if [ -s "$DATA_INFO_ROOT/nuscenes2d_ego_temporal_infos_train.pkl" ]; then ln -sfn "$DATA_INFO_ROOT/nuscenes2d_ego_temporal_infos_train.pkl" "$ALG_ROOT/data/nuscenes/nuscenes2d_ego_temporal_infos_train.pkl"; fi',
            'if [ -s "$DATA_INFO_ROOT/nuscenes2d_ego_temporal_infos_val.pkl" ]; then ln -sfn "$DATA_INFO_ROOT/nuscenes2d_ego_temporal_infos_val.pkl" "$ALG_ROOT/data/nuscenes/nuscenes2d_ego_temporal_infos_val.pkl"; fi',
            'cd "$ALG_ROOT"',
            'export PYTHONUNBUFFERED=1',
            'export PYTHONFAULTHANDLER=1',
            'export PYTHONPATH="$INTERNVL_CODE_ROOT:$MMLAB_ROOT/mmcv-1.7.2:$MMLAB_ROOT/mmdetection3d-1.0.0rc6:$ALG_ROOT:${PYTHONPATH:-}"',
            'export TOKENIZERS_PARALLELISM=false',
            'export _CHECK_PEFT="${_CHECK_PEFT:-0}"',
            'export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"',
            'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"',
            'export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"',
            'export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"',
            'export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"',
            _torch_ppu_probe(env_python='"$ENV/bin/python"', label="sparseoccvla-stage3"),
            _patch_mmcv_checkpoint_state_dict_precedence("sparseoccvla-stage3"),
            _patch_sparseoccvla_internvl_config(),
            _patch_sparseoccvla_internlm2_generation_mixin(),
            _patch_sparseoccvla_stage3_config(),
            'if [ ! -s "$ALG_ROOT/data/nuscenes/nuscenes2d_ego_temporal_infos_train.pkl" ] || [ ! -s "$ALG_ROOT/data/nuscenes/nuscenes2d_ego_temporal_infos_val.pkl" ]; then '
            'echo "[sparseoccvla-stage3-data] generating nuscenes2d ego temporal infos from raw nuScenes"; '
            '"$ENV/bin/python" tools/create_data_nusc.py --root-path "$ALG_ROOT/data/nuscenes" --version v1.0 --max-sweeps 10 --extra-tag nuscenes2d_ego; '
            'fi',
            _patch_sparseoccvla_info_scene_names("sparseoccvla-stage3"),
            '"$ENV/bin/python" - <<\'PY\'',
            "import importlib",
            "import os",
            "import pickle",
            "from pathlib import Path",
            "from mmcv import Config",
            "from mmdet3d.datasets import build_dataset",
            "",
            "for name in ['nuscenes', 'PIL', 'torchvision', 'transformers']:",
            "    importlib.import_module(name)",
            "admlp_path = Path('admlp/stp3_val/data_nuscene.pkl')",
            "if not admlp_path.is_file() or admlp_path.stat().st_size <= 0:",
            "    raise SystemExit(f'[sparseoccvla-stage3-error] missing SparseWorld ADMLP artifact: {admlp_path}')",
            "print('[sparseoccvla-stage3-gate] admlp data_nuscene bytes', admlp_path.stat().st_size, flush=True)",
            "for filename, minimum in [('nuscenes2d_ego_temporal_infos_train.pkl', 28000), ('nuscenes2d_ego_temporal_infos_val.pkl', 5000)]:",
            "    path = Path('data/nuscenes') / filename",
            "    if not path.is_file() or path.stat().st_size <= 0:",
            "        raise SystemExit(f'[sparseoccvla-stage3-error] missing generated info file: {path}')",
            "    payload = pickle.load(path.open('rb'))",
            "    infos = payload.get('infos', payload) if isinstance(payload, dict) else payload",
            "    print('[sparseoccvla-stage3-gate]', filename, 'rows', len(infos), flush=True)",
            "    if len(infos) < minimum:",
            "        raise SystemExit(f'[sparseoccvla-stage3-error] {filename} rows too small')",
            "cfg = Config.fromfile(os.environ['PATCHED_CFG'])",
            "if cfg.get('custom_imports', None):",
            "    from mmcv.utils import import_modules_from_strings",
            "    import_modules_from_strings(**cfg['custom_imports'])",
            "if getattr(cfg, 'plugin', False):",
            "    importlib.import_module('.'.join(os.path.dirname(cfg.plugin_dir).split('/')))",
            "print('[sparseoccvla-stage3-gate] load_from', cfg.get('load_from', None), flush=True)",
            "if cfg.get('load_from', None) != os.environ['STAGE1_CKPT']:",
            "    raise SystemExit('[sparseoccvla-stage3-error] unexpected load_from value')",
            "if cfg.get('model', {}).get('tokenizer') != os.environ['INTERNVL_ROOT']:",
            "    raise SystemExit('[sparseoccvla-stage3-error] unexpected InternVL tokenizer path')",
            "ds = build_dataset(cfg.data.train)",
            "print('[sparseoccvla-stage3-gate] dataset', type(ds).__name__, 'len', len(ds), flush=True)",
            "if len(ds) < 28000:",
            "    raise SystemExit('[sparseoccvla-stage3-error] full nuScenes train dataset is too small')",
            "PY",
            'echo "[sparseoccvla-stage3-train] launching upstream SparseOccVLA Stage3 full nuScenes/Occ3D training run_id=$RUN_ID"',
            (
                '"$ENV/bin/python" -m torch.distributed.run '
                f"--nproc_per_node {shlex.quote(str(worker_gpu))} "
                "--nnodes \"${MLP_WORKER_NUM:-1}\" "
                "--node_rank \"${MLP_ROLE_INDEX:-0}\" "
                "--master_addr \"${MLP_WORKER_0_HOST:-127.0.0.1}\" "
                "--master_port \"${MLP_WORKER_0_PORT:-29531}\" "
                "tools/train.py "
                '"$PATCHED_CFG" '
                '--work-dir "$WORK_DIR" '
                "--seed 0 "
                "--launcher pytorch"
            ),
        ]
    )


def _build_sparseoccvla_eval_command(
    *,
    code_root: str,
    env_path: str,
    mmlab_root: str,
    nuscenes_root: str,
    artifact_root: str,
    output_root: str,
    run_id: str,
    worker_gpu: str,
    checkpoint_path: str,
    text_asset_root: str,
) -> str:
    """Build the upstream SparseOccVLA eval-only command from the Stage3 gate."""

    command = _build_sparseoccvla_stage3_command(
        code_root=code_root,
        env_path=env_path,
        mmlab_root=mmlab_root,
        nuscenes_root=nuscenes_root,
        artifact_root=artifact_root,
        output_root=output_root,
        run_id=run_id,
        worker_gpu=worker_gpu,
    )
    default_checkpoint = (
        _shell_parameter_default(checkpoint_path)
        if checkpoint_path
        else "$OUTPUT_ROOT/sparseoccvla_stage3_nuscenes_upstream_r1/latest.pth"
    )
    default_text_root = (
        _shell_parameter_default(text_asset_root) if text_asset_root else "$ARTIFACT_ROOT/data/nuscenes"
    )
    command = command.replace(
        'TEXT_ASSET_ROOT="${STARVLA_SPARSEOCCVLA_TEXT_ASSET_ROOT:-$ARTIFACT_ROOT/data/nuscenes}"',
        f'TEXT_ASSET_ROOT="${{STARVLA_SPARSEOCCVLA_TEXT_ASSET_ROOT:-{default_text_root}}}"',
        1,
    )
    command = command.replace(
        f'STAGE1_CKPT="${{STARVLA_SPARSEOCCVLA_STAGE1_CKPT:-$OUTPUT_ROOT/sparseoccvla_stage1_nuscenes_upstream_r1/latest.pth}}"',
        (
            'STAGE1_CKPT="${STARVLA_SPARSEOCCVLA_STAGE1_CKPT:-'
            '$OUTPUT_ROOT/sparseoccvla_stage1_nuscenes_upstream_r1/latest.pth}"\n'
            f'EVAL_CKPT="${{STARVLA_SPARSEOCCVLA_EVAL_CKPT:-{default_checkpoint}}}"'
        ),
        1,
    )
    command = command.replace(
        "export RUN_ID PATCHED_CFG PATCHED_CFG_EVIDENCE STAGE1_CKPT INTERNVL_ROOT INTERNVL_CODE_ROOT TEXT_ASSET_ROOT DATA_INFO_ROOT ADMLP_ROOT",
        "export RUN_ID PATCHED_CFG PATCHED_CFG_EVIDENCE STAGE1_CKPT EVAL_CKPT INTERNVL_ROOT INTERNVL_CODE_ROOT TEXT_ASSET_ROOT DATA_INFO_ROOT ADMLP_ROOT",
        1,
    )
    command = command.replace(
        'check_file "$STAGE1_CKPT"',
        'check_file "$STAGE1_CKPT"\ncheck_file "$EVAL_CKPT"',
        1,
    )
    command = command.replace(
        'if [ -d "$TEXT_ASSET_ROOT/proxy/train" ]; then check_json_dir "$TEXT_ASSET_ROOT/proxy/train"; elif [ -d "$TEXT_ASSET_ROOT/vqa/train" ]; then check_json_dir "$TEXT_ASSET_ROOT/vqa/train"; else echo "[sparseoccvla-stage3-error] missing proxy/train or vqa/train text assets" >&2; exit 15; fi',
        (
            'if [ -d "$TEXT_ASSET_ROOT/proxy/train" ]; then check_json_dir "$TEXT_ASSET_ROOT/proxy/train"; elif [ -d "$TEXT_ASSET_ROOT/vqa/train" ]; then check_json_dir "$TEXT_ASSET_ROOT/vqa/train"; else echo "[sparseoccvla-stage3-error] missing proxy/train or vqa/train text assets" >&2; exit 15; fi\n'
            'check_json_dir "$TEXT_ASSET_ROOT/desc/val"\n'
            'check_json_dir "$TEXT_ASSET_ROOT/conv/val"'
        ),
        1,
    )
    command = command.replace(
        'ln -sfn "$TEXT_ASSET_ROOT/conv/train" "$ALG_ROOT/data/nuscenes/conv/train"\n'
        'ln -sfn "$TEXT_ASSET_ROOT/keywords/train" "$ALG_ROOT/data/nuscenes/keywords/train"',
        'ln -sfn "$TEXT_ASSET_ROOT/conv/train" "$ALG_ROOT/data/nuscenes/conv/train"\n'
        'ln -sfn "$TEXT_ASSET_ROOT/keywords/train" "$ALG_ROOT/data/nuscenes/keywords/train"\n'
        'ln -sfn "$TEXT_ASSET_ROOT/desc/val" "$ALG_ROOT/data/nuscenes/desc/val"\n'
        'ln -sfn "$TEXT_ASSET_ROOT/conv/val" "$ALG_ROOT/data/nuscenes/conv/val"',
        1,
    )
    command = command.replace(
        _patch_sparseoccvla_stage3_config(),
        (
            _patch_sparseoccvla_stage3_config()
            + "\n"
            + _patch_sparseoccvla_test_debug_arg()
            + "\n"
            + _patch_sparseoccvla_eval_map_api_compat()
        ),
        1,
    )
    train_marker = '\necho "[sparseoccvla-stage3-train] launching upstream SparseOccVLA Stage3 full nuScenes/Occ3D training run_id=$RUN_ID"\n'
    if train_marker not in command:
        raise ValueError("SparseOccVLA Stage3 train marker not found while building eval command")
    command = command.split(train_marker, 1)[0]
    eval_commands = [
        'EVAL_SAVE_PATH="$WORK_DIR/results_planning/"',
        'mkdir -p "$EVAL_SAVE_PATH"',
        'rm -rf "$EVAL_SAVE_PATH" "$WORK_DIR/tmpdist"',
        'echo "[sparseoccvla-eval] launching upstream SparseOccVLA planning inference run_id=$RUN_ID checkpoint=$EVAL_CKPT"',
        (
            '"$ENV/bin/python" -m torch.distributed.run '
            f"--nproc_per_node {shlex.quote(str(worker_gpu))} "
            "--nnodes \"${MLP_WORKER_NUM:-1}\" "
            "--node_rank \"${MLP_ROLE_INDEX:-0}\" "
            "--master_addr \"${MLP_WORKER_0_HOST:-127.0.0.1}\" "
            "--master_port \"${MLP_WORKER_0_PORT:-29532}\" "
            "tools/test.py "
            '"$PATCHED_CFG" "$EVAL_CKPT" '
            "--launcher pytorch "
            '--save_path "$EVAL_SAVE_PATH" '
            '--tmpdir "$WORK_DIR/tmpdist"'
        ),
        'SPARSE_PRED_SUMMARY="$WORK_DIR/sparseoccvla_prediction_summary.json"',
        "export EVAL_SAVE_PATH SPARSE_PRED_SUMMARY",
        '"$ENV/bin/python" - <<\'PY\'',
        "import json",
        "import os",
        "import pickle",
        "import re",
        "from pathlib import Path",
        "",
        "anno_path = Path('data/nuscenes/nuscenes2d_ego_temporal_infos_val.pkl')",
        "pred_dir = Path(os.environ['EVAL_SAVE_PATH'])",
        "summary_path = Path(os.environ['SPARSE_PRED_SUMMARY'])",
        "payload = pickle.load(anno_path.open('rb'))",
        "infos = payload.get('infos', payload) if isinstance(payload, dict) else payload",
        "tokens = [row['token'] for row in infos]",
        "token_files = [pred_dir / token for token in tokens]",
        "existing = [path for path in token_files if path.is_file() and path.stat().st_size > 0]",
        "valid_plan_files = 0",
        "examples = []",
        "plan_pattern = re.compile(r'\\[PT, \\((\\+?[\\d\\.-]+, \\+?[\\d\\.-]+)\\)')",
        "for path in existing:",
        "    text = path.read_text(encoding='utf-8', errors='ignore')",
        "    if plan_pattern.search(text):",
        "        valid_plan_files += 1",
        "        if len(examples) < 3:",
        "            start = max(text.find('[PT') - 80, 0)",
        "            examples.append(text[start:start + 320])",
        "summary = {",
        "    'pred_dir': str(pred_dir),",
        "    'annotation_count': len(tokens),",
        "    'existing_token_files': len(existing),",
        "    'valid_plan_files': valid_plan_files,",
        "    'examples': examples,",
        "}",
        "summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\\n', encoding='utf-8')",
        "print('[sparseoccvla-eval-gate] prediction_summary', json.dumps(summary, sort_keys=True), flush=True)",
        "if len(existing) < 5000:",
        "    raise SystemExit('[sparseoccvla-eval-error] too few token-matched prediction files')",
        "if valid_plan_files < 5000:",
        "    raise SystemExit('[sparseoccvla-eval-error] too few parseable [PT] planning predictions')",
        "PY",
        'echo "[sparseoccvla-eval] computing upstream planning L2 metrics"',
        (
            '"$ENV/bin/python" evaluation/eval_planning.py '
            '--base_path "$ALG_ROOT/data/nuscenes" '
            "--anno_path nuscenes2d_ego_temporal_infos_val.pkl "
            '--pred_path "$EVAL_SAVE_PATH" '
            "--num_threads 8 "
            '> "$WORK_DIR/sparseoccvla_planning_eval.txt"'
        ),
        'cat "$WORK_DIR/sparseoccvla_planning_eval.txt"',
        'check_file "$WORK_DIR/sparseoccvla_planning_eval.txt"',
        'echo "[sparseoccvla-done] evaluation finished; metrics=$WORK_DIR/sparseoccvla_planning_eval.txt"',
    ]
    return command + "\n" + "\n".join(eval_commands)


def _patch_sparseoccvla_internvl_config() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('projects/mmdet3d_plugin/models/internvl_chat/internvl/model/internvl_chat/configuration_internvl_chat.py')",
            "text = path.read_text(encoding='utf-8')",
            "old = (",
            "    \"        if llm_config is None:\\n\"",
            "    \"            llm_config = {}\\n\"",
            "    \"            logger.info('llm_config is None. Initializing the LlamaConfig config with default values (`LlamaConfig`).')\\n\"",
            "    \"\\n\"",
            "    \"        self.vision_config = InternVisionConfig(**vision_config)\\n\"",
            "    \"        if llm_config['architectures'][0] == 'LlamaForCausalLM':\\n\"",
            ")",
            "new = (",
            "    \"        if llm_config is None:\\n\"",
            "    \"            llm_config = {'architectures': ['LlamaForCausalLM']}\\n\"",
            "    \"            logger.info('llm_config is None. Initializing the LlamaConfig config with default values (`LlamaConfig`).')\\n\"",
            "    \"        elif 'architectures' not in llm_config:\\n\"",
            "    \"            llm_config = dict(llm_config)\\n\"",
            "    \"            llm_config['architectures'] = ['LlamaForCausalLM']\\n\"",
            "    \"\\n\"",
            "    \"        self.vision_config = InternVisionConfig(**vision_config)\\n\"",
            "    \"        if llm_config['architectures'][0] == 'LlamaForCausalLM':\\n\"",
            ")",
            "if 'StarVLA InternVLChatConfig default architecture compatibility' not in text:",
            "    if old not in text:",
            "        raise SystemExit('[sparseoccvla-stage3-error] InternVLChatConfig patch marker not found')",
            "    text = text.replace(old, new, 1)",
            "    text = '# StarVLA InternVLChatConfig default architecture compatibility.\\n' + text",
            "    path.write_text(text, encoding='utf-8')",
            "print('[sparseoccvla-stage3-gate] patched InternVLChatConfig default architecture compatibility', flush=True)",
            "PY",
        ]
    )


def _patch_sparseoccvla_test_debug_arg() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('tools/test.py')",
            "text = path.read_text(encoding='utf-8')",
            "marker = \"parser.add_argument('--debug', action='store_true', help='enable dataset debug mode')\"",
            "if marker not in text:",
            "    old = \"    parser.add_argument('--local_rank', type=int, default=0)\\n\"",
            "    if old not in text:",
            "        raise SystemExit('[sparseoccvla-eval-error] tools/test.py local_rank marker not found')",
            "    text = text.replace(old, \"    \" + marker + \"\\n\" + old, 1)",
            "    path.write_text(text, encoding='utf-8')",
            "print('[sparseoccvla-eval-gate] patched tools/test.py debug arg compatibility', flush=True)",
            "PY",
        ]
    )


def _patch_sparseoccvla_eval_map_api_compat() -> str:
    """Patch SparseOccVLA planning eval for modern matplotlib and Shapely 2."""

    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('evaluation/map_api.py')",
            "text = path.read_text(encoding='utf-8')",
            "text = text.replace(",
            "    '        polygons = list(polygons.geoms)\\n'",
            "    '        # StarVLA SparseOccVLA Shapely2 polygon geoms compatibility.\\n',",
            "    '        # StarVLA SparseOccVLA Shapely2 polygon geoms compatibility.\\n',",
            ")",
            "if 'StarVLA SparseOccVLA matplotlib seaborn style fallback' not in text:",
            "    old = \"plt.style.use('seaborn-whitegrid')\"",
            "    new = (",
            "        '# StarVLA SparseOccVLA matplotlib seaborn style fallback.\\n'",
            "        'try:\\n'",
            "        '    plt.style.use(\"seaborn-whitegrid\")\\n'",
            "        'except OSError:\\n'",
            "        '    plt.style.use(\"seaborn-v0_8-whitegrid\")'",
            "    )",
            "    if old not in text:",
            "        if 'seaborn-v0_8-whitegrid' not in text:",
            "            raise SystemExit('[sparseoccvla-eval-error] matplotlib style marker not found')",
            "        text = '# StarVLA SparseOccVLA matplotlib seaborn style fallback.\\n' + text",
            "    else:",
            "        text = text.replace(old, new, 1)",
            "if 'StarVLA SparseOccVLA Shapely2 polygon geoms compatibility' not in text:",
            "    old = (",
            "        '        exteriors = [int_coords(poly.exterior.coords) for poly in polygons]\\n'",
            "        '        interiors = [int_coords(pi.coords) for poly in polygons for pi in poly.interiors]'",
            "    )",
            "    new = (",
            "        '        # StarVLA SparseOccVLA Shapely2 polygon geoms compatibility.\\n'",
            "        '        polygon_iter = list(polygons.geoms) if hasattr(polygons, \"geoms\") else list(polygons)\\n'",
            "        '        exteriors = [int_coords(poly.exterior.coords) for poly in polygon_iter]\\n'",
            "        '        interiors = [int_coords(pi.coords) for poly in polygon_iter for pi in poly.interiors]'",
            "    )",
            "    if old not in text:",
            "        if 'polygon_iter = list(polygons.geoms)' not in text:",
            "            raise SystemExit('[sparseoccvla-eval-error] polygon mask marker not found')",
            "        text = text.replace('        polygon_iter = list(polygons.geoms)', '        # StarVLA SparseOccVLA Shapely2 polygon geoms compatibility.\\n        polygon_iter = list(polygons.geoms)', 1)",
            "    else:",
            "        text = text.replace(old, new, 1)",
            "if 'StarVLA SparseOccVLA Shapely2 line geoms compatibility' not in text:",
            "    old = \"        if lines.geom_type == 'MultiLineString':\\n            for line in lines:\"",
            "    new = (",
            "        '        # StarVLA SparseOccVLA Shapely2 line geoms compatibility.\\n'",
            "        \"        if lines.geom_type == 'MultiLineString':\\n\"",
            "        '            for line in (lines.geoms if hasattr(lines, \"geoms\") else lines):'",
            "    )",
            "    if old not in text:",
            "        if 'for line in (lines.geoms if hasattr(lines, \"geoms\") else lines):' not in text:",
            "            raise SystemExit('[sparseoccvla-eval-error] line mask marker not found')",
            "        text = text.replace('            for line in (lines.geoms if hasattr(lines, \"geoms\") else lines):', '        # StarVLA SparseOccVLA Shapely2 line geoms compatibility.\\n            for line in (lines.geoms if hasattr(lines, \"geoms\") else lines):', 1)",
            "    else:",
            "        text = text.replace(old, new, 1)",
            "path.write_text(text, encoding='utf-8')",
            "print('[sparseoccvla-eval-gate] patched planning eval Shapely2/matplotlib compatibility', flush=True)",
            "PY",
        ]
    )


def _patch_sparseoccvla_internlm2_generation_mixin() -> str:
    """Patch SparseOccVLA vendored InternLM2 for Transformers >= 4.50 generation."""

    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('projects/mmdet3d_plugin/models/internvl_chat/internvl/model/internlm2/modeling_internlm2.py')",
            "text = path.read_text(encoding='utf-8')",
            "import_marker = 'from transformers.modeling_utils import PreTrainedModel\\n'",
            "import_patch = (",
            "    'from transformers.modeling_utils import PreTrainedModel\\n'",
            "    'try:\\n'",
            "    '    from transformers.generation import GenerationMixin\\n'",
            "    'except Exception:\\n'",
            "    '    from transformers.generation.utils import GenerationMixin\\n'",
            ")",
            "class_marker = 'class InternLM2ForCausalLM(InternLM2PreTrainedModel):'",
            "class_patch = 'class InternLM2ForCausalLM(InternLM2PreTrainedModel, GenerationMixin):'",
            "if 'StarVLA InternLM2 GenerationMixin compatibility' not in text:",
            "    if import_marker not in text:",
            "        raise SystemExit('[sparseoccvla-stage3-error] InternLM2 GenerationMixin import marker not found')",
            "    if class_marker not in text:",
            "        raise SystemExit('[sparseoccvla-stage3-error] InternLM2ForCausalLM class marker not found')",
            "    text = text.replace(import_marker, import_patch, 1)",
            "    text = text.replace(class_marker, class_patch, 1)",
            "    text = '# StarVLA InternLM2 GenerationMixin compatibility.\\n' + text",
            "old_cache = (",
            "    \"        if past_key_values is not None:\\n\"",
            "    \"            past_length = past_key_values[0][0].shape[2]\\n\"",
            "    \"\\n\"",
            "    \"            # Some generation methods already pass only the last input ID\\n\"",
            "    \"            if input_ids.shape[1] > past_length:\\n\"",
            "    \"                remove_prefix_length = past_length\\n\"",
            "    \"            else:\\n\"",
            "    \"                # Default to old behavior: keep only final ID\\n\"",
            "    \"                remove_prefix_length = input_ids.shape[1] - 1\\n\"",
            "    \"\\n\"",
            "    \"            input_ids = input_ids[:, remove_prefix_length:]\\n\"",
            ")",
            "new_cache = (",
            "    \"        if past_key_values is not None:\\n\"",
            "    \"            first_past = None\\n\"",
            "    \"            try:\\n\"",
            "    \"                first_past = past_key_values[0][0]\\n\"",
            "    \"            except Exception:\\n\"",
            "    \"                first_past = None\\n\"",
            "    \"            if first_past is not None:\\n\"",
            "    \"                past_length = first_past.shape[2]\\n\"",
            "    \"\\n\"",
            "    \"                # Some generation methods already pass only the last input ID\\n\"",
            "    \"                if input_ids.shape[1] > past_length:\\n\"",
            "    \"                    remove_prefix_length = past_length\\n\"",
            "    \"                else:\\n\"",
            "    \"                    # Default to old behavior: keep only final ID\\n\"",
            "    \"                    remove_prefix_length = input_ids.shape[1] - 1\\n\"",
            "    \"\\n\"",
            "    \"                input_ids = input_ids[:, remove_prefix_length:]\\n\"",
            ")",
            "if 'first_past = None' not in text:",
            "    if old_cache not in text:",
            "        raise SystemExit('[sparseoccvla-stage3-error] InternLM2 past_key_values marker not found')",
            "    text = text.replace(old_cache, new_cache, 1)",
            "old_prepare_cache_safe = (",
            "    \"        if past_key_values is not None:\\n\"",
            "    \"            first_past = None\\n\"",
            "    \"            try:\\n\"",
            "    \"                first_past = past_key_values[0][0]\\n\"",
            "    \"            except Exception:\\n\"",
            "    \"                first_past = None\\n\"",
            "    \"            if first_past is not None:\\n\"",
            "    \"                past_length = first_past.shape[2]\\n\"",
            "    \"\\n\"",
            "    \"                # Some generation methods already pass only the last input ID\\n\"",
            "    \"                if input_ids.shape[1] > past_length:\\n\"",
            "    \"                    remove_prefix_length = past_length\\n\"",
            "    \"                else:\\n\"",
            "    \"                    # Default to old behavior: keep only final ID\\n\"",
            "    \"                    remove_prefix_length = input_ids.shape[1] - 1\\n\"",
            "    \"\\n\"",
            "    \"                input_ids = input_ids[:, remove_prefix_length:]\\n\"",
            ")",
            "new_prepare_cache_safe = (",
            "    \"        has_past_key_values = False\\n\"",
            "    \"        if past_key_values is not None:\\n\"",
            "    \"            first_past = None\\n\"",
            "    \"            try:\\n\"",
            "    \"                first_past = past_key_values[0][0]\\n\"",
            "    \"            except Exception:\\n\"",
            "    \"                first_past = None\\n\"",
            "    \"            if first_past is not None:\\n\"",
            "    \"                has_past_key_values = True\\n\"",
            "    \"                past_length = first_past.shape[2]\\n\"",
            "    \"\\n\"",
            "    \"                # Some generation methods already pass only the last input ID\\n\"",
            "    \"                if input_ids.shape[1] > past_length:\\n\"",
            "    \"                    remove_prefix_length = past_length\\n\"",
            "    \"                else:\\n\"",
            "    \"                    # Default to old behavior: keep only final ID\\n\"",
            "    \"                    remove_prefix_length = input_ids.shape[1] - 1\\n\"",
            "    \"\\n\"",
            "    \"                input_ids = input_ids[:, remove_prefix_length:]\\n\"",
            "    \"            else:\\n\"",
            "    \"                past_key_values = None\\n\"",
            ")",
            "if 'has_past_key_values = False' not in text:",
            "    if old_prepare_cache_safe not in text:",
            "        raise SystemExit('[sparseoccvla-stage3-error] InternLM2 prepare_inputs cache marker not found')",
            "    text = text.replace(old_prepare_cache_safe, new_prepare_cache_safe, 1)",
            "old_position_ids_gate = \"            if past_key_values:\\n                position_ids = position_ids[:, -input_ids.shape[1]:]\\n\"",
            "new_position_ids_gate = \"            if has_past_key_values:\\n                position_ids = position_ids[:, -input_ids.shape[1]:]\\n\"",
            "if old_position_ids_gate in text:",
            "    text = text.replace(old_position_ids_gate, new_position_ids_gate, 1)",
            "old_inputs_embeds_gate = '        if inputs_embeds is not None and past_key_values is None:\\n'",
            "new_inputs_embeds_gate = '        if inputs_embeds is not None and not has_past_key_values:\\n'",
            "if old_inputs_embeds_gate in text:",
            "    text = text.replace(old_inputs_embeds_gate, new_inputs_embeds_gate, 1)",
            "if 'if inputs_embeds is not None and past_key_values is None' in text:",
            "    raise SystemExit('[sparseoccvla-stage3-error] remaining raw inputs_embeds past_key_values gate')",
            "old_forward_cache = (",
            "    \"        past_key_values_length = 0\\n\"",
            "    \"        if past_key_values is not None:\\n\"",
            "    \"            past_key_values_length = past_key_values[0][0].shape[2]\\n\"",
            ")",
            "new_forward_cache = (",
            "    \"        past_key_values_length = 0\\n\"",
            "    \"        if past_key_values is not None:\\n\"",
            "    \"            first_past = None\\n\"",
            "    \"            try:\\n\"",
            "    \"                first_past = past_key_values[0][0]\\n\"",
            "    \"            except Exception:\\n\"",
            "    \"                first_past = None\\n\"",
            "    \"            if first_past is not None:\\n\"",
            "    \"                past_key_values_length = first_past.shape[2]\\n\"",
            ")",
            "if 'past_key_values_length = first_past.shape[2]' not in text:",
            "    if old_forward_cache not in text:",
            "        raise SystemExit('[sparseoccvla-stage3-error] InternLM2 forward past_key_values marker not found')",
            "    text = text.replace(old_forward_cache, new_forward_cache, 1)",
            "old_attention_cache = (",
            "    \"        kv_seq_len = key_states.shape[-2]\\n\"",
            "    \"        if past_key_value is not None:\\n\"",
            "    \"            kv_seq_len += past_key_value[0].shape[-2]\\n\"",
            ")",
            "new_attention_cache = (",
            "    \"        kv_seq_len = key_states.shape[-2]\\n\"",
            "    \"        cached_key_value = None\\n\"",
            "    \"        if past_key_value is not None:\\n\"",
            "    \"            try:\\n\"",
            "    \"                cached_key_value = past_key_value[0]\\n\"",
            "    \"            except Exception:\\n\"",
            "    \"                cached_key_value = None\\n\"",
            "    \"            if cached_key_value is not None:\\n\"",
            "    \"                kv_seq_len += cached_key_value.shape[-2]\\n\"",
            ")",
            "old_attention_cat = (",
            "    \"        if past_key_value is not None:\\n\"",
            "    \"            # reuse k, v, self_attention\\n\"",
            "    \"            key_states = torch.cat([past_key_value[0], key_states], dim=2)\\n\"",
            "    \"            value_states = torch.cat([past_key_value[1], value_states], dim=2)\\n\"",
            ")",
            "new_attention_cat = (",
            "    \"        if past_key_value is not None:\\n\"",
            "    \"            cached_key_value = None\\n\"",
            "    \"            cached_value_state = None\\n\"",
            "    \"            try:\\n\"",
            "    \"                cached_key_value = past_key_value[0]\\n\"",
            "    \"                cached_value_state = past_key_value[1]\\n\"",
            "    \"            except Exception:\\n\"",
            "    \"                cached_key_value = None\\n\"",
            "    \"                cached_value_state = None\\n\"",
            "    \"            if cached_key_value is not None and cached_value_state is not None:\\n\"",
            "    \"                # reuse k, v, self_attention\\n\"",
            "    \"                key_states = torch.cat([cached_key_value, key_states], dim=2)\\n\"",
            "    \"                value_states = torch.cat([cached_value_state, value_states], dim=2)\\n\"",
            ")",
            "attention_cache_replacements = text.count(old_attention_cache)",
            "attention_cat_replacements = text.count(old_attention_cat)",
            "if attention_cache_replacements != attention_cat_replacements:",
            "    raise SystemExit('[sparseoccvla-stage3-error] InternLM2 attention cache replacement count mismatch')",
            "if attention_cache_replacements > 0:",
            "    text = text.replace(old_attention_cache, new_attention_cache)",
            "    text = text.replace(old_attention_cat, new_attention_cat)",
            "if 'StarVLA InternLM2 attention cache compatibility' not in text:",
            "    if attention_cache_replacements == 0:",
            "        raise SystemExit('[sparseoccvla-stage3-error] InternLM2 attention cache markers not found')",
            "    text = '# StarVLA InternLM2 attention cache compatibility.\\n' + text",
            "if 'kv_seq_len += past_key_value[0].shape[-2]' in text:",
            "    raise SystemExit('[sparseoccvla-stage3-error] remaining raw past_key_value[0].shape attention cache access')",
            "if 'torch.cat([past_key_value[0], key_states], dim=2)' in text:",
            "    raise SystemExit('[sparseoccvla-stage3-error] remaining raw past_key_value[0] attention cache concat')",
            "path.write_text(text, encoding='utf-8')",
            "print('[sparseoccvla-stage3-gate] patched InternLM2 GenerationMixin compatibility', flush=True)",
            "PY",
        ]
    )


def _patch_onedrive_train_tokenizer_save() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('tools/train.py')",
            "text = path.read_text(encoding='utf-8')",
            "old = next((line.strip() for line in text.splitlines() if \"model.tokenizer.save_pretrained(\" in line and \"pretrain_dist_token\" in line), \"\")",
            "new = \"model.tokenizer.save_pretrained(os.environ.get('STARVLA_ONEDRIVE_TOKENIZER_SAVE_DIR', os.path.join(cfg.work_dir, 'pretrain_dist_token')))\"",
            "if 'STARVLA_ONEDRIVE_TOKENIZER_SAVE_DIR' not in text:",
            "    if not old or old not in text:",
            "        raise SystemExit('[onedrive-error] tokenizer save marker not found')",
            "    text = text.replace(old, new, 1)",
            "    path.write_text(text, encoding='utf-8')",
            "print('[onedrive-gate] patched tokenizer save path', flush=True)",
            "PY",
        ]
    )


def _patch_onedrive_qwen_flash_attention_import() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('projects/mmdet3d_plugin/models/utils/petr_transformer.py')",
            "text = path.read_text(encoding='utf-8')",
            "old = 'from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLFlashAttention2, repeat_kv\\n'",
            "new = (",
            "    'try:\\n'",
            "    '    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLFlashAttention2, repeat_kv\\n'",
            "    'except ImportError:\\n'",
            "    '    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv\\n'",
            "    '    Qwen2_5_VLFlashAttention2 = None  # StarVLA Transformers compatibility: symbol is unused here.\\n'",
            ")",
            "if 'StarVLA Transformers compatibility: symbol is unused here' not in text:",
            "    if old not in text:",
            "        raise SystemExit('[onedrive-error] Qwen2_5_VLFlashAttention2 import marker not found')",
            "    text = text.replace(old, new, 1)",
            "    path.write_text(text, encoding='utf-8')",
            "print('[onedrive-gate] patched Qwen2.5-VL FlashAttention2 import compatibility', flush=True)",
            "PY",
        ]
    )


def _patch_onedrive_config() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - "$CFG" "$PATCHED_CFG" <<\'PY\'',
            "from pathlib import Path",
            "import os",
            "import sys",
            "",
            "src = Path(sys.argv[1])",
            "dst = Path(sys.argv[2])",
            "phase = os.environ['ONEDRIVE_PHASE']",
            "text = src.read_text(encoding='utf-8')",
            "text = text.replace('num_gpus = 64', \"num_gpus = int(__import__('os').environ.get('STARVLA_ONEDRIVE_NUM_GPUS', '16'))\")",
            "text = text.replace('flash_attn=True', 'flash_attn=False')",
            "if 'plugin=True' in text and 'plugin_dir' not in text:",
            "    text = text.replace('plugin=True\\n', \"plugin=True\\nplugin_dir='projects/mmdet3d_plugin/'\\n\", 1)",
            "save_path = os.path.join(os.environ['WORK_DIR'], f'{phase}_saved' if phase != 'eval' else 'stage3_saved')",
            "text = text.replace(\"save_path='./stage1_saved'\", f\"save_path={save_path!r}\")",
            "text = text.replace(\"save_path='./stage2_saved'\", f\"save_path={save_path!r}\")",
            "text = text.replace(\"save_path='./stage3_saved'\", f\"save_path={save_path!r}\")",
            "if phase == 'stage1':",
            "    text = text.replace(\"load_from = \\\"----YOUR Stage1 CKPT----\\\"\", 'load_from=None')",
            "    text = text.replace(\"load_from = \\\"----YOUR Stage2 CKPT----\\\"\", 'load_from=None')",
            "    text = text.replace('# load_from=None\\n\\nload_from = \\\"----YOUR Stage1 CKPT----\\\"', 'load_from=None')",
            "    text = text.replace('# load_from=None\\n\\nload_from = \\\"----YOUR Stage2 CKPT----\\\"', 'load_from=None')",
            "elif phase == 'stage2':",
            "    text = text.replace(\"load_from = \\\"----YOUR Stage1 CKPT----\\\"\", f\"load_from = {os.environ['PREV_STAGE1_CKPT']!r}\")",
            "elif phase in {'stage3', 'eval'}:",
            "    checkpoint = os.environ['PREV_STAGE2_CKPT'] if phase == 'stage3' else os.environ['EVAL_CKPT']",
            "    text = text.replace(\"load_from = \\\"----YOUR Stage2 CKPT----\\\"\", f\"load_from = {checkpoint!r}\")",
            "if '----YOUR Stage' in text:",
            "    raise SystemExit('[onedrive-error] unresolved checkpoint placeholder in patched config')",
            "dst.parent.mkdir(parents=True, exist_ok=True)",
            "dst.write_text(text, encoding='utf-8')",
            "evidence = os.environ.get('PATCHED_CFG_EVIDENCE')",
            "if evidence:",
            "    evidence_path = Path(evidence)",
            "    evidence_path.parent.mkdir(parents=True, exist_ok=True)",
            "    evidence_path.write_text(text, encoding='utf-8')",
            "print('[onedrive-gate] patched config', dst, flush=True)",
            "PY",
        ]
    )


def _write_autovla_runtime_shims() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import os",
            "from pathlib import Path",
            "",
            "shim_dir = Path(os.environ['RUNTIME_SHIMS'])",
            "shim_dir.mkdir(parents=True, exist_ok=True)",
            "",
            "def write(relative, content):",
            "    path = shim_dir / relative",
            "    path.parent.mkdir(parents=True, exist_ok=True)",
            "    path.write_text(content, encoding='utf-8')",
            "",
            "for package in [",
            "    'nuplan',",
            "    'nuplan/common',",
            "    'nuplan/common/actor_state',",
            "    'nuplan/common/maps',",
            "    'nuplan/common/maps/nuplan_map',",
            "    'nuplan/database',",
            "    'nuplan/database/maps_db',",
            "    'nuplan/database/utils',",
            "    'nuplan/database/utils/pointclouds',",
            "    'nuplan/planning',",
            "    'nuplan/planning/simulation',",
            "    'nuplan/planning/simulation/trajectory',",
            "]:",
            "    path = shim_dir / package / '__init__.py'",
            "    path.parent.mkdir(parents=True, exist_ok=True)",
            "    path.write_text('', encoding='utf-8')",
            "",
            "write('nuplan/planning/simulation/trajectory/trajectory_sampling.py', '''",
            "class TrajectorySampling:",
            "    def __init__(self, num_poses=None, time_horizon=None, interval_length=None):",
            "        if interval_length is None:",
            "            interval_length = float(time_horizon) / int(num_poses) if num_poses and time_horizon else 0.5",
            "        if num_poses is None:",
            "            num_poses = int(round(float(time_horizon) / float(interval_length))) if time_horizon is not None else 0",
            "        if time_horizon is None:",
            "            time_horizon = int(num_poses) * float(interval_length)",
            "        self.num_poses = int(num_poses)",
            "        self.time_horizon = float(time_horizon)",
            "        self.interval_length = float(interval_length)",
            "''')",
            "",
            "write('nuplan/common/actor_state/state_representation.py', '''",
            "from dataclasses import dataclass",
            "",
            "@dataclass(frozen=True)",
            "class StateSE2:",
            "    x: float",
            "    y: float",
            "    heading: float",
            "",
            "    @classmethod",
            "    def deserialize(cls, pose):",
            "        return cls(float(pose[0]), float(pose[1]), float(pose[2]))",
            "",
            "    def serialize(self):",
            "        return [self.x, self.y, self.heading]",
            "",
            "@dataclass(frozen=True)",
            "class StateVector2D:",
            "    x: float",
            "    y: float",
            "",
            "@dataclass(frozen=True)",
            "class Point2D:",
            "    x: float",
            "    y: float",
            "",
            "@dataclass(frozen=True)",
            "class TimePoint:",
            "    time_us: int",
            "",
            "    @property",
            "    def time_s(self):",
            "        return self.time_us / 1e6",
            "",
            "@dataclass(frozen=True)",
            "class TimeDuration:",
            "    time_us: int",
            "",
            "    @property",
            "    def time_s(self):",
            "        return self.time_us / 1e6",
            "''')",
            "",
            "write('nuplan/common/maps/abstract_map.py', '''",
            "from enum import Enum",
            "",
            "class AbstractMap:",
            "    pass",
            "",
            "class MapObject:",
            "    pass",
            "",
            "class SemanticMapLayer(str, Enum):",
            "    LANE = 'LANE'",
            "    ROADBLOCK = 'ROADBLOCK'",
            "    ROADBLOCK_CONNECTOR = 'ROADBLOCK_CONNECTOR'",
            "    STOP_LINE = 'STOP_LINE'",
            "    CROSSWALK = 'CROSSWALK'",
            "    WALKWAYS = 'WALKWAYS'",
            "''')",
            "",
            "write('nuplan/common/maps/nuplan_map/map_factory.py', '''",
            "def get_maps_api(*args, **kwargs):",
            "    raise RuntimeError('StarVLA AutoVLA minimal nuplan shim does not provide map APIs')",
            "''')",
            "",
            "write('nuplan/database/maps_db/gpkg_mapsdb.py', 'MAP_LOCATIONS = []\\n')",
            "",
            "write('nuplan/database/utils/pointclouds/lidar.py', '''",
            "import numpy as np",
            "",
            "class LidarPointCloud:",
            "    def __init__(self, points=None):",
            "        self.points = np.zeros((6, 0), dtype=np.float32) if points is None else points",
            "",
            "    @classmethod",
            "    def from_buffer(cls, buffer, file_format):",
            "        return cls()",
            "''')",
            "",
            "print('[autovla-gate] wrote StarVLA AutoVLA minimal nuplan shim', shim_dir, flush=True)",
            "PY",
        ]
    )


def _patch_autovla_optional_pdm_reward_import() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('models/autovla.py')",
            "text = path.read_text(encoding='utf-8')",
            "old = 'from models.utils.score import PDM_Reward, TrajectorySampling, Trajectory\\n'",
            "new = (",
            "    'try:\\n'",
            "    '    from models.utils.score import PDM_Reward, TrajectorySampling, Trajectory\\n'",
            "    'except Exception as _starvla_pdm_import_error:\\n'",
            "    '    _STARVLA_PDM_IMPORT_ERROR = repr(_starvla_pdm_import_error)\\n'",
            "    '    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling\\n'",
            "    '    from navsim.common.dataclasses import Trajectory\\n'",
            "    '    class PDM_Reward:\\n'",
            "    '        def __init__(self, *args, **kwargs):\\n'",
            "    '            raise RuntimeError(\\n'",
            "    '                \"PDM_Reward is unavailable because optional NAVSIM/nuPlan evaluation dependencies did not import: \"\\n'",
            "    '                + _STARVLA_PDM_IMPORT_ERROR\\n'",
            "    '            )\\n'",
            ")",
            "if 'optional PDM reward import for SFT' not in text:",
            "    if old not in text:",
            "        raise SystemExit('[autovla-error] models.autovla PDM import marker not found')",
            "    text = text.replace(old, '# StarVLA optional PDM reward import for SFT.\\n' + new, 1)",
            "    path.write_text(text, encoding='utf-8')",
            "print('[autovla-gate] patched optional PDM reward import for SFT', flush=True)",
            "PY",
        ]
    )


def _patch_autovla_action_token_cluster_lightning_fallback() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('tools/action_token/action_token_cluster.py')",
            "text = path.read_text(encoding='utf-8')",
            "old = 'import pytorch_lightning as pl\\n'",
            "new = (",
            "    'try:\\n'",
            "    '    import pytorch_lightning as pl\\n'",
            "    'except Exception:\\n'",
            "    '    class _SeedOnlyLightning:\\n'",
            "    '        @staticmethod\\n'",
            "    '        def seed_everything(seed):\\n'",
            "    '            import random\\n'",
            "    '            import numpy as np\\n'",
            "    '            import torch\\n'",
            "    '            random.seed(seed)\\n'",
            "    '            np.random.seed(seed)\\n'",
            "    '            torch.manual_seed(seed)\\n'",
            "    '            return seed\\n'",
            "    '    pl = _SeedOnlyLightning()\\n'",
            ")",
            "if '_SeedOnlyLightning' not in text:",
            "    if old not in text:",
            "        raise SystemExit('[autovla-error] action_token_cluster lightning marker not found')",
            "    text = text.replace(old, new, 1)",
            "    path.write_text(text, encoding='utf-8')",
            "print('[autovla-gate] patched action_token_cluster lightning seed fallback', flush=True)",
            "PY",
        ]
    )


def _patch_autovla_action_token_cluster_empty_guard() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('tools/action_token/action_token_cluster.py')",
            "text = path.read_text(encoding='utf-8')",
            "old = (",
            "    '    for i in range(N):\\n'",
            "    '        if i == 0:\\n'",
            "    '            choice_index = 0  # always include [0, 0, 0]\\n'",
            "    '        else:\\n'",
            "    '            choice_index = torch.randint(0, X.shape[0], (1,)).item()\\n'",
            ")",
            "new = (",
            "    '    for i in range(N):\\n'",
            "    '        if X.shape[0] == 0:\\n'",
            "    '            if not ret_traj_list:\\n'",
            "    '                raise RuntimeError(\"Kdisk_cluster received no trajectory candidates\")\\n'",
            "    '            pad = ret_traj_list[-1]\\n'",
            "    '            for _ in range(i, N):\\n'",
            "    '                ret_traj_list.append(pad.clone())\\n'",
            "    '            print(f\"[autovla-gate] Kdisk candidates exhausted at i={i}; padded action codebook to N={N}\", flush=True)\\n'",
            "    '            break\\n'",
            "    '        if i == 0:\\n'",
            "    '            choice_index = 0  # always include [0, 0, 0]\\n'",
            "    '        else:\\n'",
            "    '            choice_index = torch.randint(0, X.shape[0], (1,)).item()\\n'",
            ")",
            "if 'padded action codebook to N=' not in text:",
            "    if old not in text:",
            "        raise SystemExit('[autovla-error] Kdisk empty-guard marker not found')",
            "    text = text.replace(old, new, 1)",
            "    path.write_text(text, encoding='utf-8')",
            "print('[autovla-gate] patched Kdisk empty-candidate guard', flush=True)",
            "PY",
        ]
    )


def _patch_autovla_run_sft_save_dir() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('tools/run_sft.py')",
            "text = path.read_text(encoding='utf-8')",
            "if 'import os' not in text.split('\\n')[:10]:",
            "    text = text.replace('import sys\\n', 'import sys\\nimport os\\n', 1)",
            "old = '    save_dir = f\"runs/sft/{current_date}\"\\n'",
            "new = '    save_dir = os.environ.get(\"STARVLA_AUTOVLA_SFT_SAVE_DIR\", f\"runs/sft/{current_date}\")\\n'",
            "if 'STARVLA_AUTOVLA_SFT_SAVE_DIR' not in text:",
            "    if old not in text:",
            "        raise SystemExit('[autovla-error] run_sft save_dir marker not found')",
            "    text = text.replace(old, new, 1)",
            "    path.write_text(text, encoding='utf-8')",
            "print('[autovla-gate] patched run_sft save_dir override', flush=True)",
            "PY",
            'export STARVLA_AUTOVLA_SFT_SAVE_DIR="$WORK_DIR/sft"',
        ]
    )


def _patch_autovla_run_sft_ppu_trainer() -> str:
    return "\n".join(
        [
            'export STARVLA_AUTOVLA_DISABLE_GRADIENT_CHECKPOINTING="${STARVLA_AUTOVLA_DISABLE_GRADIENT_CHECKPOINTING:-1}"',
            'export STARVLA_AUTOVLA_EVERY_N_TRAIN_STEPS="${STARVLA_AUTOVLA_EVERY_N_TRAIN_STEPS:-500}"',
            'if [ "${STARVLA_AUTOVLA_NUM_GPUS}" = "1" ]; then '
            'export STARVLA_AUTOVLA_LIGHTNING_STRATEGY="${STARVLA_AUTOVLA_LIGHTNING_STRATEGY:-auto}"; '
            'else export STARVLA_AUTOVLA_LIGHTNING_STRATEGY="${STARVLA_AUTOVLA_LIGHTNING_STRATEGY:-ddp_find_unused_parameters_true}"; fi',
            '"$ENV/bin/python" - <<\'PY\'',
            "import re",
            "from pathlib import Path",
            "",
            "path = Path('tools/run_sft.py')",
            "text = path.read_text(encoding='utf-8')",
            "old_checkpoint = '    model.autovla.vlm.model.gradient_checkpointing_enable() # enable gradient checkpointing to save memory\\n'",
            "new_checkpoint = (",
            "    '    if os.environ.get(\"STARVLA_AUTOVLA_DISABLE_GRADIENT_CHECKPOINTING\", \"1\") != \"1\":\\n'",
            "    '        model.autovla.vlm.model.gradient_checkpointing_enable() # enable gradient checkpointing to save memory\\n'",
            "    '    else:\\n'",
            "    '        print(\"[autovla-gate] gradient checkpointing disabled for PPU DDP compatibility\", flush=True)\\n'",
            ")",
            "if 'gradient checkpointing disabled for PPU DDP compatibility' not in text:",
            "    if old_checkpoint not in text:",
            "        raise SystemExit('[autovla-error] gradient checkpointing marker not found')",
            "    text = text.replace(old_checkpoint, new_checkpoint, 1)",
            "old_strategy = re.compile(",
            "    r\"        devices='auto',\\n\"",
            "    r\"        accumulate_grad_batches=config\\['training'\\]\\['accumulate_grad_batches'\\],\\n\"",
            "    r\"        strategy=FSDPStrategy\\(\\n\"",
            "    r\".*?\"",
            "    r\"        \\),\\n\"",
            "    r\"        callbacks=\\[\",",
            "    re.DOTALL,",
            ")",
            "new_strategy = (",
            "    '        devices=int(os.environ.get(\"STARVLA_AUTOVLA_NUM_GPUS\", \"1\")),\\n'",
            "    '        precision=\"bf16-mixed\",\\n'",
            "    '        accumulate_grad_batches=config[\"training\"][\"accumulate_grad_batches\"],\\n'",
            "    '        strategy=os.environ.get(\"STARVLA_AUTOVLA_LIGHTNING_STRATEGY\", \"auto\" if int(os.environ.get(\"STARVLA_AUTOVLA_NUM_GPUS\", \"1\")) == 1 else \"ddp_find_unused_parameters_true\"),\\n'",
            "    '        callbacks=['",
            ")",
            "if 'STARVLA_AUTOVLA_LIGHTNING_STRATEGY' not in text:",
            "    text, count = old_strategy.subn(new_strategy, text, count=1)",
            "    if count != 1:",
            "        raise SystemExit('[autovla-error] FSDP Trainer strategy marker not found')",
            "checkpoint_marker = '        callbacks=[\\n            ModelCheckpoint(\\n'",
            "step_checkpoint = (",
            "    '        callbacks=[\\n'",
            "    '            ModelCheckpoint(\\n'",
            "    '                save_top_k=-1,\\n'",
            "    '                dirpath=f\"{save_dir}\",\\n'",
            "    '                filename=\"step={step}\",\\n'",
            "    '                save_weights_only=True,\\n'",
            "    '                every_n_train_steps=int(os.environ.get(\"STARVLA_AUTOVLA_EVERY_N_TRAIN_STEPS\", \"500\")),\\n'",
            "    '            ),\\n'",
            "    '            ModelCheckpoint(\\n'",
            ")",
            "if 'STARVLA_AUTOVLA_EVERY_N_TRAIN_STEPS' not in text:",
            "    if checkpoint_marker not in text:",
            "        raise SystemExit('[autovla-error] ModelCheckpoint marker not found')",
            "    text = text.replace(checkpoint_marker, step_checkpoint, 1)",
            "path.write_text(text, encoding='utf-8')",
            "print('[autovla-gate] patched run_sft PPU DDP trainer strategy', flush=True)",
            "PY",
        ]
    )


def _patch_autovla_training_config() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import os",
            "from pathlib import Path",
            "import yaml",
            "",
            "src = Path('config/eval/qwen2.5-vl-3B-nusc-sft-eval.yaml')",
            "cfg = yaml.safe_load(src.read_text(encoding='utf-8'))",
            "cfg['name'] = os.environ['RUN_ID']",
            "cfg['description'] = 'StarVLA DWC upstream AutoVLA nuScenes SFT overlay'",
            "cfg['model']['pretrained_model_path'] = os.environ['QWEN25_VL_PATH']",
            "cfg['model']['codebook_cache_path'] = os.environ['CODEBOOK_PATH']",
            "cfg['model']['use_cot'] = os.environ.get('STARVLA_AUTOVLA_USE_COT', 'false').lower() in {'1', 'true', 'yes'}",
            "cfg['training']['epochs'] = int(os.environ.get('STARVLA_AUTOVLA_EPOCHS', cfg['training'].get('epochs', 5)))",
            "cfg['training']['batch_size'] = int(os.environ.get('STARVLA_AUTOVLA_BATCH_SIZE', cfg['training'].get('batch_size', 1)))",
            "cfg['training']['num_workers'] = int(os.environ.get('STARVLA_AUTOVLA_NUM_WORKERS', cfg['training'].get('num_workers', 4)))",
            "cfg['training']['accumulate_grad_batches'] = int(os.environ.get('STARVLA_AUTOVLA_ACCUMULATE_GRAD_BATCHES', cfg['training'].get('accumulate_grad_batches', 4)))",
            "sample_size = os.environ.get('STARVLA_AUTOVLA_TRAIN_SAMPLE_SIZE')",
            "if sample_size:",
            "    cfg['training']['train_sample_size'] = int(sample_size)",
            "cfg['data']['train']['json_dataset_path'] = os.environ['TRAIN_JSON_DIR']",
            "cfg['data']['train']['sensor_data_path'] = os.environ['NUSCENES_ROOT']",
            "cfg['data']['val']['json_dataset_path'] = os.environ['VAL_JSON_DIR']",
            "cfg['data']['val']['sensor_data_path'] = os.environ['NUSCENES_ROOT']",
            "cfg['inference']['num_workers'] = int(os.environ.get('STARVLA_AUTOVLA_EVAL_NUM_WORKERS', cfg['inference'].get('num_workers', 2)))",
            "dst = Path(os.environ['PATCHED_CFG'])",
            "evidence = Path(os.environ['PATCHED_CFG_EVIDENCE'])",
            "dst.parent.mkdir(parents=True, exist_ok=True)",
            "evidence.parent.mkdir(parents=True, exist_ok=True)",
            "text = yaml.safe_dump(cfg, sort_keys=False)",
            "dst.write_text(text, encoding='utf-8')",
            "evidence.write_text(text, encoding='utf-8')",
            "print('[autovla-gate] wrote patched config', dst, flush=True)",
            "PY",
        ]
    )


def _patch_fsdrive_movqgan_loader() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('MoVQGAN/movqgan/__init__.py')",
            "text = path.read_text(encoding='utf-8')",
            "old = (",
            "    \"    if pretrained:\\n\"",
            "    \"        cache_dir = os.path.join(cache_dir, name)\\n\"",
            "    \"        hf_hub_download(\\n\"",
            "    \"            repo_id=config['repo_id'],\\n\"",
            "    \"            filename=config['filename'],\\n\"",
            "    \"            cache_dir=cache_dir,\\n\"",
            "    \"            force_download=False  \\n\"",
            "    \"        )\\n\"",
            "    \"        checkpoint = torch.load(os.path.join(cache_dir, config['filename']))\\n\"",
            "    \"        model.load_state_dict(checkpoint, strict=False)\\n\"",
            ")",
            "new = (",
            "    \"    if pretrained:\\n\"",
            "    \"        local_checkpoint = os.environ.get('STARVLA_FSDRIVE_MOVQGAN_CKPT')\\n\"",
            "    \"        if local_checkpoint:\\n\"",
            "    \"            checkpoint_path = local_checkpoint\\n\"",
            "    \"        else:\\n\"",
            "    \"            cache_dir = os.path.join(cache_dir, name)\\n\"",
            "    \"            checkpoint_path = hf_hub_download(\\n\"",
            "    \"                repo_id=config['repo_id'],\\n\"",
            "    \"                filename=config['filename'],\\n\"",
            "    \"                cache_dir=cache_dir,\\n\"",
            "    \"                force_download=False\\n\"",
            "    \"            )\\n\"",
            "    \"        checkpoint = torch.load(checkpoint_path, map_location='cpu')\\n\"",
            "    \"        model.load_state_dict(checkpoint, strict=False)\\n\"",
            ")",
            "if 'STARVLA_FSDRIVE_MOVQGAN_CKPT' not in text:",
            "    if old not in text:",
            "        raise SystemExit('[fsdrive-error] MoVQGAN loader patch marker not found')",
            "    text = text.replace(old, new, 1)",
            "    path.write_text(text, encoding='utf-8')",
            "print('[fsdrive-gate] patched MoVQGAN local checkpoint loader', flush=True)",
            "PY",
        ]
    )


def _generate_fsdrive_cached_info() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "import copy",
            "import os",
            "import pickle",
            "import numpy as np",
            "",
            "out = Path('create_data/cached_nuscenes_info.pkl')",
            "source_infos = Path(os.environ['SOURCE_INFOS'])",
            "nuscenes_root = Path(os.environ['NUSCENES_ROOT']).resolve()",
            "if out.exists() and out.stat().st_size > 0:",
            "    data = pickle.load(out.open('rb'))",
            "    print('[fsdrive-gate] reuse cached_nuscenes_info.pkl rows', len(data), flush=True)",
            "else:",
            "    data = {}",
            "    for name in ['vad_nuscenes_infos_temporal_train.pkl', 'vad_nuscenes_infos_temporal_val.pkl']:",
            "        src = source_infos / name",
            "        payload = pickle.load(src.open('rb'))",
            "        infos = payload.get('infos', payload) if isinstance(payload, dict) else payload",
            "        for item in infos:",
            "            token = item.get('token')",
            "            if not token:",
            "                continue",
            "            record = copy.deepcopy(item)",
            "            cams = record.get('cams', {})",
            "            for cam in cams.values():",
            "                data_path = cam.get('data_path')",
            "                if not data_path:",
            "                    continue",
            "                path = Path(data_path)",
            "                try:",
            "                    rel = path.resolve().relative_to(nuscenes_root)",
            "                    cam['data_path'] = str(Path('data/nuscenes') / rel)",
            "                except Exception:",
            "                    if 'samples/' in data_path:",
            "                        cam['data_path'] = 'data/nuscenes/samples/' + data_path.split('samples/', 1)[1]",
            "                    elif 'sweeps/' in data_path:",
            "                        cam['data_path'] = 'data/nuscenes/sweeps/' + data_path.split('sweeps/', 1)[1]",
            "            fut = np.asarray(record.get('gt_ego_fut_trajs'))",
            "            if fut.shape == (6, 2):",
            "                record['gt_ego_fut_trajs'] = np.concatenate([np.zeros((1, 2), dtype=fut.dtype), fut], axis=0)",
            "            elif fut.shape != (7, 2):",
            "                continue",
            "            if np.asarray(record.get('gt_ego_his_trajs')).shape[0] < 4:",
            "                continue",
            "            data[token] = record",
            "    out.parent.mkdir(parents=True, exist_ok=True)",
            "    pickle.dump(data, out.open('wb'))",
            "    print('[fsdrive-gate] wrote cached_nuscenes_info.pkl rows', len(data), flush=True)",
            "if len(data) < 29000:",
            "    raise SystemExit('[fsdrive-error] cached_nuscenes_info full trainval rows too small')",
            "PY",
        ]
    )


def _patch_fsdrive_dataset_info() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "import json",
            "",
            "path = Path('LLaMA-Factory/data/dataset_info.json')",
            "data = json.loads(path.read_text(encoding='utf-8'))",
            "base = {",
            "    'formatting': 'sharegpt',",
            "    'columns': {'messages': 'conversations', 'images': 'images', 'system': 'system'},",
            "    'tags': {'role_tag': 'from', 'content_tag': 'value', 'user_tag': 'human', 'assistant_tag': 'gpt'},",
            "}",
            "for name, file_name in {",
            "    'pretrain_data': 'pretrain_data.json',",
            "    'train_cot_motion': 'train_cot_motion.json',",
            "    'val_cot_motion': 'val_cot_motion.json',",
            "}.items():",
            "    row = dict(base)",
            "    row['file_name'] = file_name",
            "    data[name] = row",
            "path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\\n', encoding='utf-8')",
            "print('[fsdrive-gate] patched LLaMA-Factory dataset_info for FSDrive datasets', flush=True)",
            "PY",
        ]
    )


def _patch_fsdrive_llamafactory_headless_cli() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('LLaMA-Factory/src/llamafactory/cli.py')",
            "text = path.read_text(encoding='utf-8')",
            "old_import = 'from .webui.interface import run_web_demo, run_web_ui'",
            "new_import = '# StarVLA headless train patch: import webui only for web commands.'",
            "if 'StarVLA headless train patch' not in text:",
            "    if old_import not in text:",
            "        raise SystemExit('[fsdrive-error] LLaMA-Factory webui import marker not found')",
            "    text = text.replace(old_import, new_import, 1)",
            "    text = text.replace(",
            "        '    elif command == Command.WEBDEMO:\\n        run_web_demo()\\n',",
            "        '    elif command == Command.WEBDEMO:\\n        from .webui.interface import run_web_demo\\n        run_web_demo()\\n',",
            "        1,",
            "    )",
            "    text = text.replace(",
            "        '    elif command == Command.WEBUI:\\n        run_web_ui()\\n',",
            "        '    elif command == Command.WEBUI:\\n        from .webui.interface import run_web_ui\\n        run_web_ui()\\n',",
            "        1,",
            "    )",
            "    path.write_text(text, encoding='utf-8')",
            "print('[fsdrive-gate] patched LLaMA-Factory headless CLI imports', flush=True)",
            "PY",
        ]
    )


def _patch_fsdrive_train_configs() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "import os",
            "",
            "work_dir = Path(os.environ['WORK_DIR'])",
            "lf_root = Path(os.environ['LF_ROOT'])",
            "qwen2 = os.environ['QWEN2_VL_PATH']",
            "",
            "def patch_yaml(src, dst, replacements, optional_replacements=None):",
            "    lines = Path(src).read_text(encoding='utf-8').splitlines()",
            "    out = []",
            "    replaced = set()",
            "    optional_replacements = optional_replacements or {}",
            "    for line in lines:",
            "        key = line.split(':', 1)[0].strip() if ':' in line and not line.startswith(' ') else None",
            "        if key in replacements:",
            "            out.append(f'{key}: {replacements[key]}')",
            "            replaced.add(key)",
            "        elif key in optional_replacements:",
            "            out.append(f'{key}: {optional_replacements[key]}')",
            "            replaced.add(key)",
            "        else:",
            "            out.append(line)",
            "    missing = sorted(set(replacements) - replaced)",
            "    if missing:",
            "        raise SystemExit(f'[fsdrive-error] config keys missing in {src}: {missing}')",
            "    for key, value in optional_replacements.items():",
            "        if key not in replaced:",
            "            out.append(f'{key}: {value}')",
            "    Path(dst).write_text('\\n'.join(out) + '\\n', encoding='utf-8')",
            "",
            "patch_yaml(",
            "    'configs/pretrain.yaml',",
            "    os.environ['PRETRAIN_CFG'],",
            "    {",
            "        'model_name_or_path': qwen2,",
            "        'enable_liger_kernel': 'false',",
            "        'deepspeed': str(lf_root / 'examples/deepspeed/ds_z0_config.json'),",
            "        'output_dir': str(work_dir / 'pretrain'),",
            "    },",
            "    {'report_to': 'none'},",
            ")",
            "patch_yaml(",
            "    'configs/sft.yaml',",
            "    os.environ['SFT_CFG'],",
            "    {",
            "        'model_name_or_path': str(work_dir / 'pretrain'),",
            "        'enable_liger_kernel': 'false',",
            "        'deepspeed': str(lf_root / 'examples/deepspeed/ds_z0_config.json'),",
            "        'output_dir': str(work_dir / 'sft'),",
            "    },",
            "    {'report_to': 'none'},",
            ")",
            "print('[fsdrive-gate] patched train configs', os.environ['PRETRAIN_CFG'], os.environ['SFT_CFG'], flush=True)",
            "PY",
        ]
    )


def _patch_colavla_config() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - "$CFG" "$PATCHED_CFG" <<\'PY\'',
            "from pathlib import Path",
            "import os",
            "import sys",
            "",
            "src = Path(sys.argv[1])",
            "dst = Path(sys.argv[2])",
            "text = src.read_text(encoding='utf-8')",
            "marker = 'lane_objs_info=\"./data/nuscenes/lane_obj_train.pkl\",\\n         use_classv3=True)'",
            "replacement = (",
            "    'lane_objs_info=\"./data/nuscenes/lane_obj_train.pkl\",\\n'",
            "    '         train_closest_path=\"./data/nuscenes/closest_train_indices_36.pkl\",\\n'",
            "    '         rag_path=\"./data/nuscenes/topk_indices_dict_train.pkl\",\\n'",
            "    '         use_classv3=True)'",
            ")",
            "count = text.count(marker)",
            "if count != 2:",
            "    raise SystemExit(f'[colavla-error] expected 2 config path markers, found {count}')",
            "text = text.replace(marker, replacement)",
            "if __import__('os').environ.get('STARVLA_COLAVLA_DISABLE_FLASH_ATTN', '1') == '1':",
            "    text = text.replace('flash_attn=True', 'flash_attn=False')",
            "text = text.replace(",
            "    'batch_size = 2',",
            "    \"batch_size = int(__import__('os').environ.get('STARVLA_COLAVLA_BATCH_SIZE', '2'))\",",
            "    1,",
            ")",
            "text = text.replace(",
            "    'num_iters_per_epoch = 28130 // (num_gpus * batch_size)',",
            "    \"train_sample_count = int(__import__('os').environ.get('STARVLA_COLAVLA_TRAIN_SAMPLE_COUNT', '28130'))\\nnum_iters_per_epoch = max(1, train_sample_count // (num_gpus * batch_size))\",",
            "    1,",
            ")",
            "if 'CustomParameterizeLane' not in text:",
            "    lane_marker = \"    dict(type='PadMultiViewImage', size_divisor=32),\\n    dict(type='PETRFormatBundle3D',\"",
            "    lane_replacement = (",
            "        \"    dict(type='PadMultiViewImage', size_divisor=32),\\n\"",
            "        \"    dict(type='CustomParameterizeLane', method='bezier_Endpointfixed', n_control=11),\\n\"",
            "        \"    dict(type='PETRFormatBundle3D',\"",
            "    )",
            "    if lane_marker not in text:",
            "        raise SystemExit('[colavla-error] train lane parameterization marker not found')",
            "    text = text.replace(lane_marker, lane_replacement, 1)",
            "train_marker = (",
            "    \"        use_valid_flag=True,\\n\"",
            "    \"        filter_empty_gt=False,\\n\"",
            "    \"        box_type_3d='LiDAR'),\"",
            ")",
            "train_replacement = (",
            "    \"        use_valid_flag=True,\\n\"",
            "    \"        filter_empty_gt=False,\\n\"",
            "    \"        lane_path=data_root + 'data_dict_subset_B_train.pkl',\\n\"",
            "    \"        lane_anno_file=data_root + 'data_dict_subset_B_val.pkl',\\n\"",
            "    \"        box_type_3d='LiDAR'),\"",
            ")",
            "if train_marker not in text:",
            "    raise SystemExit('[colavla-error] train dataset marker not found for lane paths')",
            "text = text.replace(train_marker, train_replacement, 1)",
            "val_marker = (",
            "    \"        ann_file=data_root + 'nuscenes3d_occ_ego_temporal_infos_val_classv3.pkl',\\n\"",
            "    \"        classes=class_names, \\n\"",
            "    \"        modality=input_modality),\"",
            ")",
            "val_replacement = (",
            "    \"        ann_file=data_root + 'nuscenes3d_occ_ego_temporal_infos_val_classv3.pkl',\\n\"",
            "    \"        lane_path=data_root + 'data_dict_subset_B_val.pkl',\\n\"",
            "    \"        lane_anno_file=data_root + 'data_dict_subset_B_val.pkl',\\n\"",
            "    \"        classes=class_names, \\n\"",
            "    \"        modality=input_modality),\"",
            ")",
            "val_count = text.count(val_marker)",
            "if val_count < 1:",
            "    raise SystemExit(f'[colavla-error] val/test dataset marker not found for lane paths')",
            "text = text.replace(val_marker, val_replacement)",
            "test_marker = (",
            "    \"        ann_file=data_root + 'nuscenes3d_occ_ego_temporal_infos_val_classv3.pkl', \\n\"",
            "    \"        classes=class_names, \\n\"",
            "    \"        modality=input_modality),\"",
            ")",
            "test_replacement = (",
            "    \"        ann_file=data_root + 'nuscenes3d_occ_ego_temporal_infos_val_classv3.pkl', \\n\"",
            "    \"        lane_path=data_root + 'data_dict_subset_B_val.pkl',\\n\"",
            "    \"        lane_anno_file=data_root + 'data_dict_subset_B_val.pkl',\\n\"",
            "    \"        classes=class_names, \\n\"",
            "    \"        modality=input_modality),\"",
            ")",
            "if test_marker in text:",
            "    text = text.replace(test_marker, test_replacement)",
            "if __import__('os').environ.get('STARVLA_COLAVLA_OVERFIT', '0') == '1':",
            "    text = text.replace(",
            "        \"ann_file=data_root + 'nuscenes3d_occ_ego_temporal_infos_train_classv3.pkl'\",",
            "        \"ann_file=__import__('os').environ['STARVLA_COLAVLA_OVERFIT_TRAIN_INFO']\",",
            "        1,",
            "    )",
            "    text = text.replace(",
            "        \"ann_file=data_root + 'nuscenes3d_occ_ego_temporal_infos_val_classv3.pkl'\",",
            "        \"ann_file=__import__('os').environ['STARVLA_COLAVLA_OVERFIT_VAL_INFO']\",",
            "    )",
            "text = text.replace(",
            "    'workers_per_gpu=4, # origin 4 debug 0',",
            "    \"workers_per_gpu=int(__import__('os').environ.get('STARVLA_COLAVLA_WORKERS_PER_GPU', '4')), # StarVLA: env-controlled for overfit gates\",",
            "    1,",
            ")",
            "text = text.replace(\"num_gpus = 16\", \"num_gpus = int(__import__('os').environ.get('STARVLA_COLAVLA_NUM_GPUS', '16'))\")",
            "text = text.replace(\"file_name = 'colavla_epoch10_msarplv2_ms6_seqformer_wckpt_fullcontext_regw80_pretraintraj_globalreason_top3pred'\", \"file_name = __import__('os').environ.get('RUN_ID', 'starvla_colavla_upstream')\")",
            "lr_marker = '    lr=1e-4,\\n'",
            "if lr_marker not in text:",
            "    raise SystemExit('[colavla-error] optimizer lr marker not found')",
            "lr_scale_env = os.environ.get('STARVLA_COLAVLA_LR_SCALE')",
            "if lr_scale_env:",
            "    lr_scale = float(lr_scale_env)",
            "else:",
            "    lr_scale = float(os.environ.get('STARVLA_COLAVLA_NUM_GPUS', '16')) / 16.0",
            "if lr_scale <= 0:",
            "    raise SystemExit('[colavla-error] STARVLA_COLAVLA_LR_SCALE must be positive')",
            "scaled_lr = 1e-4 * lr_scale",
            "text = text.replace(",
            "    lr_marker,",
            "    f'    lr={scaled_lr:.12g},  # StarVLA: configurable LR scale from upstream 16-GPU recipe.\\n',",
            "    1,",
            ")",
            "if __import__('os').environ.get('STARVLA_COLAVLA_FORCE_FP32_OPTIMIZER', '1') == '1':",
            "    fp16_hook = \"optimizer_config = dict(type='Fp16OptimizerHook', loss_scale='dynamic', grad_clip=dict(max_norm=10, norm_type=2)) # origin 35\"",
            "    grad_clip = float(os.environ.get('STARVLA_COLAVLA_GRAD_CLIP', '10'))",
            "    fp32_hook = f\"optimizer_config = dict(type='OptimizerHook', grad_clip=dict(max_norm={grad_clip:.12g}, norm_type=2)) # StarVLA PPU stability: fp32 hook with configurable grad clip.\"",
            "    if fp16_hook not in text:",
            "        raise SystemExit('[colavla-error] optimizer_config fp16 marker not found')",
            "    text = text.replace(fp16_hook, fp32_hook, 1)",
            "eval_marker = 'evaluation = dict(interval=num_iters_per_epoch*num_epochs, pipeline=test_pipeline)'",
            "eval_replacement = \"evaluation = dict(interval=int(__import__('os').environ.get('STARVLA_COLAVLA_EVAL_INTERVAL', '2000')), pipeline=test_pipeline)\"",
            "if eval_marker not in text:",
            "    raise SystemExit('[colavla-error] evaluation interval marker not found')",
            "text = text.replace(eval_marker, eval_replacement, 1)",
            "ckpt_marker = 'checkpoint_config = dict(interval=num_iters_per_epoch, max_keep_ckpts=3)'",
            "ckpt_replacement = \"checkpoint_config = dict(interval=int(__import__('os').environ.get('STARVLA_COLAVLA_CHECKPOINT_INTERVAL', __import__('os').environ.get('STARVLA_COLAVLA_EVAL_INTERVAL', '2000'))), max_keep_ckpts=int(__import__('os').environ.get('STARVLA_COLAVLA_MAX_KEEP_CKPTS', '25' if __import__('os').environ.get('STARVLA_COLAVLA_OVERFIT', '0') == '1' else '6')))\"",
            "if ckpt_marker not in text:",
            "    raise SystemExit('[colavla-error] checkpoint interval marker not found')",
            "text = text.replace(ckpt_marker, ckpt_replacement, 1)",
            "runner_marker = \"runner = dict(\\n    type='IterBasedRunner', max_iters=num_epochs * num_iters_per_epoch)\"",
            "runner_replacement = \"runner = dict(\\n    type='IterBasedRunner', max_iters=int(__import__('os').environ.get('STARVLA_COLAVLA_MAX_ITERS', num_epochs * num_iters_per_epoch)))\"",
            "if runner_marker not in text:",
            "    raise SystemExit('[colavla-error] runner max_iters marker not found')",
            "text = text.replace(runner_marker, runner_replacement, 1)",
            "finite_hook_block = (",
            "    \"\\n# StarVLA runtime gate: fail fast on non-finite train losses before writing bad checkpoints.\\n\"",
            "    \"custom_imports = dict(imports=['starvla_colavla_nan_guard'], allow_failed_imports=False)\\n\"",
            "    \"custom_hooks = [dict(type='StarVLAFiniteLossHook')]\\n\"",
            ")",
            "if 'StarVLAFiniteLossHook' not in text:",
            "    text = text.rstrip() + finite_hook_block",
            "dst.parent.mkdir(parents=True, exist_ok=True)",
            "dst.write_text(text, encoding='utf-8')",
            "evidence = __import__('os').environ.get('PATCHED_CFG_EVIDENCE')",
            "if evidence:",
            "    evidence_path = Path(evidence)",
            "    evidence_path.parent.mkdir(parents=True, exist_ok=True)",
            "    evidence_path.write_text(text, encoding='utf-8')",
            "print('[colavla-gate] patched config', dst, flush=True)",
            "PY",
        ]
    )


def _write_colavla_runtime_shims() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import os",
            "from pathlib import Path",
            "",
            "shim_dir = Path(os.environ['RUNTIME_SHIMS'])",
            "shim_dir.mkdir(parents=True, exist_ok=True)",
            "(shim_dir / 'ipdb.py').write_text(",
            "    'def set_trace(*args, **kwargs):\\n'",
            "    '    print(\"[colavla-gate] ipdb.set_trace ignored by StarVLA runtime shim\", flush=True)\\n'",
            "    '    return None\\n',",
            "    encoding='utf-8',",
            ")",
            "(shim_dir / 'starvla_colavla_nan_guard.py').write_text(",
            "    'import math\\n'",
            "    'import json\\n'",
            "    'import os\\n'",
            "    'from pathlib import Path\\n'",
            "    'from mmcv.runner import HOOKS, Hook\\n'",
            "    'import torch\\n'",
            "    '\\n'",
            "    'def _unwrap(value):\\n'",
            "    '    if hasattr(value, \"data\") and value.__class__.__name__ == \"DataContainer\":\\n'",
            "    '        return value.data\\n'",
            "    '    return value\\n'",
            "    '\\n'",
            "    'def _tensor_summary(value):\\n'",
            "    '    tensor = value.detach()\\n'",
            "    '    finite = torch.isfinite(tensor)\\n'",
            "    '    return {\\n'",
            "    '        \"shape\": list(tensor.shape),\\n'",
            "    '        \"dtype\": str(tensor.dtype),\\n'",
            "    '        \"finite\": bool(finite.all().cpu()),\\n'",
            "    '        \"nan_count\": int(torch.isnan(tensor).sum().cpu()),\\n'",
            "    '        \"inf_count\": int(torch.isinf(tensor).sum().cpu()),\\n'",
            "    '    }\\n'",
            "    '\\n'",
            "    'def _safe_leaf(value):\\n'",
            "    '    value = _unwrap(value)\\n'",
            "    '    if hasattr(value, \"detach\"):\\n'",
            "    '        return _tensor_summary(value)\\n'",
            "    '    if isinstance(value, (str, int, float, bool)) or value is None:\\n'",
            "    '        return value\\n'",
            "    '    if isinstance(value, dict):\\n'",
            "    '        out = {}\\n'",
            "    '        for key in (\"token\", \"sample_idx\", \"scene_token\", \"frame_idx\", \"lidar_token\", \"location\"):\\n'",
            "    '            if key in value:\\n'",
            "    '                out[key] = _safe_leaf(value[key])\\n'",
            "    '        return out or str(type(value).__name__)\\n'",
            "    '    if isinstance(value, (list, tuple)):\\n'",
            "    '        return [_safe_leaf(item) for item in list(value)[:4]]\\n'",
            "    '    return str(type(value).__name__)\\n'",
            "    '\\n'",
            "    'def _batch_summary(runner):\\n'",
            "    '    batch = getattr(runner, \"data_batch\", None)\\n'",
            "    '    if not isinstance(batch, dict):\\n'",
            "    '        return {\"type\": str(type(batch).__name__)}\\n'",
            "    '    summary = {\"keys\": sorted(str(key) for key in batch.keys())}\\n'",
            "    '    for key in (\"token\", \"sample_idx\", \"scene_token\", \"frame_idx\", \"lidar_token\", \"location\", \"img_metas\"):\\n'",
            "    '        if key in batch:\\n'",
            "    '            summary[key] = _safe_leaf(batch[key])\\n'",
            "    '    tensor_keys = {}\\n'",
            "    '    for key, value in batch.items():\\n'",
            "    '        value = _unwrap(value)\\n'",
            "    '        if hasattr(value, \"detach\"):\\n'",
            "    '            tensor_keys[str(key)] = _tensor_summary(value)\\n'",
            "    '    if tensor_keys:\\n'",
            "    '        summary[\"tensor_keys\"] = tensor_keys\\n'",
            "    '    return summary\\n'",
            "    '\\n'",
            "    'def _write_failure_artifact(runner, name, value):\\n'",
            "    '    work_dir = Path(os.environ.get(\"WORK_DIR\", getattr(runner, \"work_dir\", \".\")))\\n'",
            "    '    payload = {\\n'",
            "    '        \"iter\": int(getattr(runner, \"iter\", -1)) + 1,\\n'",
            "    '        \"loss_name\": name,\\n'",
            "    '        \"loss_value\": str(value),\\n'",
            "    '        \"batch\": _batch_summary(runner),\\n'",
            "    '    }\\n'",
            "    '    path = work_dir / f\"colavla_nonfinite_iter_{payload[\\'iter\\']:06d}.json\"\\n'",
            "    '    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + \"\\\\n\", encoding=\"utf-8\")\\n'",
            "    '    print(f\"[colavla-error] wrote non-finite debug artifact: {path}\", flush=True)\\n'",
            "    '\\n'",
            "    'def _is_finite(value):\\n'",
            "    '    if isinstance(value, (int, float)):\\n'",
            "    '        return math.isfinite(float(value))\\n'",
            "    '    if hasattr(value, \"detach\"):\\n'",
            "    '        return bool(torch.isfinite(value.detach()).all().cpu())\\n'",
            "    '    return True\\n'",
            "    '\\n'",
            "    '@HOOKS.register_module()\\n'",
            "    'class StarVLAFiniteLossHook(Hook):\\n'",
            "    '    def after_train_iter(self, runner):\\n'",
            "    '        outputs = getattr(runner, \"outputs\", None) or {}\\n'",
            "    '        checks = []\\n'",
            "    '        if isinstance(outputs, dict):\\n'",
            "    '            if \"loss\" in outputs:\\n'",
            "    '                checks.append((\"loss\", outputs[\"loss\"]))\\n'",
            "    '            log_vars = outputs.get(\"log_vars\", {})\\n'",
            "    '            if isinstance(log_vars, dict):\\n'",
            "    '                for key, value in log_vars.items():\\n'",
            "    '                    if key == \"loss\" or key.startswith(\"loss\") or \".loss\" in key:\\n'",
            "    '                        checks.append((f\"log_vars.{key}\", value))\\n'",
            "    '        for name, value in checks:\\n'",
            "    '            if not _is_finite(value):\\n'",
            "    '                _write_failure_artifact(runner, name, value)\\n'",
            "    '                raise FloatingPointError(f\"[colavla-error] non-finite loss detected at iter {runner.iter + 1}: {name}={value}\")\\n',",
            "    encoding='utf-8',",
            ")",
            "print('[colavla-gate] wrote runtime debug and finite-loss shims', shim_dir, flush=True)",
            "PY",
        ]
    )


def _patch_mmcv_checkpoint_state_dict_precedence(label: str) -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import os",
            "from pathlib import Path",
            "",
            f"label = {label!r}",
            "path = Path(os.environ['MMLAB_ROOT']) / 'mmcv-1.7.2/mmcv/runner/checkpoint.py'",
            "text = path.read_text(encoding='utf-8')",
            "broken_decorator = (",
            "    \"    @classmethod\\n\"",
            "    \"    # StarVLA checkpoint state_dict precedence compatibility.\\n\"",
            "    \"def load_checkpoint(\\n\"",
            ")",
            "fixed_decorator = (",
            "    \"    # StarVLA checkpoint state_dict precedence compatibility.\\n\"",
            "    \"    @classmethod\\n\"",
            "    \"    def load_checkpoint(\\n\"",
            ")",
            "if broken_decorator in text:",
            "    text = text.replace(broken_decorator, fixed_decorator, 1)",
            "old = (",
            "    \"    # get state_dict from checkpoint\\n\"",
            "    \"    if 'state_dict' in checkpoint:\\n\"",
            "    \"        state_dict = checkpoint['state_dict']\\n\"",
            "    \"    else:\\n\"",
            "    \"        state_dict = checkpoint\\n\"",
            "    \"\\n\"",
            "    \"    if 'module' in checkpoint:\\n\"",
            "    \"        state_dict = checkpoint['module']\\n\"",
            "    \"    else:\\n\"",
            "    \"        state_dict = checkpoint\\n\"",
            ")",
            "new = (",
            "    \"    # get state_dict from checkpoint\\n\"",
            "    \"    if 'module' in checkpoint:\\n\"",
            "    \"        state_dict = checkpoint['module']\\n\"",
            "    \"    elif 'state_dict' in checkpoint:\\n\"",
            "    \"        state_dict = checkpoint['state_dict']\\n\"",
            "    \"    else:\\n\"",
            "    \"        state_dict = checkpoint\\n\"",
            ")",
            "already_correct = new in text",
            "if not already_correct:",
            "    if old not in text:",
            "        raise SystemExit(f'[{label}-error] mmcv checkpoint state_dict patch marker not found')",
            "    text = text.replace(old, new, 1)",
            "if 'StarVLA checkpoint state_dict precedence compatibility' not in text:",
            "    text = text.replace(",
            "        '    @classmethod\\n    def load_checkpoint(\\n',",
            "        '    # StarVLA checkpoint state_dict precedence compatibility.\\n    @classmethod\\n    def load_checkpoint(\\n',",
            "        1,",
            "    )",
            "path.write_text(text, encoding='utf-8')",
            "print(f'[{label}-gate] patched mmcv checkpoint state_dict precedence', flush=True)",
            "PY",
        ]
    )


def _patch_mmcv_optional_ops_guard(label: str) -> str:
    """Patch MMCV imports so missing optional C++ ops fail only if called.

    MMCV's training bootstrap also calls metadata helpers from ``mmcv._ext``
    through ``collect_env``. Those helpers do not affect model execution, so
    the runtime overlay returns a visible ``unavailable`` marker for them while
    keeping real C++/CUDA ops strict.
    """

    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import os",
            "from pathlib import Path",
            "",
            f"label = {label!r}",
            "path = Path(os.environ['MMLAB_ROOT']) / 'mmcv-1.7.2/mmcv/utils/ext_loader.py'",
            "text = path.read_text(encoding='utf-8')",
            "marker = '# StarVLA optional mmcv._ext fallback guard.'",
            "old_helper = (",
            "    marker + '\\n'",
            "    'def _starvla_missing_ext_module(name, funcs, error):\\n'",
            "    '    ExtModule = namedtuple(\"ExtModule\", funcs)\\n'",
            "    '    def _make_fake_func(func_name):\\n'",
            "    '        def _fake_func(*args, **kwargs):\\n'",
            "    '            raise RuntimeError(\\n'",
            "    '                f\"mmcv optional op {func_name} from {name} is unavailable: {error}\"\\n'",
            "    '            ) from error\\n'",
            "    '        return _fake_func\\n'",
            "    '    return ExtModule(*[_make_fake_func(func) for func in funcs])\\n\\n'",
            ")",
            "new_helper = (",
            "    marker + '\\n'",
            "    'def _starvla_missing_ext_module(name, funcs, error):\\n'",
            "    '    ExtModule = namedtuple(\"ExtModule\", funcs)\\n'",
            "    '    metadata_funcs = {\"get_compiler_version\", \"get_compiling_cuda_version\"}\\n'",
            "    '    def _make_fake_func(func_name):\\n'",
            "    '        def _fake_func(*args, **kwargs):\\n'",
            "    '            if name == \"_ext\" and func_name in metadata_funcs:\\n'",
            "    '                return f\"unavailable ({error})\"\\n'",
            "    '            raise RuntimeError(\\n'",
            "    '                f\"mmcv optional op {func_name} from {name} is unavailable: {error}\"\\n'",
            "    '            ) from error\\n'",
            "    '        return _fake_func\\n'",
            "    '    return ExtModule(*[_make_fake_func(func) for func in funcs])\\n\\n'",
            ")",
            "if marker not in text:",
            "    helper_marker = \"\\nif torch.__version__ != 'parrots':\\n\"",
            "    if helper_marker not in text:",
            "        raise SystemExit(f'[{label}-error] mmcv ext_loader helper marker not found')",
            "    text = text.replace(helper_marker, '\\n' + new_helper + helper_marker.lstrip('\\n'), 1)",
            "elif new_helper not in text:",
            "    if old_helper not in text:",
            "        raise SystemExit(f'[{label}-error] mmcv ext_loader helper marker not found for update')",
            "    text = text.replace(old_helper, new_helper, 1)",
            "old = (",
            "    \"    def load_ext(name, funcs):\\n\"",
            "    \"        ext = importlib.import_module('mmcv.' + name)\\n\"",
            "    \"        for fun in funcs:\\n\"",
            "    \"            assert hasattr(ext, fun), f'{fun} miss in module {name}'\\n\"",
            "    \"        return ext\\n\"",
            ")",
            "new = (",
            "    \"    def load_ext(name, funcs):\\n\"",
            "    \"        try:\\n\"",
            "    \"            ext = importlib.import_module('mmcv.' + name)\\n\"",
            "    \"        except ModuleNotFoundError as exc:\\n\"",
            "    \"            if name == '_ext' and os.environ.get('STARVLA_DISABLE_MMCV_OPTIONAL_EXTS', '1') == '1':\\n\"",
            "    \"                warnings.warn(f'StarVLA treating missing mmcv.{name} as optional until an op is called: {exc}')\\n\"",
            "    \"                return _starvla_missing_ext_module(name, funcs, exc)\\n\"",
            "    \"            raise\\n\"",
            "    \"        for fun in funcs:\\n\"",
            "    \"            assert hasattr(ext, fun), f'{fun} miss in module {name}'\\n\"",
            "    \"        return ext\\n\"",
            ")",
            "if new not in text:",
            "    if old not in text:",
            "        raise SystemExit(f'[{label}-error] mmcv ext_loader load_ext marker not found')",
            "    text = text.replace(old, new, 1)",
            "path.write_text(text, encoding='utf-8')",
            "print(f'[{label}-gate] patched mmcv optional ops guard', flush=True)",
            "PY",
        ]
    )


def _patch_mmdet_focal_loss_torch_fallback() -> str:
    """Use mmdet's PyTorch focal loss when MMCV's compiled op is absent."""

    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import os",
            "from pathlib import Path",
            "",
            "if os.environ.get('STARVLA_MMCV_EXT_FOCAL_LOSS_FALLBACK', '1') != '1':",
            "    print('[mmdet-gate] keeping MMCV sigmoid_focal_loss CUDA op enabled', flush=True)",
            "    raise SystemExit(0)",
            "",
            "root = Path(os.environ['ENV']) / 'lib/python3.12/site-packages/mmdet/models/losses/focal_loss.py'",
            "path = root if root.exists() else Path(__import__('mmdet').__file__).parent / 'models/losses/focal_loss.py'",
            "text = path.read_text(encoding='utf-8')",
            "marker = '# StarVLA PPU fallback for missing MMCV focal-loss extension.'",
            "if 'import os' not in text.split('\\n', 8)[:8]:",
            "    text = text.replace('import torch\\n', 'import os\\nimport torch\\n', 1)",
            "old = (",
            "    \"                if torch.cuda.is_available() and pred.is_cuda:\\n\"",
            "    \"                    calculate_loss_func = sigmoid_focal_loss\\n\"",
            "    \"                else:\\n\"",
            "    \"                    num_classes = pred.size(1)\\n\"",
            "    \"                    target = F.one_hot(target, num_classes=num_classes + 1)\\n\"",
            "    \"                    target = target[:, :num_classes]\\n\"",
            "    \"                    calculate_loss_func = py_sigmoid_focal_loss\\n\"",
            ")",
            "new = (",
            "    f\"                {marker}\\n\"",
            "    \"                use_mmcv_ext = (\\n\"",
            "    \"                    torch.cuda.is_available()\\n\"",
            "    \"                    and pred.is_cuda\\n\"",
            "    \"                    and os.environ.get('STARVLA_MMCV_EXT_FOCAL_LOSS_FALLBACK', '1') != '1'\\n\"",
            "    \"                )\\n\"",
            "    \"                if use_mmcv_ext:\\n\"",
            "    \"                    calculate_loss_func = sigmoid_focal_loss\\n\"",
            "    \"                else:\\n\"",
            "    \"                    if target.dim() == 1:\\n\"",
            "    \"                        num_classes = pred.size(1)\\n\"",
            "    \"                        target = F.one_hot(target, num_classes=num_classes + 1)\\n\"",
            "    \"                        target = target[:, :num_classes]\\n\"",
            "    \"                    calculate_loss_func = py_sigmoid_focal_loss\\n\"",
            ")",
            "if marker not in text:",
            "    if old not in text:",
            "        raise SystemExit('[mmdet-error] focal loss CUDA branch marker not found')",
            "    text = text.replace(old, new, 1)",
            "path.write_text(text, encoding='utf-8')",
            "print('[mmdet-gate] patched focal loss PyTorch fallback for missing mmcv._ext', flush=True)",
            "PY",
        ]
    )


def _patch_colavla_disable_flash_attention() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import os",
            "from pathlib import Path",
            "",
            "if os.environ.get('STARVLA_COLAVLA_DISABLE_FLASH_ATTN', '1') != '1':",
            "    print('[colavla-gate] keeping upstream flash-attn paths enabled', flush=True)",
            "    raise SystemExit(0)",
            "",
            "attention_path = Path('projects/mmdet3d_plugin/models/utils/attention.py')",
            "attention_text = attention_path.read_text(encoding='utf-8')",
            "old_attention = (",
            "    'from flash_attn.flash_attn_interface import flash_attn_varlen_kvpacked_func\\n'",
            "    'from flash_attn.bert_padding import unpad_input, pad_input, index_first_axis\\n'",
            ")",
            "new_attention = (",
            "    'import os as _starvla_os\\n'",
            "    'try:\\n'",
            "    '    if _starvla_os.environ.get(\"STARVLA_COLAVLA_DISABLE_FLASH_ATTN\", \"1\") == \"1\":\\n'",
            "    '        raise ImportError(\"StarVLA PPU compatibility disables flash-attn import in attention.py\")\\n'",
            "    '    from flash_attn.flash_attn_interface import flash_attn_varlen_kvpacked_func\\n'",
            "    '    from flash_attn.bert_padding import unpad_input, pad_input, index_first_axis\\n'",
            "    'except Exception as exc:  # StarVLA PPU compatibility: config disables FlashMHA.\\n'",
            "    '    flash_attn_varlen_kvpacked_func = None\\n'",
            "    '    unpad_input = pad_input = index_first_axis = None\\n'",
            "    '    print(f\\\"[colavla-gate] flash-attn import disabled or unavailable: {exc}\\\", flush=True)\\n'",
            ")",
            "old_patched_attention = (",
            "    'try:\\n'",
            "    '    from flash_attn.flash_attn_interface import flash_attn_varlen_kvpacked_func\\n'",
            "    '    from flash_attn.bert_padding import unpad_input, pad_input, index_first_axis\\n'",
            "    'except Exception as exc:  # StarVLA PPU compatibility: config disables FlashMHA.\\n'",
            "    '    flash_attn_varlen_kvpacked_func = None\\n'",
            "    '    unpad_input = pad_input = index_first_axis = None\\n'",
            "    '    print(f\\\"[colavla-gate] flash-attn import disabled or unavailable: {exc}\\\", flush=True)\\n'",
            ")",
            "if 'StarVLA PPU compatibility disables flash-attn import in attention.py' not in attention_text:",
            "    if old_attention not in attention_text:",
            "        if old_patched_attention not in attention_text:",
            "            raise SystemExit('[colavla-error] flash-attn import marker not found in attention.py')",
            "        attention_text = attention_text.replace(old_patched_attention, new_attention, 1)",
            "    else:",
            "        attention_text = attention_text.replace(old_attention, new_attention, 1)",
            "    attention_path.write_text(attention_text, encoding='utf-8')",
            "",
            "llava_path = Path('projects/mmdet3d_plugin/models/dense_heads/llava_llama.py')",
            "llava_text = llava_path.read_text(encoding='utf-8')",
            "old_llava = (",
            "    'try:\\n'",
            "    '    from flash_attn import flash_attn_func\\n\\n'",
            "    '    FLASH_ATTN_AVAILABLE = True\\n'",
            "    '    logger.info(\"Flash Attention is available and can be used with FLASHUSE=1\")\\n'",
            "    'except ImportError:\\n'",
            "    '    logger.warning(\\n'",
            "    '        \"Flash Attention is not available. Install with: pip install flash-attn\"\\n'",
            "    '    )\\n'",
            "    '    flash_attn_func = None\\n'",
            ")",
            "new_llava = (",
            "    'try:\\n'",
            "    '    if __import__(\"os\").environ.get(\"STARVLA_COLAVLA_DISABLE_FLASH_ATTN\", \"1\") == \"1\":\\n'",
            "    '        raise ImportError(\"StarVLA PPU compatibility disables flash-attn\")\\n'",
            "    '    from flash_attn import flash_attn_func\\n\\n'",
            "    '    FLASH_ATTN_AVAILABLE = True\\n'",
            "    '    logger.info(\"Flash Attention is available and can be used with FLASHUSE=1\")\\n'",
            "    'except ImportError:\\n'",
            "    '    logger.warning(\\n'",
            "    '        \"Flash Attention is not available or disabled. Falling back to standard attention.\"\\n'",
            "    '    )\\n'",
            "    '    flash_attn_func = None\\n'",
            ")",
            "if 'StarVLA PPU compatibility disables flash-attn' not in llava_text:",
            "    if old_llava not in llava_text:",
            "        raise SystemExit('[colavla-error] flash-attn import marker not found in llava_llama.py')",
            "    llava_path.write_text(llava_text.replace(old_llava, new_llava, 1), encoding='utf-8')",
            "",
            "flash_callsite_paths = [",
            "    Path('projects/mmdet3d_plugin/models/dense_heads/planning_head.py'),",
            "    Path('projects/mmdet3d_plugin/models/backbones/eva_vit.py'),",
            "    Path('projects/mmdet3d_plugin/models/utils/petr_transformer.py'),",
            "]",
            "for callsite_path in flash_callsite_paths:",
            "    callsite_text = callsite_path.read_text(encoding='utf-8')",
            "    callsite_marker = '# StarVLA PPU compatibility disables upstream flash_attn=True call sites.'",
            "    if callsite_marker not in callsite_text:",
            "        patched = callsite_text.replace('flash_attn=True', 'flash_attn=False')",
            "        if patched == callsite_text:",
            "            print(f'[colavla-gate] no flash_attn=True call sites in {callsite_path}', flush=True)",
            "        else:",
            "            callsite_path.write_text(callsite_marker + '\\n' + patched, encoding='utf-8')",
            "print('[colavla-gate] patched flash-attn PPU compatibility overlay', flush=True)",
            "PY",
        ]
    )


def _patch_colavla_trace_load_model() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "misc_path = Path('projects/mmdet3d_plugin/models/utils/misc.py')",
            "text = misc_path.read_text(encoding='utf-8')",
            "marker = '# StarVLA PPU load_model stage trace.'",
            "if marker not in text:",
            "    text = text.replace('import torch\\n', 'import torch\\nimport os\\n', 1)",
            "    helper = (",
            "        marker + '\\n'",
            "        'def _starvla_colavla_trace(stage):\\n'",
            "        '    if os.environ.get(\"STARVLA_COLAVLA_TRACE_LOAD_MODEL\", \"1\") == \"1\":\\n'",
            "        '        print(f\"[colavla-gate] load_model stage {stage}\", flush=True)\\n\\n'",
            "    )",
            "    if 'from peft import LoraConfig, get_peft_model\\n' not in text:",
            "        raise SystemExit('[colavla-error] peft import marker not found for load_model trace')",
            "    text = text.replace('from peft import LoraConfig, get_peft_model\\n', helper + 'from peft import LoraConfig, get_peft_model\\n', 1)",
            "    text = text.replace(",
            "        'def load_model(base_model, use_lora, frozen, finetune_emb=False, new_token_ids=None,alpha=16,r=16,task_type=\"CAUSAL_LM\",use_double_lora=False):\\n\\n    # import pdb; pdb.set_trace()\\n',",
            "        'def load_model(base_model, use_lora, frozen, finetune_emb=False, new_token_ids=None,alpha=16,r=16,task_type=\"CAUSAL_LM\",use_double_lora=False):\\n\\n    _starvla_colavla_trace(f\"enter base_model={base_model} use_lora={use_lora} frozen={frozen}\")\\n    # import pdb; pdb.set_trace()\\n',",
            "        1,",
            "    )",
            "    text = text.replace(",
            "        \"            model = LlavaLlamaForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map='cpu')\\n            model.gradient_checkpointing_enable()\",",
            "        \"            _starvla_colavla_trace('before llava from_pretrained fp16')\\n            model = LlavaLlamaForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map='cpu')\\n            _starvla_colavla_trace('after llava from_pretrained fp16')\\n            model.gradient_checkpointing_enable()\\n            _starvla_colavla_trace('after gradient_checkpointing_enable fp16')\",",
            "        1,",
            "    )",
            "    text = text.replace(",
            "        \"            model = LlavaLlamaForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32, device_map='cpu')\\n        model.gradient_checkpointing_enable()\",",
            "        \"            _starvla_colavla_trace('before llava from_pretrained fp32')\\n        model = LlavaLlamaForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32, device_map='cpu')\\n        _starvla_colavla_trace('after llava from_pretrained fp32')\\n        model.gradient_checkpointing_enable()\\n        _starvla_colavla_trace('after gradient_checkpointing_enable fp32')\",",
            "        1,",
            "    )",
            "    text = text.replace(",
            "        '            model = get_peft_model(model, peft_config)\\n\\n            for param in filter(lambda p: p.requires_grad,model.parameters()):',",
            "        '            _starvla_colavla_trace(\"before get_peft_model\")\\n            model = get_peft_model(model, peft_config)\\n            _starvla_colavla_trace(\"after get_peft_model\")\\n\\n            for param in filter(lambda p: p.requires_grad,model.parameters()):',",
            "        1,",
            "    )",
            "    text = text.replace(",
            "        '            for param in filter(lambda p: p.requires_grad,model.parameters()):\\n                param.data = param.data.to(torch.float32)\\n               \\n    return model',",
            "        '            for param in filter(lambda p: p.requires_grad,model.parameters()):\\n                param.data = param.data.to(torch.float32)\\n            _starvla_colavla_trace(\"after trainable params fp32 cast\")\\n               \\n    _starvla_colavla_trace(\"return\")\\n    return model',",
            "        1,",
            "    )",
            "    misc_path.write_text(text, encoding='utf-8')",
            "print('[colavla-gate] patched load_model stage trace', flush=True)",
            "PY",
        ]
    )


def _patch_colavla_llama_attention_mask_compat() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('projects/mmdet3d_plugin/models/dense_heads/llava_llama.py')",
            "text = path.read_text(encoding='utf-8')",
            "old_mask = (",
            "    '        if attention_mask.dim() == 4:\\n'",
            "    '            # expand 4-D mask:\\n'",
            "    '            # ― bool True visible -> 0 / -inf additive mask\\n'",
            "    '            # ― float/half default additive mask\\n'",
            "    '            if attention_mask.dtype == torch.bool:\\n'",
            "    '                attn_dtype = inputs_embeds.dtype\\n'",
            "    '                attention_mask = attention_mask.to(attn_dtype)\\n'",
            "    '                # True → 0.0   False → -inf\\n'",
            "    '                attention_mask = (1.0 - attention_mask) * torch.finfo(attn_dtype).min\\n'",
            "    '            # device dtype\\n'",
            "    '            attention_mask = attention_mask.to(\\n'",
            "    '                device=inputs_embeds.device, dtype=inputs_embeds.dtype\\n'",
            "    '            )\\n'",
            "    '            combined_attention_mask = attention_mask  # shape\\n'",
            "    '        else:\\n'",
            "    '            # 2-D bool → causal + padding mask\\n'",
            "    '            combined_attention_mask = self._prepare_decoder_attention_mask(\\n'",
            "    '                attention_mask,\\n'",
            "    '                (batch_size, seq_length),\\n'",
            "    '                inputs_embeds,\\n'",
            "    '                past_key_values_length,\\n'",
            "    '            )\\n'",
            ")",
            "new_mask = (",
            "    '        starvla_cache_position = None\\n'",
            "    '        starvla_position_embeddings = None\\n'",
            "    '        if attention_mask.dim() == 4:\\n'",
            "    '            # expand 4-D mask:\\n'",
            "    '            # bool True visible -> 0 / -inf additive mask\\n'",
            "    '            # float/half default additive mask\\n'",
            "    '            if attention_mask.dtype == torch.bool:\\n'",
            "    '                attn_dtype = inputs_embeds.dtype\\n'",
            "    '                attention_mask = attention_mask.to(attn_dtype)\\n'",
            "    '                attention_mask = (1.0 - attention_mask) * torch.finfo(attn_dtype).min\\n'",
            "    '            attention_mask = attention_mask.to(\\n'",
            "    '                device=inputs_embeds.device, dtype=inputs_embeds.dtype\\n'",
            "    '            )\\n'",
            "    '            combined_attention_mask = attention_mask\\n'",
            "    '        else:\\n'",
            "    '            if hasattr(self, \"_prepare_decoder_attention_mask\"):\\n'",
            "    '                combined_attention_mask = self._prepare_decoder_attention_mask(\\n'",
            "    '                    attention_mask,\\n'",
            "    '                    (batch_size, seq_length),\\n'",
            "    '                    inputs_embeds,\\n'",
            "    '                    past_key_values_length,\\n'",
            "    '                )\\n'",
            "    '            elif hasattr(self, \"_update_causal_mask\"):\\n'",
            "    '                starvla_cache_position = torch.arange(\\n'",
            "    '                    past_key_values_length,\\n'",
            "    '                    past_key_values_length + seq_length,\\n'",
            "    '                    dtype=torch.long,\\n'",
            "    '                    device=inputs_embeds.device,\\n'",
            "    '                )\\n'",
            "    '                combined_attention_mask = self._update_causal_mask(\\n'",
            "    '                    attention_mask,\\n'",
            "    '                    inputs_embeds,\\n'",
            "    '                    starvla_cache_position,\\n'",
            "    '                    past_key_values,\\n'",
            "    '                    output_attentions,\\n'",
            "    '                )\\n'",
            "    '                starvla_position_embeddings = self.rotary_emb(\\n'",
            "    '                    inputs_embeds, position_ids\\n'",
            "    '                )\\n'",
            "    '            else:\\n'",
            "    '                from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask\\n'",
            "    '                combined_attention_mask = _prepare_4d_causal_attention_mask(\\n'",
            "    '                    attention_mask,\\n'",
            "    '                    (batch_size, seq_length),\\n'",
            "    '                    inputs_embeds=inputs_embeds,\\n'",
            "    '                    past_key_values_length=past_key_values_length,\\n'",
            "    '                )\\n'",
            ")",
            "old_custom = (",
            "    '                def custom_forward(*inputs):\\n'",
            "    '                    return decoder_layer(*inputs, output_attentions, None)\\n'",
            ")",
            "new_custom = (",
            "    '                def custom_forward(hidden_states, attention_mask, position_ids, past_key_value):\\n'",
            "    '                    if starvla_position_embeddings is None:\\n'",
            "    '                        return decoder_layer(\\n'",
            "    '                            hidden_states,\\n'",
            "    '                            attention_mask=attention_mask,\\n'",
            "    '                            position_ids=position_ids,\\n'",
            "    '                            past_key_value=past_key_value,\\n'",
            "    '                            output_attentions=output_attentions,\\n'",
            "    '                            use_cache=False,\\n'",
            "    '                            cache_position=starvla_cache_position,\\n'",
            "    '                        )\\n'",
            "    '                    return decoder_layer(\\n'",
            "    '                        hidden_states,\\n'",
            "    '                        attention_mask=attention_mask,\\n'",
            "    '                        position_ids=position_ids,\\n'",
            "    '                        past_key_value=past_key_value,\\n'",
            "    '                        use_cache=False,\\n'",
            "    '                        output_attentions=output_attentions,\\n'",
            "    '                        cache_position=starvla_cache_position,\\n'",
            "    '                        position_embeddings=starvla_position_embeddings,\\n'",
            "    '                    )\\n'",
            ")",
            "old_normal = (",
            "    '                layer_outputs = decoder_layer(\\n'",
            "    '                    hidden_states,\\n'",
            "    '                    attention_mask=combined_attention_mask,\\n'",
            "    '                    position_ids=position_ids,\\n'",
            "    '                    past_key_value=past_key_value,\\n'",
            "    '                    output_attentions=output_attentions,\\n'",
            "    '                    use_cache=use_cache,\\n'",
            "    '                )\\n'",
            ")",
            "new_normal = (",
            "    '                kwargs = dict(\\n'",
            "    '                    attention_mask=combined_attention_mask,\\n'",
            "    '                    position_ids=position_ids,\\n'",
            "    '                    output_attentions=output_attentions,\\n'",
            "    '                    use_cache=use_cache,\\n'",
            "    '                )\\n'",
            "    '                if starvla_position_embeddings is None:\\n'",
            "    '                    kwargs[\"past_key_value\"] = past_key_value\\n'",
            "    '                else:\\n'",
            "    '                    kwargs[\"past_key_value\"] = past_key_value\\n'",
            "    '                    kwargs[\"position_embeddings\"] = starvla_position_embeddings\\n'",
            "    '                kwargs[\"cache_position\"] = starvla_cache_position\\n'",
            "    '                layer_outputs = decoder_layer(hidden_states, **kwargs)\\n'",
            ")",
            "old_hidden = (",
            "    '            hidden_states = layer_outputs[0]\\n'",
            "    '            hidden_states = torch.nan_to_num(\\n'",
            ")",
            "new_hidden = (",
            "    '            hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs\\n'",
            "    '            hidden_states = torch.nan_to_num(\\n'",
            ")",
            "old_cache = (",
            "    '            if use_cache:\\n'",
            "    '                next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)\\n'",
            "    '            if output_attentions:\\n'",
            "    '                all_self_attns += (layer_outputs[1],)\\n'",
            ")",
            "new_cache = (",
            "    '            if isinstance(layer_outputs, tuple):\\n'",
            "    '                if use_cache and len(layer_outputs) > (2 if output_attentions else 1):\\n'",
            "    '                    next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)\\n'",
            "    '                if output_attentions and len(layer_outputs) > 1:\\n'",
            "    '                    all_self_attns += (layer_outputs[1],)\\n'",
            ")",
            "bad_import = 'from transformers.models.llama.modeling_llama import create_causal_mask'",
            "position_fallback = (",
            "    '        if starvla_position_embeddings is None and hasattr(self, \"rotary_emb\"):\\n'",
            "    '            starvla_position_embeddings = self.rotary_emb(\\n'",
            "    '                inputs_embeds, position_ids\\n'",
            "    '            )\\n'",
            ")",
            "legacy_custom = (",
            "    '                def custom_forward(hidden_states, attention_mask, position_ids, past_key_value):\\n'",
            "    '                    if starvla_position_embeddings is None:\\n'",
            "    '                        return decoder_layer(hidden_states, attention_mask, position_ids, past_key_value)\\n'",
            "    '                    return decoder_layer(\\n'",
            "    '                        hidden_states,\\n'",
            "    '                        attention_mask=attention_mask,\\n'",
            "    '                        position_ids=position_ids,\\n'",
            "    '                        past_key_values=past_key_value,\\n'",
            "    '                        use_cache=False,\\n'",
            "    '                        position_embeddings=starvla_position_embeddings,\\n'",
            "    '                    )\\n'",
            ")",
            "corrupt_custom = (",
            "    '                def custom_forward(hidden_states, attention_mask, position_ids, past_key_value):\\n'",
            "    '                    if starvla_position_embeddings is None:\\n'",
            "    '                        \\n'",
            "    '                    return decoder_layer(\\n'",
            "    '                        hidden_states,\\n'",
            "    '                        attention_mask=attention_mask,\\n'",
            "    '                        position_ids=position_ids,\\n'",
            "    '                        past_key_value=past_key_value,\\n'",
            "    '                        use_cache=False,\\n'",
            "    '                        position_embeddings=starvla_position_embeddings,\\n'",
            "    '                    )\\n'",
            ")",
            "replacements = [(old_mask, new_mask), (old_custom, new_custom), (old_normal, new_normal), (old_hidden, new_hidden), (old_cache, new_cache)]",
            "needs_patch = (",
            "    'StarVLA LLaMA causal-mask compatibility v3' not in text",
            "    or bad_import in text",
            "    or 'past_key_values=past_key_value' in text",
            "    or corrupt_custom in text",
            "    or legacy_custom in text",
            "    or position_fallback not in text",
            ")",
            "if needs_patch:",
            "    applied = False",
            "    for old, new in replacements:",
            "        if old in text:",
            "            text = text.replace(old, new, 1)",
            "            applied = True",
            "    if bad_import in text:",
            "        if '        starvla_cache_position = None\\n' not in text:",
            "            text = text.replace('        starvla_position_embeddings = None\\n', '        starvla_cache_position = None\\n        starvla_position_embeddings = None\\n', 1)",
            "        legacy_create = (",
            "            '            else:\\n'",
            "            '                from transformers.models.llama.modeling_llama import create_causal_mask\\n'",
            "            '                combined_attention_mask = create_causal_mask(\\n'",
            "            '                    config=self.config,\\n'",
            "            '                    inputs_embeds=inputs_embeds,\\n'",
            "            '                    attention_mask=attention_mask,\\n'",
            "            '                    past_key_values=past_key_values,\\n'",
            "            '                    position_ids=position_ids,\\n'",
            "            '                )\\n'",
            "            '                starvla_position_embeddings = self.rotary_emb(\\n'",
            "            '                    inputs_embeds, position_ids=position_ids\\n'",
            "            '                )\\n'",
            "        )",
            "        replacement_create = (",
            "            '            elif hasattr(self, \"_update_causal_mask\"):\\n'",
            "            '                starvla_cache_position = torch.arange(\\n'",
            "            '                    past_key_values_length,\\n'",
            "            '                    past_key_values_length + seq_length,\\n'",
            "            '                    dtype=torch.long,\\n'",
            "            '                    device=inputs_embeds.device,\\n'",
            "            '                )\\n'",
            "            '                combined_attention_mask = self._update_causal_mask(\\n'",
            "            '                    attention_mask,\\n'",
            "            '                    inputs_embeds,\\n'",
            "            '                    starvla_cache_position,\\n'",
            "            '                    past_key_values,\\n'",
            "            '                    output_attentions,\\n'",
            "            '                )\\n'",
            "            '                starvla_position_embeddings = self.rotary_emb(\\n'",
            "            '                    inputs_embeds, position_ids\\n'",
            "            '                )\\n'",
            "            '            else:\\n'",
            "            '                from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask\\n'",
            "            '                combined_attention_mask = _prepare_4d_causal_attention_mask(\\n'",
            "            '                    attention_mask,\\n'",
            "            '                    (batch_size, seq_length),\\n'",
            "            '                    inputs_embeds=inputs_embeds,\\n'",
            "            '                    past_key_values_length=past_key_values_length,\\n'",
            "            '                )\\n'",
            "        )",
            "        if legacy_create not in text:",
            "            raise SystemExit('[colavla-error] legacy create_causal_mask block not found')",
            "        text = text.replace(legacy_create, replacement_create, 1)",
            "        applied = True",
            "    for custom_block in (legacy_custom, corrupt_custom):",
            "        if custom_block in text:",
            "            text = text.replace(custom_block, new_custom, 1)",
            "            applied = True",
            "    if 'past_key_values=past_key_value' in text:",
            "        text = text.replace('past_key_values=past_key_value', 'past_key_value=past_key_value')",
            "        applied = True",
            "    if 'kwargs[\"cache_position\"] = starvla_cache_position\\n                layer_outputs = decoder_layer(hidden_states, **kwargs)' not in text and '                layer_outputs = decoder_layer(hidden_states, **kwargs)\\n' in text:",
            "        text = text.replace('                layer_outputs = decoder_layer(hidden_states, **kwargs)\\n', '                kwargs[\"cache_position\"] = starvla_cache_position\\n                layer_outputs = decoder_layer(hidden_states, **kwargs)\\n', 1)",
            "        applied = True",
            "    if position_fallback not in text:",
            "        text = text.replace('        # **** `attention_mask` `combined_attention_mask`\\n', position_fallback + '\\n        # **** `attention_mask` `combined_attention_mask`\\n', 1)",
            "        applied = True",
            "    if not applied:",
            "        raise SystemExit('[colavla-error] llama attention-mask compatibility marker not found')",
            "    if 'StarVLA LLaMA causal-mask compatibility v3' not in text:",
            "        text = '# StarVLA LLaMA causal-mask compatibility v3.\\n' + text",
            "    path.write_text(text, encoding='utf-8')",
            "print('[colavla-gate] patched LLaMA attention-mask compatibility', flush=True)",
            "PY",
        ]
    )


def _patch_colavla_disable_optional_cuda_extensions() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "misc_path = Path('projects/mmdet3d_plugin/models/utils/misc.py')",
            "text = misc_path.read_text(encoding='utf-8')",
            "marker = '# StarVLA PPU optional CUDA extension guard.'",
            "if marker not in text:",
            "    if 'import os\\n' not in text:",
            "        text = text.replace('import torch\\n', 'import torch\\nimport os\\n', 1)",
            "    if 'import sys\\n' not in text:",
            "        text = text.replace('import os\\n', 'import os\\nimport sys\\n', 1)",
            "    helper = (",
            "        marker + '\\n'",
            "        'def _starvla_colavla_disable_optional_cuda_extensions():\\n'",
            "        '    if os.environ.get(\"STARVLA_COLAVLA_DISABLE_OPTIONAL_CUDA_EXTS\", \"1\") != \"1\":\\n'",
            "        '        return\\n'",
            "        '    sys.modules[\"bitsandbytes\"] = None\\n'",
            "        '    try:\\n'",
            "        '        import peft.import_utils as _starvla_peft_import_utils\\n'",
            "        '        for _name in (\"is_bnb_available\", \"is_bnb_4bit_available\"):\\n'",
            "        '            _fn = getattr(_starvla_peft_import_utils, _name, None)\\n'",
            "        '            if hasattr(_fn, \"cache_clear\"):\\n'",
            "        '                _fn.cache_clear()\\n'",
            "        '        _starvla_peft_import_utils.is_bnb_available = lambda: False\\n'",
            "        '        _starvla_peft_import_utils.is_bnb_4bit_available = lambda: False\\n'",
            "        '    except Exception as exc:\\n'",
            "        '        print(f\"[colavla-gate] PEFT bnb import_utils guard skipped: {exc}\", flush=True)\\n'",
            "        '    try:\\n'",
            "        '        import peft.tuners.lora.model as _starvla_lora_model\\n'",
            "        '        _starvla_lora_model.is_bnb_available = lambda: False\\n'",
            "        '        _starvla_lora_model.is_bnb_4bit_available = lambda: False\\n'",
            "        '    except Exception as exc:\\n'",
            "        '        print(f\"[colavla-gate] PEFT LoRA bnb guard skipped: {exc}\", flush=True)\\n'",
            "        '    print(\"[colavla-gate] disabled PEFT bitsandbytes CUDA extension path\", flush=True)\\n\\n'",
            "    )",
            "    if 'from peft import LoraConfig, get_peft_model\\n' not in text:",
            "        raise SystemExit('[colavla-error] peft import marker not found for optional CUDA extension guard')",
            "    text = text.replace('from peft import LoraConfig, get_peft_model\\n', helper + 'from peft import LoraConfig, get_peft_model\\n', 1)",
            "if '_starvla_colavla_disable_optional_cuda_extensions()\\n            model = get_peft_model(model, peft_config)' not in text:",
            "    if '_starvla_colavla_trace(\"before get_peft_model\")\\n            model = get_peft_model(model, peft_config)' in text:",
            "        text = text.replace(",
            "            '_starvla_colavla_trace(\"before get_peft_model\")\\n            model = get_peft_model(model, peft_config)',",
            "            '_starvla_colavla_trace(\"before get_peft_model\")\\n            _starvla_colavla_disable_optional_cuda_extensions()\\n            model = get_peft_model(model, peft_config)',",
            "            1,",
            "        )",
            "    elif '            model = get_peft_model(model, peft_config)\\n' in text:",
            "        text = text.replace(",
            "            '            model = get_peft_model(model, peft_config)\\n',",
            "            '            _starvla_colavla_disable_optional_cuda_extensions()\\n            model = get_peft_model(model, peft_config)\\n',",
            "            1,",
            "        )",
            "    else:",
            "        raise SystemExit('[colavla-error] get_peft_model marker not found for optional CUDA extension guard')",
            "misc_path.write_text(text, encoding='utf-8')",
            "print('[colavla-gate] patched optional CUDA extension guard', flush=True)",
            "PY",
        ]
    )


def _patch_mmdet3d_numpy_bool_alias() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import os",
            "from pathlib import Path",
            "",
            "mmdet3d_root = Path(os.environ['MMLAB_ROOT']) / 'mmdetection3d-1.0.0rc6'",
            "targets = [mmdet3d_root / 'mmdet3d/datasets/pipelines/transforms_3d.py']",
            "for target in targets:",
            "    text = target.read_text(encoding='utf-8')",
            "    marker = '# StarVLA Py3.12 NumPy bool alias patch.'",
            "    if marker not in text:",
            "        patched = text.replace('np.bool)', 'np.bool_)')",
            "        patched = patched.replace('np.bool]', 'np.bool_]')",
            "        patched = patched.replace('np.bool,', 'np.bool_,')",
            "        if patched == text:",
            "            raise SystemExit(f'[mmdet3d-error] np.bool marker not found in {target}')",
            "        target.write_text(marker + '\\n' + patched, encoding='utf-8')",
            "print('[mmdet3d-gate] patched NumPy np.bool compatibility', flush=True)",
            "PY",
        ]
    )


def _patch_colavla_lazy_ipdb_import() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py')",
            "text = path.read_text(encoding='utf-8')",
            "old = (",
            "    '    def __call__(self, results):\\n'",
            "    '        import os, ipdb\\n\\n'",
            "    '        if os.getenv(\"DATA_DEBUG\") == \"1\":\\n'",
            "    '            ipdb.set_trace()\\n'",
            ")",
            "new = (",
            "    '    def __call__(self, results):\\n'",
            "    '        import os\\n\\n'",
            "    '        if os.getenv(\"DATA_DEBUG\") == \"1\":\\n'",
            "    '            import ipdb  # StarVLA lazy debug import for training workers.\\n'",
            "    '            ipdb.set_trace()\\n'",
            ")",
            "if 'StarVLA lazy debug import for training workers' not in text:",
            "    if old not in text:",
            "        raise SystemExit('[colavla-error] ipdb debug import marker not found')",
            "    text = text.replace(old, new, 1)",
            "    path.write_text(text, encoding='utf-8')",
            "print('[colavla-gate] patched lazy ipdb debug import', flush=True)",
            "PY",
        ]
    )


def _patch_colavla_lane_parameterization_ann_info_sync() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py')",
            "text = path.read_text(encoding='utf-8')",
            "old = (",
            "    '    def __call__(self, results):\\n'",
            "    '        centerlines = results[\"ann_info\"][\"lane_pts\"]\\n'",
            "    '        para_centerlines = getattr(self, self.method)(centerlines, self.n_control)\\n'",
            "    '        results[\"lane_pts\"] = para_centerlines\\n'",
            "    '        return results\\n'",
            ")",
            "new = (",
            "    '    def __call__(self, results):\\n'",
            "    '        centerlines = results[\"ann_info\"][\"lane_pts\"]\\n'",
            "    '        para_centerlines = getattr(self, self.method)(centerlines, self.n_control)\\n'",
            "    '        results[\"lane_pts\"] = para_centerlines\\n'",
            "    '        results[\"ann_info\"][\"lane_pts\"] = para_centerlines\\n'",
            "    '        return results\\n'",
            ")",
            "if 'results[\"ann_info\"][\"lane_pts\"] = para_centerlines' not in text:",
            "    if old not in text:",
            "        raise SystemExit('[colavla-error] CustomParameterizeLane ann_info sync marker not found')",
            "    text = text.replace(old, new, 1)",
            "    path.write_text(text, encoding='utf-8')",
            "print('[colavla-gate] patched lane parameterization ann_info sync', flush=True)",
            "PY",
        ]
    )


def _patch_sparseoccvla_lazy_decord_import() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import os",
            "from pathlib import Path",
            "",
            "path = Path(os.environ['INTERNVL_CODE_ROOT']) / 'internvl/train/dataset.py'",
            "text = path.read_text(encoding='utf-8')",
            "marker = 'StarVLA lazy decord import for SparseOccVLA Stage1'",
            "if marker not in text:",
            "    old = 'from decord import VideoReader\\n'",
            "    if old not in text:",
            "        raise SystemExit('[sparseoccvla-error] decord import marker not found')",
            "    lazy = (",
            "        f'# {marker}.\\n'",
            "        'VideoReader = None\\n\\n'",
            "        'def _starvla_sparseoccvla_video_reader(*args, **kwargs):\\n'",
            "        '    global VideoReader\\n'",
            "        '    if VideoReader is None:\\n'",
            "        '        try:\\n'",
            "        '            from decord import VideoReader as _VideoReader\\n'",
            "        '        except ImportError as exc:\\n'",
            "        '            raise ImportError(\\n'",
            "        '                \"decord is required only for video-backed InternVL samples; \"\\n'",
            "        '                \"SparseOccVLA Stage1 nuScenes training does not use those samples.\"\\n'",
            "        '            ) from exc\\n'",
            "        '        VideoReader = _VideoReader\\n'",
            "        '    return VideoReader(*args, **kwargs)\\n'",
            "    )",
            "    text = text.replace(old, lazy, 1)",
            "    call_marker = 'video_reader = VideoReader('",
            "    replaced = text.count(call_marker)",
            "    text = text.replace(call_marker, 'video_reader = _starvla_sparseoccvla_video_reader(')",
            "    if replaced == 0:",
            "        raise SystemExit('[sparseoccvla-error] VideoReader call marker not found')",
            "    path.write_text(text, encoding='utf-8')",
            "print('[sparseoccvla-gate] patched lazy decord import', flush=True)",
            "PY",
        ]
    )


def _patch_sparseoccvla_info_scene_names(label: str) -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "import json",
            "import os",
            "import pickle",
            "from pathlib import Path",
            "",
            f"LABEL = {label!r}",
            "scene_path = Path(os.environ['NUSCENES_ROOT']) / 'v1.0-trainval' / 'scene.json'",
            "scene_rows = json.loads(scene_path.read_text(encoding='utf-8'))",
            "scene_name_by_token = {row['token']: row['name'] for row in scene_rows}",
            "gts_root = Path('data/nuscenes/gts')",
            "for filename in ['nuscenes2d_ego_temporal_infos_train.pkl', 'nuscenes2d_ego_temporal_infos_val.pkl']:",
            "    path = Path('data/nuscenes') / filename",
            "    with path.open('rb') as handle:",
            "        payload = pickle.load(handle)",
            "    infos = payload.get('infos', payload) if isinstance(payload, dict) else payload",
            "    changed = 0",
            "    missing_scene_tokens = []",
            "    for info in infos:",
            "        if info.get('scene_name'):",
            "            continue",
            "        scene_token = info.get('scene_token')",
            "        scene_name = scene_name_by_token.get(scene_token)",
            "        if not scene_name:",
            "            missing_scene_tokens.append(scene_token)",
            "            continue",
            "        info['scene_name'] = scene_name",
            "        changed += 1",
            "    if missing_scene_tokens:",
            "        sample = ', '.join(map(str, missing_scene_tokens[:5]))",
            "        raise SystemExit(f'[{LABEL}-error] missing scene_name mapping for {len(missing_scene_tokens)} records, sample={sample}')",
            "    missing_gts = sorted({",
            "        info['scene_name'] for info in infos if not (gts_root / info['scene_name']).is_dir()",
            "    })",
            "    if missing_gts:",
            "        sample = ', '.join(missing_gts[:5])",
            "        raise SystemExit(f'[{LABEL}-error] missing Occ3D gts scene dirs for {len(missing_gts)} scenes, sample={sample}')",
            "    if changed:",
            "        tmp = path.with_suffix(path.suffix + '.tmp')",
            "        with tmp.open('wb') as handle:",
            "            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)",
            "        tmp.replace(path)",
            "    unique_scenes = len({info['scene_name'] for info in infos})",
            "    print(f'[{LABEL}-gate] scene_name patch {filename} changed={changed} unique_scenes={unique_scenes}', flush=True)",
            "PY",
        ]
    )


def _patch_sparseoccvla_config() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - "$CFG" "$PATCHED_CFG" <<\'PY\'',
            "from pathlib import Path",
            "import sys",
            "",
            "src = Path(sys.argv[1])",
            "dst = Path(sys.argv[2])",
            "text = src.read_text(encoding='utf-8')",
            "if \"num_gpus = 8\" not in text:",
            "    raise SystemExit('[sparseoccvla-error] num_gpus patch marker not found')",
            "text = text.replace(",
            "    \"num_gpus = 8\",",
            "    \"num_gpus = int(__import__('os').environ.get('STARVLA_SPARSEOCCVLA_NUM_GPUS', '8'))\",",
            "    1,",
            ")",
            "expected_load = \"load_from='ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth'\"",
            "if expected_load not in text:",
            "    raise SystemExit('[sparseoccvla-error] Stage1 cascade load_from marker not found')",
            "if \"stage1_4d_600q.pth\" in text.split(expected_load, 1)[0]:",
            "    raise SystemExit('[sparseoccvla-error] upstream Stage1 checkpoint appears before base load marker')",
            "dst.parent.mkdir(parents=True, exist_ok=True)",
            "dst.write_text(text, encoding='utf-8')",
            "evidence = __import__('os').environ.get('PATCHED_CFG_EVIDENCE')",
            "if evidence:",
            "    evidence_path = Path(evidence)",
            "    evidence_path.parent.mkdir(parents=True, exist_ok=True)",
            "    evidence_path.write_text(text, encoding='utf-8')",
            "print('[sparseoccvla-gate] patched config', dst, flush=True)",
            "PY",
        ]
    )


def _patch_sparseoccvla_stage3_config() -> str:
    return "\n".join(
        [
            '"$ENV/bin/python" - "$CFG" "$PATCHED_CFG" <<\'PY\'',
            "from pathlib import Path",
            "import sys",
            "",
            "src = Path(sys.argv[1])",
            "dst = Path(sys.argv[2])",
            "text = src.read_text(encoding='utf-8')",
            "if \"num_gpus = 8\" not in text:",
            "    raise SystemExit('[sparseoccvla-stage3-error] num_gpus patch marker not found')",
            "text = text.replace(",
            "    \"num_gpus = 8\",",
            "    \"num_gpus = int(__import__('os').environ.get('STARVLA_SPARSEOCCVLA_NUM_GPUS', '8'))\",",
            "    1,",
            ")",
            "llm_marker = \"llm_path = './ckpts/InternVL2-2B'\"",
            "if llm_marker not in text:",
            "    raise SystemExit('[sparseoccvla-stage3-error] InternVL llm_path marker not found')",
            "text = text.replace(",
            "    llm_marker,",
            "    \"llm_path = __import__('os').environ['INTERNVL_ROOT']\",",
            "    1,",
            ")",
            "stage1_marker = \"load_from='ckpts/stage1_4d_600q.pth'\"",
            "if stage1_marker not in text:",
            "    raise SystemExit('[sparseoccvla-stage3-error] Stage3 load_from marker not found')",
            "text = text.replace(",
            "    stage1_marker,",
            "    \"load_from=__import__('os').environ['STAGE1_CKPT']\",",
            "    1,",
            ")",
            "if \"load_from='ckpts/stage3_4d_600q_forecasting.pth'\" in text:",
            "    raise SystemExit('[sparseoccvla-stage3-error] upstream Stage3 final checkpoint marker found')",
            "dst.parent.mkdir(parents=True, exist_ok=True)",
            "dst.write_text(text, encoding='utf-8')",
            "evidence = __import__('os').environ.get('PATCHED_CFG_EVIDENCE')",
            "if evidence:",
            "    evidence_path = Path(evidence)",
            "    evidence_path.parent.mkdir(parents=True, exist_ok=True)",
            "    evidence_path.write_text(text, encoding='utf-8')",
            "print('[sparseoccvla-stage3-gate] patched config', dst, flush=True)",
            "PY",
        ]
    )


def _patch_colavla_openlane_ortools() -> str:
    """Patch OpenLane-V2's OR-Tools import/API for Python 3.12-compatible wheels."""

    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('OpenLane-V2/openlanev2/centerline/evaluation/f_score.py')",
            "text = path.read_text(encoding='utf-8')",
            "prefix = 'import numpy as np\\nfrom scipy.interpolate import interp1d\\n'",
            "def_marker = '\\n\\ndef resample_laneline_in_x'",
            "if prefix not in text or def_marker not in text:",
            "    raise SystemExit('[colavla-error] OpenLane-V2 OR-Tools import marker not found')",
            "start = text.index(prefix) + len(prefix)",
            "end = text.index(def_marker, start)",
            "shim = (",
            "    'try:\\n'",
            "    '    from ortools.graph import pywrapgraph\\n'",
            "    'except ImportError:\\n'",
            "    '    from ortools.graph.python import min_cost_flow as pywrapgraph  # StarVLA Py3.12 OR-Tools shim\\n'",
            "    'try:\\n'",
            "    '    _starvla_flow_cls = pywrapgraph.SimpleMinCostFlow\\n'",
            "    \"    if not hasattr(_starvla_flow_cls, 'AddArcWithCapacityAndUnitCost'):\\n\"",
            "    '        _starvla_flow_cls.AddArcWithCapacityAndUnitCost = _starvla_flow_cls.add_arc_with_capacity_and_unit_cost\\n'",
            "    '        _starvla_flow_cls.SetNodeSupply = _starvla_flow_cls.set_node_supply\\n'",
            "    '        _starvla_flow_cls.Solve = _starvla_flow_cls.solve\\n'",
            "    '        _starvla_flow_cls.NumArcs = _starvla_flow_cls.num_arcs\\n'",
            "    '        _starvla_flow_cls.Tail = _starvla_flow_cls.tail\\n'",
            "    '        _starvla_flow_cls.Head = _starvla_flow_cls.head\\n'",
            "    '        _starvla_flow_cls.Flow = _starvla_flow_cls.flow\\n'",
            "    '        _starvla_flow_cls.UnitCost = _starvla_flow_cls.unit_cost\\n'",
            "    '        _starvla_flow_cls.OptimalCost = _starvla_flow_cls.optimal_cost\\n'",
            "    'except Exception:\\n'",
            "    '    pass\\n'",
            ")",
            "new_text = text[:start] + shim + text[end:]",
            "if new_text != text:",
            "    text = new_text",
            "    path.write_text(text, encoding='utf-8')",
            "print('[colavla-gate] patched OpenLane-V2 OR-Tools import shim', flush=True)",
            "PY",
        ]
    )


def _patch_colavla_eval_shapely2_compat() -> str:
    """Patch ColaVLA planning eval for modern matplotlib and Shapely 2."""

    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('evaluation/map_api.py')",
            "text = path.read_text(encoding='utf-8')",
            "text = text.replace(",
            "    '        polygons = list(polygons.geoms)\\n'",
            "    '        # StarVLA Shapely2 polygon geoms compatibility.\\n',",
            "    '        # StarVLA Shapely2 polygon geoms compatibility.\\n',",
            ")",
            "if 'StarVLA matplotlib seaborn style fallback' not in text:",
            "    old = \"plt.style.use('seaborn-whitegrid')\"",
            "    new = (",
            "        '# StarVLA matplotlib seaborn style fallback.\\n'",
            "        'try:\\n'",
            "        '    plt.style.use(\"seaborn-whitegrid\")\\n'",
            "        'except OSError:\\n'",
            "        '    plt.style.use(\"seaborn-v0_8-whitegrid\")'",
            "    )",
            "    if old not in text:",
            "        if 'seaborn-v0_8-whitegrid' not in text:",
            "            raise SystemExit('[colavla-error] matplotlib style marker not found')",
            "        text = '# StarVLA matplotlib seaborn style fallback.\\n' + text",
            "    else:",
            "        text = text.replace(old, new, 1)",
            "if 'StarVLA Shapely2 polygon geoms compatibility' not in text:",
            "    old = (",
            "        '        exteriors = [int_coords(poly.exterior.coords) for poly in polygons]\\n'",
            "        '        interiors = [int_coords(pi.coords) for poly in polygons for pi in poly.interiors]'",
            "    )",
            "    new = (",
            "        '        # StarVLA Shapely2 polygon geoms compatibility.\\n'",
            "        '        polygon_iter = list(polygons.geoms) if hasattr(polygons, \"geoms\") else list(polygons)\\n'",
            "        '        exteriors = [int_coords(poly.exterior.coords) for poly in polygon_iter]\\n'",
            "        '        interiors = [int_coords(pi.coords) for poly in polygon_iter for pi in poly.interiors]'",
            "    )",
            "    if old not in text:",
            "        if 'polygon_iter = list(polygons.geoms)' not in text:",
            "            raise SystemExit('[colavla-error] polygon mask marker not found')",
            "        text = text.replace('        polygon_iter = list(polygons.geoms)', '        # StarVLA Shapely2 polygon geoms compatibility.\\n        polygon_iter = list(polygons.geoms)', 1)",
            "    else:",
            "        text = text.replace(old, new, 1)",
            "if 'StarVLA Shapely2 line geoms compatibility' not in text:",
            "    old = \"        if lines.geom_type == 'MultiLineString':\\n            for line in lines:\"",
            "    new = (",
            "        '        # StarVLA Shapely2 line geoms compatibility.\\n'",
            "        \"        if lines.geom_type == 'MultiLineString':\\n\"",
            "        '            for line in (lines.geoms if hasattr(lines, \"geoms\") else lines):'",
            "    )",
            "    if old not in text:",
            "        if 'for line in (lines.geoms if hasattr(lines, \"geoms\") else lines):' not in text:",
            "            raise SystemExit('[colavla-error] line mask marker not found')",
            "        text = text.replace('            for line in (lines.geoms if hasattr(lines, \"geoms\") else lines):', '        # StarVLA Shapely2 line geoms compatibility.\\n            for line in (lines.geoms if hasattr(lines, \"geoms\") else lines):', 1)",
            "    else:",
            "        text = text.replace(old, new, 1)",
            "path.write_text(text, encoding='utf-8')",
            "print('[colavla-gate] patched planning eval Shapely2/matplotlib compatibility', flush=True)",
            "PY",
        ]
    )


def _patch_colavla_pureqa_unused_artifacts() -> str:
    """Patch unused eager artifact loads in upstream ColaVLA's PUREQA pipeline.

    ColaVLA's released nuScenes config uses ``LoadAnnoatationPUREQA``. Its
    ``__call__`` builds the prompt and labels from ego state and v3 meta-action
    labels only, but the constructor still eagerly loads several files from
    private OmniDrive paths used by sibling QA pipelines. This runtime overlay
    keeps the selected upstream model/config/training loop intact and avoids
    fabricating missing private artifacts.
    """

    return "\n".join(
        [
            '"$ENV/bin/python" - <<\'PY\'',
            "from pathlib import Path",
            "",
            "path = Path('projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py')",
            "text = path.read_text(encoding='utf-8')",
            "start = text.index('class LoadAnnoatationPUREQA:')",
            "end = text.index('\\n\\n@PIPELINES.register_module()\\nclass LoadAnnoatationVQATrajCF:', start)",
            "block = text[start:end]",
            "if 'StarVLA PUREQA lazy-artifact patch' not in block:",
            "    replacements = [",
            "        (",
            "            '        if self.use_ego_mlp:\\n'",
            "            '            self.ego_mlp = np.load(ego_mlp_path, allow_pickle=True)\\n',",
            "            '        if self.use_ego_mlp and os.path.exists(ego_mlp_path):\\n'",
            "            '            self.ego_mlp = np.load(ego_mlp_path, allow_pickle=True)\\n'",
            "            '        else:\\n'",
            "            '            self.ego_mlp = None\\n',",
            "        ),",
            "        (",
            "            '        self.closest_index = pickle.load(open(train_closest_path, \"rb\"))\\n'",
            "            '        self.lane_objs_info = pickle.load(open(lane_objs_info, \"rb\"))\\n',",
            "            '        self.closest_index = pickle.load(open(train_closest_path, \"rb\"))\\n'",
            "            '        self.lane_objs_info = {}\\n',",
            "        ),",
            "        (",
            "            '        self.use_classv3 = use_classv3\\n'",
            "            '        if self.use_classv3:\\n'",
            "            '            self.cluster_traj = np.load(clustered_traj_v3_path)  # (8, 6, 6, 2)\\n'",
            "            '        else:\\n'",
            "            '            self.cluster_traj = np.load(clustered_traj_path)  # (24, 6, 6, 2)\\n'",
            "            '\\n'",
            "            '        self.cluster_traj = np.load(clustered_traj_path)  # (24, 6, 6, 2)\\n',",
            "            '        self.use_classv3 = use_classv3\\n'",
            "            '        self.cluster_traj = None  # StarVLA PUREQA lazy-artifact patch: unused by __call__.\\n',",
            "        ),",
            "    ]",
            "    for old, new in replacements:",
            "        if old not in block:",
            "            raise SystemExit('[colavla-error] PUREQA patch marker not found')",
            "        block = block.replace(old, new, 1)",
            "    text = text[:start] + block + text[end:]",
            "    path.write_text(text, encoding='utf-8')",
            "print('[colavla-gate] patched PUREQA unused artifact loads', flush=True)",
            "PY",
        ]
    )


def _torch_ppu_probe(*, env_python: str, label: str = "colavla") -> str:
    return "\n".join(
        [
            f"{env_python} - <<'PY'",
            "import torch",
            "available = torch.cuda.is_available()",
            "count = torch.cuda.device_count()",
            f"print('[{label}-gate] torch', torch.__version__, 'cuda_available', available, 'cuda_device_count', count, flush=True)",
            "if not available or count <= 0:",
            f"    raise SystemExit('[{label}-error] PPU/CUDA device probe failed')",
            "PY",
        ]
    )


def _quote(value: str) -> str:
    return shlex.quote(value)


def _shell_parameter_default(value: str) -> str:
    """Escape a shell parameter-expansion default inside double quotes."""

    return value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")


def _extract_job_id(output: str) -> str:
    match = re.search(r"\b(dlc[0-9a-z]+)\b", output)
    return match.group(1) if match else ""


if __name__ == "__main__":
    raise SystemExit(main())
