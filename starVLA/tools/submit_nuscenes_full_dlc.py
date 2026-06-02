"""Submit full nuScenes StarVLA-Drive training jobs to Aliyun DLC.

The generated DLC command is intentionally POSIX-shell compatible because DLC
executes ``UserCommand`` through ``/bin/sh`` in this environment. PPU readiness
is checked with Torch rather than ``nvidia-smi`` so the same command works on
scheduler images where vendor CLIs are unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from starVLA.formal_training_plan import FORMAL_TRAINING_PLAN, FormalTrainingPlanEntry

FORMAT_VERSION = "starvla_nuscenes_full_dlc_submission_v1"

DEFAULT_WORKSPACE_ID = os.environ.get("STARVLA_DLC_WORKSPACE_ID", "")
DEFAULT_RESOURCE_ID = os.environ.get("STARVLA_DLC_RESOURCE_ID", "")
DEFAULT_IMAGE = os.environ.get("STARVLA_DLC_IMAGE", "")
DEFAULT_DATA_MOUNT = os.environ.get("STARVLA_DLC_DATA_MOUNT", "")
DEFAULT_WORKER_CPU = "176"
DEFAULT_WORKER_GPU = "16"
DEFAULT_WORKER_MEMORY = "1700Gi"
DEFAULT_WORKER_SHARED_MEMORY = "1600Gi"
DEFAULT_NUM_PROCESSES = 16
DEFAULT_EVAL_BATCH_SIZE = 64
DEFAULT_EVAL_NUM_WORKERS = 8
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

DISPLAY_SLUG_BY_FRAMEWORK = {
    "OpenDriveVLACompat": "opendrive",
    "FSDriveCompat": "fsdrive",
    "ColaVLACompat": "colavla",
}


@dataclass(frozen=True)
class DlcNuscenesFullJob:
    """Resolved DLC submission row for one formal training plan entry."""

    framework: str
    display_name: str
    run_id: str
    command: str
    workspace_id: str
    resource_id: str
    image: str
    data_source_uri: str
    data_mount: str
    worker_cpu: str
    worker_gpu: str
    worker_memory: str
    worker_shared_memory: str
    priority: int
    oversold_type: str
    aimaster_args: str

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
            "1",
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
        """Return a JSON-serializable row without hiding the launch command."""

        return {
            "framework": self.framework,
            "display_name": self.display_name,
            "run_id": self.run_id,
            "workspace_id": self.workspace_id,
            "resource_id": self.resource_id,
            "image": self.image,
            "data_source_uri": self.data_source_uri,
            "data_mount": self.data_mount,
            "worker_cpu": self.worker_cpu,
            "worker_gpu": self.worker_gpu,
            "worker_memory": self.worker_memory,
            "worker_shared_memory": self.worker_shared_memory,
            "priority": self.priority,
            "oversold_type": self.oversold_type,
            "aimaster_args": self.aimaster_args,
            "command": self.command,
            "argv": self.argv(dlc_bin),
            "status": status,
            "job_id": job_id,
        }


def build_dlc_jobs(
    *,
    workspace_id: str,
    resource_id: str,
    image: str,
    data_source_uri: str,
    data_mount: str,
    code_root: str,
    manifest_root: str,
    run_root: str,
    suffix: str,
    worker_cpu: str = DEFAULT_WORKER_CPU,
    worker_gpu: str = DEFAULT_WORKER_GPU,
    worker_memory: str = DEFAULT_WORKER_MEMORY,
    worker_shared_memory: str = DEFAULT_WORKER_SHARED_MEMORY,
    num_processes: int = DEFAULT_NUM_PROCESSES,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    eval_num_workers: int = DEFAULT_EVAL_NUM_WORKERS,
    priority: int = DEFAULT_PRIORITY,
    oversold_type: str = DEFAULT_OVERSOLD_TYPE,
    aimaster_args: str = DEFAULT_AIMASTER_ARGS,
) -> list[DlcNuscenesFullJob]:
    """Build the three full nuScenes DLC jobs without submitting them."""

    return [
        _build_job(
            entry,
            workspace_id=workspace_id,
            resource_id=resource_id,
            image=image,
            data_source_uri=data_source_uri,
            data_mount=data_mount,
            code_root=code_root,
            manifest_root=manifest_root,
            run_root=run_root,
            suffix=suffix,
            worker_cpu=worker_cpu,
            worker_gpu=worker_gpu,
            worker_memory=worker_memory,
            worker_shared_memory=worker_shared_memory,
            num_processes=num_processes,
            eval_batch_size=eval_batch_size,
            eval_num_workers=eval_num_workers,
            priority=priority,
            oversold_type=oversold_type,
            aimaster_args=aimaster_args,
        )
        for entry in FORMAL_TRAINING_PLAN
    ]


def submit_jobs(jobs: list[DlcNuscenesFullJob], *, dlc_bin: str) -> list[dict[str, Any]]:
    """Submit jobs to DLC and return rows with raw command output."""

    results: list[dict[str, Any]] = []
    for job in jobs:
        proc = subprocess.run(job.argv(dlc_bin), check=False, capture_output=True, text=True)
        job_id = _extract_job_id(proc.stdout + "\n" + proc.stderr)
        status = "submitted" if proc.returncode == 0 else "submit_failed"
        row = job.to_dict(dlc_bin=dlc_bin, status=status, job_id=job_id)
        row.update(
            {
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        )
        results.append(row)
    return results


def render_payload(
    jobs: list[DlcNuscenesFullJob],
    *,
    dlc_bin: str,
    dry_run: bool,
    submission_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Render a reviewable JSON payload for dry-run or submitted jobs."""

    return {
        "format": FORMAT_VERSION,
        "dry_run": dry_run,
        "jobs": submission_results
        if submission_results is not None
        else [job.to_dict(dlc_bin=dlc_bin, status="dry_run" if dry_run else "planned") for job in jobs],
        "claim_boundary": (
            "These jobs run StarVLA-native full nuScenes training and write StarVLA open-loop "
            "L2 metrics. They do not create official nuScenes collision leaderboard claims."
        ),
    }


def write_payload(payload: dict[str, Any], *, output_json: str | Path | None = None) -> None:
    """Write the submission payload when requested."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Render jobs without submitting to DLC.")
    parser.add_argument("--dlc-bin", default=os.environ.get("STARVLA_DLC_BIN", "dlc"))
    parser.add_argument("--workspace-id", default=DEFAULT_WORKSPACE_ID)
    parser.add_argument("--resource-id", default=DEFAULT_RESOURCE_ID)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--data-source-uri", default=os.environ.get("STARVLA_DLC_DATA_SOURCE_URI", ""))
    parser.add_argument("--data-mount", default=DEFAULT_DATA_MOUNT)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--manifest-root", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--worker-cpu", default=DEFAULT_WORKER_CPU)
    parser.add_argument("--worker-gpu", default=DEFAULT_WORKER_GPU)
    parser.add_argument("--worker-memory", default=DEFAULT_WORKER_MEMORY)
    parser.add_argument("--worker-shared-memory", default=DEFAULT_WORKER_SHARED_MEMORY)
    parser.add_argument("--num-processes", type=int, default=DEFAULT_NUM_PROCESSES)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--eval-num-workers", type=int, default=DEFAULT_EVAL_NUM_WORKERS)
    parser.add_argument("--priority", type=int, default=DEFAULT_PRIORITY)
    parser.add_argument("--oversold-type", default=DEFAULT_OVERSOLD_TYPE)
    parser.add_argument("--aimaster-args", default=DEFAULT_AIMASTER_ARGS)
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)
    if not args.data_source_uri:
        parser.error("--data-source-uri or STARVLA_DLC_DATA_SOURCE_URI is required")

    jobs = build_dlc_jobs(
        workspace_id=args.workspace_id,
        resource_id=args.resource_id,
        image=args.image,
        data_source_uri=args.data_source_uri,
        data_mount=args.data_mount,
        code_root=args.code_root,
        manifest_root=args.manifest_root,
        run_root=args.run_root,
        suffix=args.suffix,
        worker_cpu=args.worker_cpu,
        worker_gpu=args.worker_gpu,
        worker_memory=args.worker_memory,
        worker_shared_memory=args.worker_shared_memory,
        num_processes=args.num_processes,
        eval_batch_size=args.eval_batch_size,
        eval_num_workers=args.eval_num_workers,
        priority=args.priority,
        oversold_type=args.oversold_type,
        aimaster_args=args.aimaster_args,
    )
    results = None if args.dry_run else submit_jobs(jobs, dlc_bin=args.dlc_bin)
    payload = render_payload(jobs, dlc_bin=args.dlc_bin, dry_run=args.dry_run, submission_results=results)
    write_payload(payload, output_json=args.output_json)
    if args.output_json is None:
        print(json.dumps(payload, indent=2, sort_keys=True))
    if results is None:
        return 0
    return 0 if all(row.get("status") == "submitted" for row in results) else 1


def _build_job(
    entry: FormalTrainingPlanEntry,
    *,
    workspace_id: str,
    resource_id: str,
    image: str,
    data_source_uri: str,
    data_mount: str,
    code_root: str,
    manifest_root: str,
    run_root: str,
    suffix: str,
    worker_cpu: str,
    worker_gpu: str,
    worker_memory: str,
    worker_shared_memory: str,
    num_processes: int,
    eval_batch_size: int,
    eval_num_workers: int,
    priority: int,
    oversold_type: str,
    aimaster_args: str,
) -> DlcNuscenesFullJob:
    display_slug = DISPLAY_SLUG_BY_FRAMEWORK[entry.framework_name]
    display_name = f"starvla-nusc-{display_slug}-{suffix}"
    run_id = f"{entry.run_id}_{suffix}"
    command = _build_command(
        entry,
        code_root=code_root,
        manifest_root=manifest_root,
        run_root=run_root,
        run_id=run_id,
        num_processes=num_processes,
        eval_batch_size=eval_batch_size,
        eval_num_workers=eval_num_workers,
    )
    return DlcNuscenesFullJob(
        framework=entry.framework_name,
        display_name=display_name,
        run_id=run_id,
        command=command,
        workspace_id=workspace_id,
        resource_id=resource_id,
        image=image,
        data_source_uri=data_source_uri,
        data_mount=data_mount,
        worker_cpu=worker_cpu,
        worker_gpu=worker_gpu,
        worker_memory=worker_memory,
        worker_shared_memory=worker_shared_memory,
        priority=priority,
        oversold_type=oversold_type,
        aimaster_args=aimaster_args,
    )


def _build_command(
    entry: FormalTrainingPlanEntry,
    *,
    code_root: str,
    manifest_root: str,
    run_root: str,
    run_id: str,
    num_processes: int,
    eval_batch_size: int,
    eval_num_workers: int,
) -> str:
    train_manifest = f"{manifest_root}/train/manifest.jsonl"
    val_manifest = f"{manifest_root}/val/manifest.jsonl"
    train_root = f"{manifest_root}/train"
    val_root = f"{manifest_root}/val"
    checkpoint_path = f"{run_root}/{run_id}/final_model"
    metrics_path = f"{run_root}/{run_id}/{entry.metric_artifact}"
    return "\n".join(
        [
            "set -eu",
            f"cd {_quote(code_root)}",
            f"export PYTHONPATH={_quote(code_root)}:${{PYTHONPATH:-}}",
            "export KMP_DUPLICATE_LIB_OK=TRUE",
            "export TOKENIZERS_PARALLELISM=false",
            "export WANDB_MODE=${WANDB_MODE:-offline}",
            "export NCCL_DEBUG=${NCCL_DEBUG:-WARN}",
            "export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}",
            "export STARVLA_PPU_REQUIRE_CUDA=${STARVLA_PPU_REQUIRE_CUDA:-1}",
            "export STARVLA_DLC_NUM_PROCESSES=${STARVLA_DLC_NUM_PROCESSES:-%d}" % num_processes,
            "echo \"[starvla-dlc] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}\"",
            "echo \"[starvla-dlc] WORLD_SIZE=${WORLD_SIZE:-unset} RANK=${RANK:-unset} LOCAL_RANK=${LOCAL_RANK:-unset}\"",
            _torch_ppu_probe(),
            f"TRAIN_MANIFEST={_quote(train_manifest)}",
            f"VAL_MANIFEST={_quote(val_manifest)}",
            f"TRAIN_ROOT={_quote(train_root)}",
            f"VAL_ROOT={_quote(val_root)}",
            f"RUN_ROOT={_quote(run_root)}",
            'test -s "$TRAIN_MANIFEST"',
            'test -s "$VAL_MANIFEST"',
            'python3 -m starVLA.tools.validate_manifest "$TRAIN_MANIFEST"',
            'python3 -m starVLA.tools.validate_manifest "$VAL_MANIFEST"',
            (
                "accelerate launch --num_processes \"${STARVLA_DLC_NUM_PROCESSES:-16}\" "
                "--num_machines 1 --mixed_precision bf16 "
                f"starVLA/training/train_starvla.py --config_yaml {_quote(entry.config)} "
                f"--run_id={_quote(run_id)} --run_root_dir=\"$RUN_ROOT\" "
                '--datasets.vla_data.manifest_path="$TRAIN_MANIFEST" '
                '--datasets.vla_data.window_root="$TRAIN_ROOT" '
                '--datasets.vla_data.image_root="$TRAIN_ROOT" '
                f"--trainer.max_train_steps={entry.max_train_steps} "
                "--trainer.save_interval=5000 --trainer.eval_interval=1000"
            ),
            (
                "python3 -m starVLA.eval.nuscenes_planning_eval "
                f"--config-yaml {_quote(entry.config)} "
                '--manifest-path "$VAL_MANIFEST" '
                '--window-root "$VAL_ROOT" '
                '--image-root "$VAL_ROOT" '
                '--baseline-manifest-path "$TRAIN_MANIFEST" '
                '--baseline-window-root "$TRAIN_ROOT" '
                "--min-l2-relative-improvement 0.05 "
                f"--checkpoint-path {_quote(checkpoint_path)} "
                f"--output-path {_quote(metrics_path)} "
                f"--batch-size {eval_batch_size} "
                f"--num-workers {eval_num_workers}"
            ),
        ]
    )


def _torch_ppu_probe() -> str:
    return "\n".join(
        [
            "python3 - <<'PY'",
            "import os",
            "import torch",
            "",
            "required = os.environ.get('STARVLA_PPU_REQUIRE_CUDA', '1').lower() not in {'0', 'false', 'no'}",
            "available = torch.cuda.is_available()",
            "count = torch.cuda.device_count()",
            "print('[starvla-dlc] torch', torch.__version__, 'cuda_available', available, 'cuda_device_count', count)",
            "if required and (not available or count <= 0):",
            "    raise SystemExit('PPU/CUDA device probe failed: torch reports no available accelerator')",
            "PY",
        ]
    )


def _quote(value: str) -> str:
    return shlex.quote(value)


def _extract_job_id(output: str) -> str:
    match = re.search(r"\b(dlc[0-9a-z]+)\b", output)
    return match.group(1) if match else ""


if __name__ == "__main__":
    raise SystemExit(main())
