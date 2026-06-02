"""Submit staged upstream ColaVLA checkpoint evaluation jobs.

This helper keeps full-data training and L2 evaluation separated. It scans a
ColaVLA training run directory for ``iter_*.pth`` checkpoints, skips checkpoints
that already have metric artifacts, and builds standard ``colavla_eval`` DLC
jobs through :mod:`starVLA.tools.submit_upstream_nuscenes_dlc`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from starVLA.tools.submit_upstream_nuscenes_dlc import (
    DEFAULT_AIMASTER_ARGS,
    DEFAULT_DATA_MOUNT,
    DEFAULT_IMAGE,
    DEFAULT_OVERSOLD_TYPE,
    DEFAULT_PRIORITY,
    DEFAULT_RESOURCE_ID,
    DEFAULT_WORKER_COUNT,
    DEFAULT_WORKER_CPU,
    DEFAULT_WORKER_GPU,
    DEFAULT_WORKER_MEMORY,
    DEFAULT_WORKER_SHARED_MEMORY,
    DEFAULT_WORKSPACE_ID,
    FORMAT_VERSION as UPSTREAM_SUBMISSION_FORMAT,
    UpstreamNuscenesJob,
    build_upstream_nuscenes_job,
    materialize_command_script,
    submit_job,
)

FORMAT_VERSION = "starvla_colavla_checkpoint_eval_submission_v1"
CHECKPOINT_RE = re.compile(r"iter_(?P<iteration>\d+)\.pth$")
DEFAULT_COLAVLA_EVAL_AIMASTER_ARGS = DEFAULT_AIMASTER_ARGS.replace(
    "--max-num-of-job-restart=1",
    "--max-num-of-job-restart=0",
)


@dataclass(frozen=True)
class PathRewrite:
    """A string-prefix rewrite from an inspection path to a DLC-visible path."""

    source: str
    target: str


@dataclass(frozen=True)
class CheckpointCandidate:
    """One checkpoint discovered under a ColaVLA training run directory."""

    iteration: int
    inspection_path: str
    checkpoint_path: str
    suffix: str
    eval_run_id: str
    metric_dir: str
    metric_exists: bool


def parse_path_rewrite(value: str) -> PathRewrite:
    """Parse a ``FROM=TO`` path rewrite argument."""

    if "=" not in value:
        raise ValueError(f"path rewrite must have FROM=TO form: {value}")
    source, target = value.split("=", 1)
    if not source or not target:
        raise ValueError(f"path rewrite must have non-empty FROM and TO: {value}")
    return PathRewrite(source=source.rstrip("/"), target=target.rstrip("/"))


def rewrite_path(path: str | Path, rewrites: list[PathRewrite]) -> str:
    """Return ``path`` with the first matching prefix rewrite applied."""

    text = str(path)
    for rewrite in rewrites:
        if text == rewrite.source:
            return rewrite.target
        prefix = rewrite.source + "/"
        if text.startswith(prefix):
            return rewrite.target + text[len(rewrite.source) :]
    return text


def discover_checkpoints(checkpoint_root: str | Path) -> list[tuple[int, Path]]:
    """Return sorted ``(iteration, path)`` checkpoint rows."""

    rows: list[tuple[int, Path]] = []
    for path in Path(checkpoint_root).glob("iter_*.pth"):
        match = CHECKPOINT_RE.fullmatch(path.name)
        if match:
            rows.append((int(match.group("iteration")), path))
    return sorted(rows)


def discover_remote_checkpoints(host: str, checkpoint_root: str | Path) -> list[str]:
    """Return sorted remote ``iter_*.pth`` paths from an SSH-visible directory."""

    proc = subprocess.run(
        [
            "ssh",
            host,
            "find",
            str(checkpoint_root),
            "-maxdepth",
            "1",
            "-type",
            "f",
            "-name",
            "iter_*.pth",
            "-print",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    paths = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return [str(path) for _, path in parse_checkpoint_paths(paths)]


def parse_checkpoint_paths(paths: list[str]) -> list[tuple[int, Path]]:
    """Parse explicit checkpoint paths without requiring local filesystem access."""

    rows: list[tuple[int, Path]] = []
    for raw_path in paths:
        path = Path(raw_path)
        match = CHECKPOINT_RE.fullmatch(path.name)
        if match is None:
            raise ValueError(f"checkpoint path must end with iter_<N>.pth: {raw_path}")
        rows.append((int(match.group("iteration")), path))
    return sorted(rows)


def default_suffix_prefix(train_run_id: str) -> str:
    """Derive a concise eval suffix prefix from a ColaVLA train run id."""

    return train_run_id.removeprefix("colavla_nuscenes_upstream_")


def metric_exists(output_root: str | Path, eval_run_id: str) -> bool:
    """Return whether a checkpoint eval run already has a metric artifact."""

    metric_dir = Path(output_root) / eval_run_id
    return any(metric_dir.glob("colavla_metric_summary*.json"))


def build_checkpoint_candidates(
    *,
    output_root: str | Path,
    train_run_id: str,
    checkpoint_root: str | Path = "",
    checkpoint_paths: list[str] | None = None,
    suffix_prefix: str = "",
    iterations: set[int] | None = None,
    include_existing: bool = False,
    path_rewrites: list[PathRewrite] | None = None,
) -> list[CheckpointCandidate]:
    """Discover checkpoints that should receive standalone upstream L2 eval."""

    rewrites = path_rewrites or []
    prefix = suffix_prefix or default_suffix_prefix(train_run_id)
    discovered = parse_checkpoint_paths(checkpoint_paths or []) if checkpoint_paths else discover_checkpoints(checkpoint_root)
    candidates: list[CheckpointCandidate] = []
    for iteration, checkpoint in discovered:
        if iterations is not None and iteration not in iterations:
            continue
        suffix = f"{prefix}_iter{iteration}"
        eval_run_id = f"colavla_nuscenes_eval_upstream_{suffix}"
        metrics_ready = metric_exists(output_root, eval_run_id)
        if metrics_ready and not include_existing:
            continue
        candidates.append(
            CheckpointCandidate(
                iteration=iteration,
                inspection_path=str(checkpoint),
                checkpoint_path=rewrite_path(checkpoint, rewrites),
                suffix=suffix,
                eval_run_id=eval_run_id,
                metric_dir=str(Path(output_root) / eval_run_id),
                metric_exists=metrics_ready,
            )
        )
    return candidates


def build_eval_jobs(
    *,
    candidates: list[CheckpointCandidate],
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
    train_run_id: str,
    worker_count: str,
    worker_cpu: str,
    worker_gpu: str,
    worker_memory: str,
    worker_shared_memory: str,
    priority: int,
    oversold_type: str,
    aimaster_args: str,
    remote_command_script_dir: str = "",
    local_command_script_dir: str = "",
) -> list[tuple[CheckpointCandidate, UpstreamNuscenesJob]]:
    """Build ``colavla_eval`` jobs for checkpoint candidates."""

    jobs: list[tuple[CheckpointCandidate, UpstreamNuscenesJob]] = []
    for candidate in candidates:
        job = build_upstream_nuscenes_job(
            algorithm="colavla_eval",
            workspace_id=workspace_id,
            resource_id=resource_id,
            image=image,
            data_source_uri=data_source_uri,
            data_mount=data_mount,
            code_root=code_root,
            env_path=env_path,
            mmlab_root=mmlab_root,
            nuscenes_root=nuscenes_root,
            artifact_root=artifact_root,
            output_root=output_root,
            suffix=candidate.suffix,
            worker_count=worker_count,
            worker_cpu=worker_cpu,
            worker_gpu=worker_gpu,
            worker_memory=worker_memory,
            worker_shared_memory=worker_shared_memory,
            priority=priority,
            oversold_type=oversold_type,
            aimaster_args=aimaster_args,
            colavla_train_run_id=train_run_id,
            colavla_checkpoint_path=candidate.checkpoint_path,
        )
        if remote_command_script_dir:
            remote_path = (
                Path(remote_command_script_dir)
                / f"colavla_eval_{candidate.suffix}.sh"
            )
            local_output = (
                Path(local_command_script_dir) / remote_path.name
                if local_command_script_dir
                else None
            )
            job = materialize_command_script(
                job,
                local_output=local_output,
                remote_path=str(remote_path),
            )
        jobs.append((candidate, job))
    return jobs


def render_payload(
    *,
    candidates: list[CheckpointCandidate],
    jobs: list[tuple[CheckpointCandidate, UpstreamNuscenesJob]],
    dlc_bin: str,
    submitted: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Render a reviewable dry-run or submitted payload."""

    submitted_by_suffix = {
        str(row.get("suffix", "")): row
        for row in submitted or []
    }
    job_rows: list[dict[str, Any]] = []
    for candidate, job in jobs:
        if candidate.suffix in submitted_by_suffix:
            row = submitted_by_suffix[candidate.suffix]
        else:
            row = job.to_dict(dlc_bin=dlc_bin)
        row = {
            **row,
            "suffix": candidate.suffix,
            "checkpoint_iteration": candidate.iteration,
            "checkpoint_path": candidate.checkpoint_path,
            "inspection_path": candidate.inspection_path,
            "metric_dir": candidate.metric_dir,
            "metric_exists": candidate.metric_exists,
        }
        job_rows.append(row)
    return {
        "format": FORMAT_VERSION,
        "upstream_submission_format": UPSTREAM_SUBMISSION_FORMAT,
        "candidate_count": len(candidates),
        "job_count": len(jobs),
        "jobs": job_rows,
        "claim_boundary": (
            "These are standalone upstream ColaVLA L2 eval jobs for existing "
            "StarVLA-trained checkpoints. They perform no training and are not "
            "paper-alignment evidence until colavla_metric_summary*.json exists."
        ),
    }


def sync_command_scripts(
    *,
    local_command_script_dir: str | Path,
    host: str,
    destination_dir: str,
    script_names: list[str] | None = None,
) -> list[str]:
    """Copy rendered command scripts to a remote host before DLC submission."""

    local_dir = Path(local_command_script_dir)
    scripts = (
        [local_dir / name for name in script_names]
        if script_names is not None
        else sorted(local_dir.glob("*.sh"))
    )
    if not scripts:
        raise FileNotFoundError(f"no rendered command scripts found in {local_dir}")
    missing = [str(script) for script in scripts if not script.exists()]
    if missing:
        raise FileNotFoundError(f"rendered command script missing: {missing[0]}")
    subprocess.run(["ssh", host, "mkdir", "-p", destination_dir], check=True)
    copied: list[str] = []
    for script in scripts:
        target = f"{host}:{destination_dir.rstrip('/')}/{script.name}"
        subprocess.run(["scp", str(script), target], check=True)
        copied.append(target)
    return copied


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", default="")
    parser.add_argument(
        "--checkpoint-scan-host",
        default="",
        help=(
            "Optional SSH host used to scan --checkpoint-root when CPFS is not "
            "mounted locally. Discovered paths are treated like explicit "
            "--checkpoint-path values and can still be rewritten for DLC."
        ),
    )
    parser.add_argument(
        "--checkpoint-path",
        action="append",
        default=[],
        help=(
            "Explicit checkpoint path to evaluate. Can be repeated. When set, "
            "--checkpoint-root is not scanned, which is useful for remote CPFS paths."
        ),
    )
    parser.add_argument("--train-run-id", required=True)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--env-path", required=True)
    parser.add_argument("--mmlab-root", required=True)
    parser.add_argument("--nuscenes-root", required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--data-source-uri", required=True)
    parser.add_argument("--data-mount", default=DEFAULT_DATA_MOUNT)
    parser.add_argument("--workspace-id", default=DEFAULT_WORKSPACE_ID)
    parser.add_argument("--resource-id", default=DEFAULT_RESOURCE_ID)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--workers", default=DEFAULT_WORKER_COUNT)
    parser.add_argument("--worker-cpu", default=DEFAULT_WORKER_CPU)
    parser.add_argument("--worker-gpu", default=DEFAULT_WORKER_GPU)
    parser.add_argument("--worker-memory", default=DEFAULT_WORKER_MEMORY)
    parser.add_argument("--worker-shared-memory", default=DEFAULT_WORKER_SHARED_MEMORY)
    parser.add_argument("--priority", type=int, default=DEFAULT_PRIORITY)
    parser.add_argument("--oversold-type", default=DEFAULT_OVERSOLD_TYPE)
    parser.add_argument("--aimaster-args", default=DEFAULT_COLAVLA_EVAL_AIMASTER_ARGS)
    parser.add_argument("--dlc-bin", default=os.environ.get("STARVLA_DLC_BIN", "dlc"))
    parser.add_argument("--suffix-prefix", default="")
    parser.add_argument("--iterations", nargs="*", type=int)
    parser.add_argument("--path-rewrite", action="append", default=[], metavar="FROM=TO")
    parser.add_argument("--include-existing", action="store_true")
    parser.add_argument("--remote-command-script-dir", default="")
    parser.add_argument("--local-command-script-dir", default="")
    parser.add_argument(
        "--sync-script-host",
        default="",
        help="Optional SSH host used to copy rendered command scripts before --submit.",
    )
    parser.add_argument(
        "--sync-script-destination-dir",
        default="",
        help=(
            "Remote SSH destination for rendered scripts. Use the interactive-host "
            "path when DLC sees the same shared artifact directory."
        ),
    )
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--output-json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.checkpoint_root and not args.checkpoint_path:
        raise SystemExit("--checkpoint-root or --checkpoint-path is required")
    checkpoint_paths = args.checkpoint_path or None
    checkpoint_root = args.checkpoint_root
    if args.checkpoint_scan_host and checkpoint_paths:
        raise SystemExit("--checkpoint-scan-host cannot be combined with --checkpoint-path")
    if args.checkpoint_scan_host:
        if not checkpoint_root:
            raise SystemExit("--checkpoint-scan-host requires --checkpoint-root")
        checkpoint_paths = discover_remote_checkpoints(args.checkpoint_scan_host, checkpoint_root)
        checkpoint_root = ""
    rewrites = [parse_path_rewrite(value) for value in args.path_rewrite]
    candidates = build_checkpoint_candidates(
        checkpoint_root=checkpoint_root,
        checkpoint_paths=checkpoint_paths,
        output_root=args.output_root,
        train_run_id=args.train_run_id,
        suffix_prefix=args.suffix_prefix,
        iterations=set(args.iterations) if args.iterations else None,
        include_existing=args.include_existing,
        path_rewrites=rewrites,
    )
    jobs = build_eval_jobs(
        candidates=candidates,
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
        train_run_id=args.train_run_id,
        worker_count=args.workers,
        worker_cpu=args.worker_cpu,
        worker_gpu=args.worker_gpu,
        worker_memory=args.worker_memory,
        worker_shared_memory=args.worker_shared_memory,
        priority=args.priority,
        oversold_type=args.oversold_type,
        aimaster_args=args.aimaster_args,
        remote_command_script_dir=args.remote_command_script_dir,
        local_command_script_dir=args.local_command_script_dir,
    )

    submitted: list[dict[str, Any]] = []
    if args.submit and jobs:
        if args.sync_script_host:
            if not args.local_command_script_dir:
                raise SystemExit("--sync-script-host requires --local-command-script-dir")
            if not args.sync_script_destination_dir:
                raise SystemExit("--sync-script-host requires --sync-script-destination-dir")
            sync_command_scripts(
                local_command_script_dir=args.local_command_script_dir,
                host=args.sync_script_host,
                destination_dir=args.sync_script_destination_dir,
                script_names=[
                    Path(job.command.removeprefix("bash ").strip()).name
                    for _, job in jobs
                    if job.command.startswith("bash ")
                ],
            )
        for candidate, job in jobs:
            result = submit_job(job, dlc_bin=args.dlc_bin)
            result["suffix"] = candidate.suffix
            submitted.append(result)

    payload = render_payload(
        candidates=candidates,
        jobs=jobs,
        dlc_bin=args.dlc_bin,
        submitted=submitted,
    )
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.submit and any(row.get("status") != "submitted" for row in submitted):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
