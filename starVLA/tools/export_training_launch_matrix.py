"""Export runnable StarVLA-Drive dataset/framework launch commands.

The matrix is deliberately command-oriented. It binds each public dataset and
each planned reproduction framework to:

- the checked-in public smoke config;
- the deterministic trainability command used for CI/DWC gates;
- a DWC override command that consumes manifest/window-root environment vars;
- the unified metric surface used for horizontal comparison.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.dataset_plan import DATASET_PLAN, PRIVATE_GATED, DatasetPlanEntry
from starVLA.formal_training_plan import FORMAL_TRAINING_PLAN, FormalTrainingPlanEntry
from starVLA.reproduction_plan import REPRODUCTION_PLAN, ReproductionPlanEntry

FORMAT_VERSION = "starvla_training_launch_matrix_v1"

CASE_BY_DATASET = {
    "NAVSIM/OpenScene": "navsim_fixture",
    "nuScenes mini": "nuscenes_fixture",
    "Waymo E2E/WOD-E2E": "waymo_e2e_fixture",
    "Bench2Drive": "bench2drive_fixture",
    "Argoverse 2": "argoverse2_fixture",
    "nuPlan": "nuplan_fixture",
    "KITTI-360": "kitti360_fixture",
    "PandaSet": "pandaset_fixture",
}

DATASET_OVERRIDE_FLAGS = {
    "NAVSIM/OpenScene": ("--navsim-manifest", "--navsim-root"),
    "nuScenes mini": ("--nuscenes-manifest", "--nuscenes-root"),
    "Waymo E2E/WOD-E2E": ("--waymo-e2e-manifest", "--waymo-e2e-root"),
    "Bench2Drive": ("--bench2drive-manifest", "--bench2drive-root"),
    "Argoverse 2": ("--argoverse2-manifest", "--argoverse2-root"),
    "nuPlan": ("--nuplan-manifest", "--nuplan-root"),
    "KITTI-360": ("--kitti360-manifest", "--kitti360-root"),
    "PandaSet": ("--pandaset-manifest", "--pandaset-root"),
}

DATASET_ENV_PREFIX = {
    "NAVSIM/OpenScene": "NAVSIM",
    "nuScenes mini": "NUSCENES",
    "Waymo E2E/WOD-E2E": "WAYMO_E2E",
    "Bench2Drive": "BENCH2DRIVE",
    "Argoverse 2": "ARGOVERSE2",
    "nuPlan": "NUPLAN",
    "KITTI-360": "KITTI360",
    "PandaSet": "PANDASET",
}

DATASET_SLUG = {
    "NAVSIM/OpenScene": "navsim",
    "nuScenes mini": "nuscenes",
    "Waymo E2E/WOD-E2E": "waymo_e2e",
    "Bench2Drive": "bench2drive",
    "Argoverse 2": "argoverse2",
    "nuPlan": "nuplan",
    "KITTI-360": "kitti360",
    "PandaSet": "pandaset",
}

OFFICIAL_GATE_INPUTS = {
    "NAVSIM/OpenScene": ("STARVLA_NAVSIM_METRICS_ARTIFACT",),
    "Waymo E2E/WOD-E2E": ("STARVLA_WAYMO_RFS_ARTIFACT", "STARVLA_WAYMO_SUBMISSION_ARTIFACT"),
    "Bench2Drive": ("STARVLA_BENCH2DRIVE_SCORE_ARTIFACT", "STARVLA_BENCH2DRIVE_CONTROL_EXPORT"),
}

DWC_TRAJECTORY_GATE_STATUS = {
    "NAVSIM/OpenScene": "passed",
    "nuScenes mini": "passed",
    "Waymo E2E/WOD-E2E": "passed_metric_pending",
    "Bench2Drive": "passed_metric_pending",
    "Argoverse 2": "blocked_standard_sensor_root_missing",
    "nuPlan": "passed",
    "KITTI-360": "blocked_standard_raw_root_missing",
    "PandaSet": "base_smoke_passed",
}


def build_training_launch_matrix(
    *,
    output_root: str = "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}",
    device: str = "cuda_if_available",
) -> dict[str, Any]:
    """Build the dataset/framework launch matrix used by docs and review gates."""

    dataset_entries = [entry for entry in DATASET_PLAN if entry.priority != PRIVATE_GATED]
    dataset_rows = [_dataset_row(entry, output_root=output_root, device=device) for entry in dataset_entries]
    dataset_row_by_name = {row["dataset"]: row for row in dataset_rows}
    algorithm_rows = [
        _algorithm_row(entry, dataset_rows=dataset_row_by_name, output_root=output_root, device=device)
        for entry in REPRODUCTION_PLAN
    ]
    formal_training_rows = [_formal_training_row(entry) for entry in FORMAL_TRAINING_PLAN]
    evaluation_rows = [_evaluation_row(entry, output_root=output_root) for entry in dataset_entries]
    missing_algorithm_rows = [row["framework"] for row in algorithm_rows if row["status"] != "ready"]
    return {
        "format": FORMAT_VERSION,
        "summary": {
            "datasets": len(dataset_rows),
            "algorithm_rows": len(algorithm_rows),
            "formal_training_rows": len(formal_training_rows),
            "evaluation_rows": len(evaluation_rows),
            "ready_algorithm_rows": len(algorithm_rows) - len(missing_algorithm_rows),
            "missing_algorithm_rows": missing_algorithm_rows,
            "dwc_trajectory_ready_datasets": sum(
                not _is_dwc_trajectory_blocked(row["dataset"]) for row in dataset_rows
            ),
            "dwc_trajectory_blocked_datasets": sum(
                _is_dwc_trajectory_blocked(row["dataset"]) for row in dataset_rows
            ),
            "official_gate_datasets": sorted(OFFICIAL_GATE_INPUTS),
            "comparison_surface": "unified_leaderboard + audit_training_eval_coverage + audit_dwc_sota_readiness",
        },
        "dataset_rows": dataset_rows,
        "algorithm_rows": algorithm_rows,
        "formal_training_rows": formal_training_rows,
        "evaluation_rows": evaluation_rows,
        "global_commands": _global_commands(output_root=output_root, device=device),
        "claim_boundary": (
            "The trainability commands prove one finite loss/backward/update pass. "
            "Horizontal SOTA comparison is only valid after official benchmark artifacts "
            "are normalized into the unified leaderboard and DWC SOTA readiness matrix."
        ),
    }


def render_markdown_launch_matrix(payload: Mapping[str, Any]) -> str:
    """Render the launch matrix as a compact human-readable table."""

    summary = payload["summary"]
    lines = [
        "# StarVLA-Drive Training Launch Matrix",
        "",
        f"- Datasets: {summary['datasets']}",
        f"- Algorithm rows: {summary['algorithm_rows']}",
        f"- Formal full-training rows: {summary['formal_training_rows']}",
        f"- Ready algorithm rows: {summary['ready_algorithm_rows']}",
        f"- DWC trajectory-action ready datasets: {summary['dwc_trajectory_ready_datasets']}",
        f"- DWC trajectory-action blocked datasets: {summary['dwc_trajectory_blocked_datasets']}",
        f"- Comparison surface: `{summary['comparison_surface']}`",
        "",
        "## Dataset Training Rows",
        "",
        "| Dataset | Config | DWC Env | Trainability Case | Metric Gate | DWC Trajectory Gate | Launch Metadata |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["dataset_rows"]:
        lines.append(
            "| "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['public_train_config'])}` | "
            f"`{_escape(row['dwc_manifest_env'])}` / `{_escape(row['dwc_window_root_env'])}` | "
            f"`{_escape(row['trainability_case_id'])}` | "
            f"{_escape(row['metric_gate'])} | "
            f"`{_escape(row['dwc_trajectory_gate_status'])}` | "
            f"`{_escape(row['status'])}` |"
        )

    lines.extend(
        (
            "",
            "## Algorithm Training Rows",
            "",
            "| Framework | Dataset | Config | Trainability Case | Metric Gate | Claim Level | Status |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        )
    )
    for row in payload["algorithm_rows"]:
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['public_train_config'])}` | "
            f"`{_escape(row['trainability_case_id'])}` | "
            f"{_escape(row['metric_gate'])} | "
            f"`{_escape(row['claim_level'])}` | "
            f"`{_escape(row['status'])}` |"
        )

    lines.extend(
        (
            "",
            "## Formal Full-Training Rows",
            "",
            "| Framework | Dataset | Config | Steps | Data Env | Eval Artifact | Metric Scope | Status |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        )
    )
    for row in payload["formal_training_rows"]:
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['config'])}` | "
            f"`{row['max_train_steps']}` | "
            f"`{_escape(row['train_manifest_env'])}` / `{_escape(row['val_manifest_env'])}` | "
            f"`{_escape(row['metric_artifact'])}` | "
            f"{_escape(row['metric_scope'])} | "
            f"`{_escape(row['status'])}` |"
        )

    lines.extend(
        (
            "",
            "## Unified Horizontal Evaluation",
            "",
            "| Dataset | Metric Gate | Artifact Inputs | Matrix Command |",
            "| --- | --- | --- | --- |",
        )
    )
    for row in payload["evaluation_rows"]:
        lines.append(
            "| "
            f"{_escape(row['dataset'])} | "
            f"{_escape(row['metric_gate'])} | "
            f"{_inline_code_list(row['official_artifact_envs'])} | "
            f"`{_escape(row['readiness_command'])}` |"
        )

    lines.extend(
        (
            "",
            "## Global Commands",
            "",
            "```bash",
            str(payload["global_commands"]["public_review_bundle"]),
            "",
            str(payload["global_commands"]["dwc_all_trainability"]),
            "",
            str(payload["global_commands"]["horizontal_readiness"]),
            "```",
            "",
            "## Claim Boundary",
            "",
            str(payload["claim_boundary"]),
        )
    )
    return "\n".join(lines)


def write_training_launch_matrix(
    payload: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write launch matrix JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_launch_matrix(payload) + "\n", encoding="utf-8")


def render_training_launch_matrix(*, output_format: str = "markdown") -> str:
    """Render the default launch matrix in one of the supported formats."""

    payload = build_training_launch_matrix()
    if output_format == "markdown":
        return render_markdown_launch_matrix(payload)
    if output_format == "json":
        return json.dumps(payload, indent=2, sort_keys=True)
    raise ValueError(f"Unsupported output format: {output_format}")


def _dataset_row(entry: DatasetPlanEntry, *, output_root: str, device: str) -> dict[str, Any]:
    case_id = _case_id(entry.dataset)
    slug = _dataset_slug(entry.dataset)
    manifest_env, root_env = _dataset_envs(entry.dataset)
    trainability_command = _trainability_command(
        case_id=case_id,
        dataset=entry.dataset,
        output=f"{output_root}/trainability/{slug}.json",
        device=device,
    )
    dwc_trainability_command = _trainability_command(
        case_id=case_id,
        dataset=entry.dataset,
        output=f"{output_root}/trainability/{slug}_dwc.json",
        device=device,
        manifest_env=manifest_env,
        root_env=root_env,
    )
    return {
        "dataset": entry.dataset,
        "priority": entry.priority,
        "adapter": entry.adapter,
        "public_fixture_manifest": entry.public_fixture_manifest,
        "public_fixture_root": entry.public_fixture_root,
        "public_train_config": entry.public_train_config,
        "trainability_case_id": case_id,
        "public_train_command": _trainer_command(entry.public_train_config),
        "public_trainability_command": trainability_command,
        "dwc_manifest_env": manifest_env,
        "dwc_window_root_env": root_env,
        "dwc_train_command": _trainer_command(
            entry.public_train_config,
            manifest_env=manifest_env,
            root_env=root_env,
            run_id=f"starvla_drive_{slug}",
        ),
        "dwc_trainability_command": dwc_trainability_command,
        "metric_gate": entry.metric_gate,
        "dwc_trajectory_gate_status": _dwc_trajectory_gate_status(entry.dataset),
        "status": "ready" if entry.public_train_config and case_id else "missing_launch_metadata",
        "dataset_status": entry.status,
        "next_evidence": list(entry.next_evidence),
        "expected_artifacts": [
            f"{output_root}/trainability/{slug}_dwc.json",
            f"{output_root}/coverage/{slug}_coverage.json",
            f"{output_root}/sota_readiness/{slug}_readiness.json",
        ],
    }


def _formal_training_row(entry: FormalTrainingPlanEntry) -> dict[str, Any]:
    train_command = (
        "accelerate launch --num_processes 16 --mixed_precision bf16 "
        f"starVLA/training/train_starvla.py --config_yaml {entry.config} "
        f"--run_id={entry.run_id} --run_root_dir=\"${entry.run_root_env}\" "
        f"--datasets.vla_data.manifest_path=\"${entry.train_manifest_env}\" "
        f"--datasets.vla_data.window_root=\"${entry.train_root_env}\" "
        f"--datasets.vla_data.image_root=\"${entry.train_root_env}\" "
        f"--trainer.max_train_steps={entry.max_train_steps}"
    )
    eval_command = (
        "python3 -m starVLA.eval.nuscenes_planning_eval "
        f"--config-yaml {entry.config} "
        f"--manifest-path \"${entry.val_manifest_env}\" "
        f"--window-root \"${entry.val_root_env}\" "
        f"--image-root \"${entry.val_root_env}\" "
        f"--checkpoint-path \"${entry.run_root_env}/{entry.run_id}/final_model\" "
        f"--output-path \"${entry.run_root_env}/{entry.run_id}/{entry.metric_artifact}\""
    )
    return {
        "run_id": entry.run_id,
        "framework": entry.framework_name,
        "dataset": entry.dataset,
        "priority": entry.priority,
        "config": entry.config,
        "train_manifest_env": entry.train_manifest_env,
        "train_root_env": entry.train_root_env,
        "val_manifest_env": entry.val_manifest_env,
        "val_root_env": entry.val_root_env,
        "run_root_env": entry.run_root_env,
        "max_train_steps": entry.max_train_steps,
        "accelerator": entry.accelerator,
        "train_command": train_command,
        "eval_command": eval_command,
        "metric_artifact": entry.metric_artifact,
        "metric_scope": entry.metric_scope,
        "status": entry.status,
        "claim_boundary": entry.claim_boundary,
        "done_check": list(entry.done_check),
    }


def _algorithm_row(
    entry: ReproductionPlanEntry,
    *,
    dataset_rows: Mapping[str, Mapping[str, Any]],
    output_root: str,
    device: str,
) -> dict[str, Any]:
    dataset_row = dataset_rows.get(entry.dataset, {})
    case_id = str(dataset_row.get("trainability_case_id", ""))
    slug = _framework_slug(entry.framework_name)
    manifest_env = str(dataset_row.get("dwc_manifest_env", ""))
    root_env = str(dataset_row.get("dwc_window_root_env", ""))
    issues = _algorithm_issues(entry, case_id=case_id, dataset_row=dataset_row)
    return {
        "framework": entry.framework_name,
        "family": entry.family,
        "dataset": entry.dataset,
        "adapter": entry.adapter,
        "public_train_config": entry.smoke_config,
        "public_manifest_path": entry.manifest_path,
        "public_window_root": entry.window_root,
        "trainability_case_id": case_id,
        "public_train_command": _trainer_command(entry.smoke_config),
        "public_trainability_command": _trainability_command(
            case_id=case_id,
            dataset=entry.dataset,
            framework=entry.framework_name,
            output=f"{output_root}/trainability/{slug}.json",
            device=device,
        ),
        "dwc_manifest_env": manifest_env,
        "dwc_window_root_env": root_env,
        "dwc_train_command": _trainer_command(
            entry.smoke_config,
            manifest_env=manifest_env,
            root_env=root_env,
            run_id=f"starvla_drive_{slug}",
        ),
        "dwc_trainability_command": _trainability_command(
            case_id=case_id,
            dataset=entry.dataset,
            framework=entry.framework_name,
            output=f"{output_root}/trainability/{slug}_dwc.json",
            device=device,
            manifest_env=manifest_env,
            root_env=root_env,
        ),
        "metric_gate": entry.public_metric_gate,
        "claim_level": entry.claim_level,
        "upstream_reference_url": entry.upstream_reference_url,
        "current_status": entry.current_status,
        "next_evidence": list(entry.next_evidence),
        "issues": issues,
        "status": "ready" if not issues else "missing_launch_metadata",
    }


def _evaluation_row(entry: DatasetPlanEntry, *, output_root: str) -> dict[str, Any]:
    slug = _dataset_slug(entry.dataset)
    official_envs = list(OFFICIAL_GATE_INPUTS.get(entry.dataset, ()))
    return {
        "dataset": entry.dataset,
        "priority": entry.priority,
        "metric_gate": entry.metric_gate,
        "official_artifact_envs": official_envs,
        "leaderboard_artifact": f"{output_root}/leaderboard/{slug}.json",
        "coverage_artifact": f"{output_root}/coverage/{slug}_coverage.json",
        "sota_readiness_artifact": f"{output_root}/sota_readiness/{slug}_readiness.json",
        "readiness_command": _readiness_command(output_root=output_root, slug=slug),
        "comparison_surface": "starVLA.eval.unified_leaderboard + starVLA.tools.audit_dwc_sota_readiness",
        "status": "official_or_debug_gate_defined",
    }


def _global_commands(*, output_root: str, device: str) -> dict[str, str]:
    return {
        "launch_matrix": (
            "python3 -m starVLA.tools.export_training_launch_matrix "
            f"--output-json {output_root}/launch_matrix.json "
            f"--output-md {output_root}/launch_matrix.md"
        ),
        "public_review_bundle": (
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.build_review_evidence_bundle "
            f"--output-dir {output_root}/public_review"
        ),
        "dwc_all_trainability": _ready_real_dataset_trainability_command(
            output=f"{output_root}/trainability/all_ready_real_dwc.json",
            device=device,
        ),
        "official_blockers": (
            "python3 -m starVLA.tools.audit_official_blockers "
            "--navsim-metrics \"$STARVLA_NAVSIM_METRICS_ARTIFACT\" "
            "--waymo-rfs \"$STARVLA_WAYMO_RFS_ARTIFACT\" "
            "--waymo-submission \"$STARVLA_WAYMO_SUBMISSION_ARTIFACT\" "
            "--bench2drive-score \"$STARVLA_BENCH2DRIVE_SCORE_ARTIFACT\" "
            "--bench2drive-control-export \"$STARVLA_BENCH2DRIVE_CONTROL_EXPORT\" "
            f"--output-json {output_root}/official_blockers.json "
            f"--output-md {output_root}/official_blockers.md"
        ),
        "horizontal_readiness": _readiness_command(output_root=output_root, slug="all"),
        "nuscenes_full_results": (
            "python3 -m starVLA.tools.collect_nuscenes_full_results "
            '--run-root "$STARVLA_DWC_RUN_ROOT" '
            '--run-suffix "$STARVLA_NUSCENES_FULL_RUN_SUFFIX" '
            f"--output-json {output_root}/leaderboard/nuscenes_full_results.json "
            f"--output-md {output_root}/leaderboard/nuscenes_full_results.md "
            f"--output-leaderboard-json {output_root}/leaderboard/nuscenes_full_leaderboard.json"
        ),
    }


def _trainer_command(
    config_path: str | None,
    *,
    manifest_env: str | None = None,
    root_env: str | None = None,
    run_id: str = "starvla_drive_public_smoke",
) -> str:
    if not config_path:
        return "not_applicable"
    parts = [
        "python3 -m starVLA.training.train_starvla",
        f"--config_yaml {config_path}",
        f"--run_id=${{STARVLA_RUN_ID:-{run_id}}}",
        "--run_root_dir=${STARVLA_RUN_ROOT:-outputs/train}",
        "--seed=42",
        "--wandb_entity=${WANDB_ENTITY:-starvla}",
        "--wandb_project=${WANDB_PROJECT:-starvla-drive}",
        "--is_debug=false",
        "--version_id=0.21",
    ]
    if manifest_env:
        parts.append(f'--datasets.vla_data.manifest_path="{manifest_env}"')
    if root_env:
        parts.append(f'--datasets.vla_data.window_root="{root_env}"')
        parts.append(f'--datasets.vla_data.image_root="{root_env}"')
    return " ".join(parts)


def _trainability_command(
    *,
    case_id: str,
    dataset: str,
    output: str,
    device: str,
    framework: str | None = None,
    manifest_env: str | None = None,
    root_env: str | None = None,
) -> str:
    parts = [
        "KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke",
    ]
    if _is_p2_dataset(dataset):
        parts.append("--include-p2")
    parts.extend((f"--case {case_id}", f"--device {device}", f"--output {output}"))
    if framework:
        parts.append(f"--framework {framework}")
    if manifest_env or root_env:
        manifest_flag, root_flag = _dataset_flags(dataset)
        if manifest_env:
            parts.append(f'{manifest_flag} "{manifest_env}"')
        if root_env:
            parts.append(f'{root_flag} "{root_env}"')
    return " ".join(parts)


def _readiness_command(*, output_root: str, slug: str) -> str:
    trainability_artifact = (
        f"{output_root}/trainability/all_ready_real_dwc.json"
        if slug == "all"
        else f"{output_root}/trainability/{slug}_dwc.json"
    )
    return (
        "python3 -m starVLA.tools.audit_dwc_sota_readiness "
        f"--trainability-artifact {trainability_artifact} "
        f"--leaderboard-artifact {output_root}/leaderboard/{slug}.json "
        f"--official-gates-artifact {output_root}/official_benchmark_gates.json "
        f"--dwc-audit-artifact {output_root}/audits/dwc_gate_inputs.json "
        f"--official-blockers-artifact {output_root}/official_blockers.json "
        "--required-trainability-scope real_or_private_scratch "
        f"--output-json {output_root}/sota_readiness/{slug}_readiness.json "
        f"--output-md {output_root}/sota_readiness/{slug}_readiness.md"
    )


def _ready_real_dataset_trainability_command(*, output: str, device: str) -> str:
    datasets = [dataset for dataset in DATASET_OVERRIDE_FLAGS if not _is_dwc_trajectory_blocked(dataset)]
    parts = [
        "KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke",
        f"--device {device}",
        f"--output {output}",
    ]
    if any(_is_p2_dataset(dataset) for dataset in datasets):
        parts.append("--include-p2")
    for dataset in datasets:
        parts.append(f"--case {_case_id(dataset)}")
    parts.append(_dataset_env_overrides(datasets))
    return " ".join(part for part in parts if part)


def _dataset_env_overrides(datasets: Sequence[str]) -> str:
    overrides: list[str] = []
    for dataset in datasets:
        manifest_env, root_env = _dataset_envs(dataset)
        manifest_flag, root_flag = _dataset_flags(dataset)
        overrides.append(f'{manifest_flag} "{manifest_env}"')
        overrides.append(f'{root_flag} "{root_env}"')
    return " ".join(overrides)


def _algorithm_issues(
    entry: ReproductionPlanEntry,
    *,
    case_id: str,
    dataset_row: Mapping[str, Any],
) -> list[str]:
    issues: list[str] = []
    if not dataset_row:
        issues.append(f"missing dataset launch row: {entry.dataset}")
    if not case_id:
        issues.append(f"missing trainability case for dataset: {entry.dataset}")
    for label, path in (
        ("smoke_config", entry.smoke_config),
        ("manifest_path", entry.manifest_path),
        ("window_root", entry.window_root),
    ):
        if not Path(path).exists():
            issues.append(f"{label} does not exist: {path}")
    return issues


def _case_id(dataset: str) -> str:
    try:
        return CASE_BY_DATASET[dataset]
    except KeyError as exc:
        raise ValueError(f"missing launch case for dataset: {dataset}") from exc


def _dataset_flags(dataset: str) -> tuple[str, str]:
    try:
        return DATASET_OVERRIDE_FLAGS[dataset]
    except KeyError as exc:
        raise ValueError(f"missing DWC override flags for dataset: {dataset}") from exc


def _dataset_envs(dataset: str) -> tuple[str, str]:
    try:
        prefix = DATASET_ENV_PREFIX[dataset]
    except KeyError as exc:
        raise ValueError(f"missing DWC env prefix for dataset: {dataset}") from exc
    return f"$STARVLA_DWC_{prefix}_MANIFEST", f"$STARVLA_DWC_{prefix}_WINDOW_ROOT"


def _dataset_slug(dataset: str) -> str:
    try:
        return DATASET_SLUG[dataset]
    except KeyError as exc:
        raise ValueError(f"missing dataset slug for dataset: {dataset}") from exc


def _framework_slug(framework: str) -> str:
    chars = []
    for char in framework:
        if char.isalnum():
            chars.append(char.lower())
        else:
            chars.append("_")
    return "".join(chars).strip("_")


def _is_p2_dataset(dataset: str) -> bool:
    entry_by_dataset = {entry.dataset: entry for entry in DATASET_PLAN}
    return entry_by_dataset[dataset].priority == "P2"


def _dwc_trajectory_gate_status(dataset: str) -> str:
    try:
        return DWC_TRAJECTORY_GATE_STATUS[dataset]
    except KeyError as exc:
        raise ValueError(f"missing DWC trajectory gate status for dataset: {dataset}") from exc


def _is_dwc_trajectory_blocked(dataset: str) -> bool:
    return _dwc_trajectory_gate_status(dataset).startswith("blocked")


def _inline_code_list(values: object) -> str:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export StarVLA-Drive dataset/framework training launch matrix.")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--output", help="Optional single output path for --format.")
    parser.add_argument("--output-json", help="Optional JSON output path.")
    parser.add_argument("--output-md", help="Optional Markdown output path.")
    parser.add_argument("--output-root", default="${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}")
    parser.add_argument("--device", default="cuda_if_available")
    args = parser.parse_args(argv)

    payload = build_training_launch_matrix(output_root=args.output_root, device=args.device)
    write_training_launch_matrix(payload, output_json=args.output_json, output_md=args.output_md)
    if args.output:
        rendered = (
            render_markdown_launch_matrix(payload)
            if args.format == "markdown"
            else json.dumps(payload, indent=2, sort_keys=True)
        )
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered + "\n", encoding="utf-8")
    elif not args.output_json and not args.output_md:
        rendered = (
            render_markdown_launch_matrix(payload)
            if args.format == "markdown"
            else json.dumps(payload, indent=2, sort_keys=True)
        )
        print(rendered)
    return 0 if not payload["summary"]["missing_algorithm_rows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
