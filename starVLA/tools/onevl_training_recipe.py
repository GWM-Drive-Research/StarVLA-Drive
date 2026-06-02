"""Generate StarVLA-managed OneVL training recipes from upstream scripts.

The generated recipe mirrors the released OneVL NAVSIM three-stage ms-swift
flow while keeping local paths configurable and reviewable from StarVLA.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_onevl_training_recipe_v1"
PREFLIGHT_FORMAT_VERSION = "starvla_onevl_training_preflight_v1"
UPSTREAM_TRAINING_ROOT = "third_party/onevl_training"

REQUIRED_UPSTREAM_TRAINING_FILES = (
    "swift/model/models/latent_cot.py",
    "swift/template/templates/qwen.py",
    "swift/loss/latent_cot.py",
    "run_script/train/navsim/sft_distributed_stage0_vis4_txt2_bs64.sh",
    "run_script/train/navsim/sft_distributed_stage1_vis4_txt2_bs64.sh",
    "run_script/train/navsim/sft_distributed_stage2_vis4_txt2_bs64.sh",
)


@dataclass(frozen=True)
class OneVLTrainingStage:
    name: str
    script: str
    command: str
    env: Mapping[str, str]
    output_dir: str
    log_path: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "script": self.script,
            "command": self.command,
            "env": dict(self.env),
            "output_dir": self.output_dir,
            "log_path": self.log_path,
            "description": self.description,
        }


@dataclass(frozen=True)
class OneVLTrainingRecipe:
    stages: tuple[OneVLTrainingStage, ...]
    training_root: str = UPSTREAM_TRAINING_ROOT

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT_VERSION,
            "training_root": self.training_root,
            "stages": [stage.to_dict() for stage in self.stages],
        }


@dataclass(frozen=True)
class WrittenOneVLTrainingRecipe:
    recipe_json: Path
    stage_scripts: tuple[Path, ...]


def _bool(value: bool) -> str:
    return "true" if value else "false"


def _swift_command(
    *,
    swift_bin: str,
    model: str,
    model_type: str,
    dataset: str,
    output_dir: str,
    template: str | None,
    num_train_epochs: int,
    per_device_train_batch_size: int,
    per_device_eval_batch_size: int,
    learning_rate: str,
    gradient_accumulation_steps: int,
    save_strategy: str | None,
    eval_strategy: str | None,
    save_steps: int | None,
    eval_steps: int | None,
    max_steps: int | None,
    save_total_limit: int,
    logging_steps: int,
    freeze_vit: bool,
    freeze_llm: bool,
    freeze_aligner: bool,
    dataloader_num_workers: int,
    gradient_checkpointing: bool,
    deepspeed: str,
    resume_from_checkpoint: str | None = None,
) -> str:
    parts = [
        f'"{swift_bin}" sft',
        f'--model "{model}"',
        f"--model_type {model_type}",
    ]
    if template is not None:
        parts.append(f"--template {template}")
    parts.extend(
        [
            "--train_type full",
            f'--dataset "{dataset}"',
            "--torch_dtype bfloat16",
            f"--num_train_epochs {num_train_epochs}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--per_device_eval_batch_size {per_device_eval_batch_size}",
            f"--learning_rate {learning_rate}",
            "--loss_type latent_cot",
            "--lr_scheduler_type cosine",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
        ]
    )
    if save_strategy is not None:
        parts.append(f"--save_strategy {save_strategy}")
    if eval_strategy is not None:
        parts.append(f"--eval_strategy {eval_strategy}")
    if save_steps is not None:
        parts.append(f"--save_steps {save_steps}")
    if eval_steps is not None:
        parts.append(f"--eval_steps {eval_steps}")
    if max_steps is not None:
        parts.append(f"--max_steps {max_steps}")
    parts.extend(
        [
            f"--save_total_limit {save_total_limit}",
            f"--logging_steps {logging_steps}",
            "--max_length 4096",
            "--warmup_steps 100",
            "--weight_decay 0.05",
            f"--freeze_vit {_bool(freeze_vit)}",
            f"--freeze_llm {_bool(freeze_llm)}",
            f"--freeze_aligner {_bool(freeze_aligner)}",
            f"--dataloader_num_workers {dataloader_num_workers}",
            f'--output_dir "{output_dir}"',
        ]
    )
    if gradient_checkpointing:
        parts.append("--gradient_checkpointing true")
    parts.append(f"--deepspeed {deepspeed}")
    if resume_from_checkpoint:
        parts.append(f'--resume_from_checkpoint "{resume_from_checkpoint}"')
    return " \\\n  ".join(parts)


def _latent_env(
    *,
    qwen_model_path: str,
    visual_aux_model_path: str,
    freeze_main_model: bool,
) -> dict[str, str]:
    return {
        "LATENT_COT_C_THOUGHT": "2",
        "LATENT_COT_C_THOUGHT_VISUAL": "4",
        "LATENT_COT_AUX_MODEL_PATH": qwen_model_path,
        "LATENT_COT_VISUAL_AUX_MODEL_PATH": visual_aux_model_path,
        "LATENT_COT_EXPLAIN_LOSS_WEIGHT": "1.0",
        "LATENT_COT_VISUAL_EXPLAIN_LOSS_WEIGHT": "0.1",
        "LATENT_COT_AUX_VISUAL_CONDITION": "true",
        "LATENT_COT_VISUAL_AUX_VISUAL_CONDITION": "true",
        "LATENT_COT_USE_SEPARATE_VISUAL_LATENT_TOKENS": "true",
        "LATENT_COT_FREEZE_VISUAL_AUX_DECODER": "false",
        "LATENT_COT_FREEZE_AUX_DECODER": "false",
        "LATENT_COT_FREEZE_MAIN_MODEL": _bool(freeze_main_model),
        "LATENT_COT_LATENT_CE_LOSS": "true",
        "LATENT_COT_LATENT_USE_ALL_SUBTOKENS": "true",
        "LATENT_COT_USE_ORIGINAL_VOCAB": "true",
    }


def build_onevl_training_recipe(
    *,
    qwen_model_path: str,
    visual_aux_model_path: str,
    dataset_path: str,
    output_root: str,
    stage0_model_path: str | None = None,
    stage1_model_path: str | None = None,
    pythonpath_prefix: str = UPSTREAM_TRAINING_ROOT,
    swift_bin: str = "swift",
    max_steps: int | None = None,
    save_steps: int | None = None,
    image_root: str | None = None,
    per_device_train_batch_size: int | None = None,
    deepspeed: str = "zero2",
    stage2_resume_from_checkpoint: str | None = None,
) -> OneVLTrainingRecipe:
    """Build the three-stage OneVL NAVSIM training recipe."""

    stage0_output = str(Path(output_root) / "stage0_sft")
    stage1_output = str(Path(output_root) / "stage1_aux_init")
    stage2_output = str(Path(output_root) / "stage2_e2e")
    stage_log_root = Path(output_root) / "logs"
    stage1_input_model = stage0_model_path or stage0_output
    stage2_input_model = stage1_model_path or stage1_output
    base_env = {"PYTHONPATH_PREFIX": pythonpath_prefix}
    if image_root:
        base_env = {**base_env, "ROOT_IMAGE_DIR": image_root}

    stage0 = OneVLTrainingStage(
        name="stage0_sft",
        script="run_script/train/navsim/sft_distributed_stage0_vis4_txt2_bs64.sh",
        output_dir=stage0_output,
        log_path=str(stage_log_root / "stage0_sft.log"),
        description="Warm-up SFT on OneVL vis4/text2 NAVSIM data with vanilla qwen3_vl.",
        env=base_env,
        command=_swift_command(
            swift_bin=swift_bin,
            model=qwen_model_path,
            model_type="qwen3_vl",
            dataset=dataset_path,
            output_dir=stage0_output,
            template=None,
            num_train_epochs=2,
            per_device_train_batch_size=per_device_train_batch_size or 2,
            per_device_eval_batch_size=4,
            learning_rate="4e-5",
            gradient_accumulation_steps=1,
            save_strategy=None,
            eval_strategy=None,
            save_steps=save_steps if save_steps is not None else 500,
            eval_steps=500,
            max_steps=max_steps,
            save_total_limit=3,
            logging_steps=5,
            freeze_vit=False,
            freeze_llm=False,
            freeze_aligner=False,
            dataloader_num_workers=8,
            gradient_checkpointing=False,
            deepspeed=deepspeed,
        ),
    )
    stage1 = OneVLTrainingStage(
        name="stage1_aux_init",
        script="run_script/train/navsim/sft_distributed_stage1_vis4_txt2_bs64.sh",
        output_dir=stage1_output,
        log_path=str(stage_log_root / "stage1_aux_init.log"),
        description="Initialize OneVL latent CoT auxiliary decoders with main model frozen.",
        env={**base_env, **_latent_env(qwen_model_path=qwen_model_path, visual_aux_model_path=visual_aux_model_path, freeze_main_model=True)},
        command=_swift_command(
            swift_bin=swift_bin,
            model=stage1_input_model,
            model_type="qwen3_vl_latent_cot",
            dataset=dataset_path,
            output_dir=stage1_output,
            template="qwen3_vl_latent_cot",
            num_train_epochs=1,
            per_device_train_batch_size=per_device_train_batch_size or 1,
            per_device_eval_batch_size=4,
            learning_rate="1e-4",
            gradient_accumulation_steps=2,
            save_strategy="epoch",
            eval_strategy="epoch",
            save_steps=None,
            eval_steps=None,
            max_steps=max_steps,
            save_total_limit=3,
            logging_steps=5,
            freeze_vit=True,
            freeze_llm=True,
            freeze_aligner=True,
            dataloader_num_workers=4,
            gradient_checkpointing=True,
            deepspeed=deepspeed,
        ),
    )
    stage2 = OneVLTrainingStage(
        name="stage2_e2e",
        script="run_script/train/navsim/sft_distributed_stage2_vis4_txt2_bs64.sh",
        output_dir=stage2_output,
        log_path=str(stage_log_root / "stage2_e2e.log"),
        description="End-to-end OneVL latent CoT fine-tuning with all components unfrozen.",
        env={**base_env, **_latent_env(qwen_model_path=qwen_model_path, visual_aux_model_path=visual_aux_model_path, freeze_main_model=False)},
        command=_swift_command(
            swift_bin=swift_bin,
            model=stage2_input_model,
            model_type="qwen3_vl_latent_cot",
            dataset=dataset_path,
            output_dir=stage2_output,
            template="qwen3_vl_latent_cot",
            num_train_epochs=5,
            per_device_train_batch_size=per_device_train_batch_size or 1,
            per_device_eval_batch_size=4,
            learning_rate="1e-4",
            gradient_accumulation_steps=2,
            save_strategy=None,
            eval_strategy=None,
            save_steps=save_steps if save_steps is not None else 500,
            eval_steps=500,
            max_steps=max_steps,
            save_total_limit=10,
            logging_steps=5,
            freeze_vit=False,
            freeze_llm=False,
            freeze_aligner=False,
            dataloader_num_workers=4,
            gradient_checkpointing=True,
            deepspeed=deepspeed,
            resume_from_checkpoint=stage2_resume_from_checkpoint,
        ),
    )
    return OneVLTrainingRecipe((stage0, stage1, stage2))


def check_onevl_training_inputs(
    *,
    repo_root: str | Path = ".",
    training_root: str | Path = UPSTREAM_TRAINING_ROOT,
    qwen_model_path: str | Path,
    visual_aux_model_path: str | Path,
    dataset_path: str | Path,
    swift_bin: str = "swift",
    max_rows: int = 32,
) -> dict[str, Any]:
    """Preflight upstream OneVL training inputs before launching ms-swift."""

    root = Path(repo_root)
    upstream = _resolve_path(root, training_root)
    qwen = _resolve_path(root, qwen_model_path)
    visual_aux = _resolve_path(root, visual_aux_model_path)
    dataset = _resolve_path(root, dataset_path)
    missing_upstream = [rel for rel in REQUIRED_UPSTREAM_TRAINING_FILES if not (upstream / rel).exists()]
    dataset_check = _check_training_jsonl(dataset, max_rows=max_rows)
    swift_check = _check_swift_command(swift_bin)

    issues: list[str] = []
    if not upstream.exists():
        issues.append("missing training_root")
    if missing_upstream:
        issues.append(f"missing upstream training files: {len(missing_upstream)}")
    if not qwen.exists():
        issues.append("missing qwen_model_path")
    if not visual_aux.exists():
        issues.append("missing visual_aux_model_path")
    if not dataset.exists():
        issues.append("missing dataset_path")
    if dataset_check["invalid_rows"]:
        issues.append(f"invalid dataset rows: {dataset_check['invalid_rows']}")
    if not swift_check["ok"]:
        issues.append("swift command unavailable")

    return {
        "format": PREFLIGHT_FORMAT_VERSION,
        "status": "passed" if not issues else "blocked",
        "training_root": str(upstream),
        "qwen_model_path": str(qwen),
        "visual_aux_model_path": str(visual_aux),
        "dataset_path": str(dataset),
        "required_upstream_files": list(REQUIRED_UPSTREAM_TRAINING_FILES),
        "missing_upstream_files": missing_upstream,
        "dataset": dataset_check,
        "swift_command": swift_check,
        "issues": issues,
        "claim_boundary": (
            "This preflight validates upstream OneVL training inputs and command availability only. "
            "It is not finite-loss, checkpoint, or reproduction evidence."
        ),
    }


def _resolve_path(root: Path, path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def _check_training_jsonl(path: Path, *, max_rows: int) -> dict[str, Any]:
    if not path.exists():
        return {
            "exists": False,
            "rows_scanned": 0,
            "valid_rows": 0,
            "invalid_rows": 0,
            "invalid_examples": [],
        }
    rows_scanned = 0
    valid_rows = 0
    invalid_examples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if rows_scanned >= max_rows:
                break
            stripped = line.strip()
            if not stripped:
                continue
            rows_scanned += 1
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                invalid_examples.append({"line": line_number, "reason": f"json_decode: {exc.msg}"})
                continue
            reasons = _training_row_issues(row)
            if reasons:
                invalid_examples.append({"line": line_number, "reason": "; ".join(reasons)})
            else:
                valid_rows += 1
    return {
        "exists": True,
        "rows_scanned": rows_scanned,
        "valid_rows": valid_rows,
        "invalid_rows": len(invalid_examples),
        "invalid_examples": invalid_examples[:10],
    }


def _training_row_issues(row: Any) -> list[str]:
    if not isinstance(row, dict):
        return ["row is not an object"]
    issues: list[str] = []
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        issues.append("messages must contain user and assistant turns")
    else:
        assistant = messages[-1]
        assistant_content = assistant.get("content") if isinstance(assistant, dict) else ""
        if not isinstance(assistant_content, str) or "<answer>" not in assistant_content:
            issues.append("assistant content must contain <answer>")
        if "<|latent-vis|>" not in assistant_content:
            issues.append("assistant content must contain visual latent tokens")
        if "<|latent|>" not in assistant_content:
            issues.append("assistant content must contain language latent tokens")
    images = row.get("images")
    if not isinstance(images, list) or not images or not all(isinstance(item, str) and item for item in images):
        issues.append("images must be a non-empty string list")
    future_image_tokens = row.get("future_image_tokens")
    if not isinstance(future_image_tokens, str) or "<|visual token" not in future_image_tokens:
        issues.append("future_image_tokens must contain visual tokens")
    return issues


def _check_swift_command(swift_bin: str) -> dict[str, Any]:
    resolved = shutil.which(swift_bin) if not Path(swift_bin).exists() else swift_bin
    if not resolved:
        return {"ok": False, "command": swift_bin, "resolved": "", "returncode": None, "stdout": "", "stderr": "not found"}
    proc = subprocess.run([resolved, "sft", "--help"], check=False, text=True, capture_output=True)
    return {
        "ok": proc.returncode == 0,
        "command": swift_bin,
        "resolved": resolved,
        "checked_argv": [resolved, "sft", "--help"],
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip()[:1000],
        "stderr": _sanitize_local_paths(proc.stderr.strip())[:1000],
    }


def _sanitize_local_paths(text: str) -> str:
    sanitized = text
    for path, replacement in ((Path.cwd(), "${PWD}"), (Path.home(), "${HOME}")):
        raw = str(path)
        if raw:
            sanitized = sanitized.replace(raw, replacement)
    return sanitized


def _render_stage_script(stage: OneVLTrainingStage, *, training_root: str) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'cd "{training_root}"',
        "",
        "# Mirrors upstream OneVL distributed shell scripts while keeping a CPU-safe fallback for preflight rendering.",
        'if [ -z "${NPROC_PER_NODE:-}" ]; then',
        "  if command -v nvidia-smi >/dev/null 2>&1; then",
        '    NPROC_PER_NODE="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d \' \')"',
        "  else",
        '    NPROC_PER_NODE="1"',
        "  fi",
        "  export NPROC_PER_NODE",
        "fi",
        'if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ "${NPROC_PER_NODE}" -gt 0 ]; then',
        '  CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NPROC_PER_NODE-1)))"',
        "  export CUDA_VISIBLE_DEVICES",
        "fi",
        'export NNODES="${WORKER_NUM:-${NNODES:-1}}"',
        'export NODE_RANK="${ROLE_INDEX:-${NODE_RANK:-0}}"',
        'export MASTER_ADDR="${WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"',
        'export MASTER_PORT="${WORKER_0_PORT:-${MASTER_PORT:-29500}}"',
        "export PYTHONUNBUFFERED=1",
        "export TF_CPP_MIN_LOG_LEVEL=3",
    ]
    pythonpath_prefix = stage.env.get("PYTHONPATH_PREFIX")
    if pythonpath_prefix:
        lines.append(f"export PYTHONPATH={pythonpath_prefix}:${{PYTHONPATH:-}}")
    for key, value in stage.env.items():
        if key == "PYTHONPATH_PREFIX":
            continue
        lines.append(f'export {key}="{value}"')
    lines.extend(
        [
            f'LOG_PATH="{stage.log_path}"',
            'mkdir -p "$(dirname "${LOG_PATH}")"',
            "{",
            stage.command,
            '} 2>&1 | tee "${LOG_PATH}"',
        ]
    )
    return "\n".join(lines) + "\n"


def write_onevl_training_recipe(
    recipe: OneVLTrainingRecipe,
    output_dir: str | Path,
    *,
    overwrite: bool = True,
) -> WrittenOneVLTrainingRecipe:
    """Write a JSON recipe plus one executable shell script per stage."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    recipe_json = output / "onevl_training_recipe.json"
    if recipe_json.exists() and not overwrite:
        raise FileExistsError(f"recipe already exists: {recipe_json}")
    recipe_json.write_text(json.dumps(recipe.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    scripts = []
    for stage in recipe.stages:
        script_path = output / f"{stage.name}.sh"
        if script_path.exists() and not overwrite:
            raise FileExistsError(f"stage script already exists: {script_path}")
        script_path.write_text(_render_stage_script(stage, training_root=recipe.training_root), encoding="utf-8")
        os.chmod(script_path, 0o755)
        scripts.append(script_path)
    return WrittenOneVLTrainingRecipe(recipe_json=recipe_json, stage_scripts=tuple(scripts))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a StarVLA-managed OneVL training recipe.")
    parser.add_argument("--qwen-model-path", required=True)
    parser.add_argument("--visual-aux-model-path", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-root")
    parser.add_argument("--recipe-output-dir")
    parser.add_argument("--stage0-model-path")
    parser.add_argument("--stage1-model-path")
    parser.add_argument("--pythonpath-prefix", default=UPSTREAM_TRAINING_ROOT)
    parser.add_argument("--swift-bin", default="swift")
    parser.add_argument("--max-steps", type=int, help="Optional ms-swift max_steps override for smoke training.")
    parser.add_argument("--save-steps", type=int, help="Optional ms-swift save_steps override for smoke training.")
    parser.add_argument("--image-root", help="Optional ROOT_IMAGE_DIR for upstream ms-swift relative image paths.")
    parser.add_argument("--per-device-train-batch-size", type=int, help="Optional ms-swift per_device_train_batch_size override.")
    parser.add_argument("--deepspeed", default="zero2", help="ms-swift DeepSpeed config name or JSON path.")
    parser.add_argument("--stage2-resume-from-checkpoint", help="Optional ms-swift resume_from_checkpoint path for stage2_e2e only.")
    parser.add_argument("--no-overwrite", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--training-root", default=UPSTREAM_TRAINING_ROOT)
    parser.add_argument("--preflight-max-rows", type=int, default=32)
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)

    if args.preflight_only:
        payload = check_onevl_training_inputs(
            repo_root=args.repo_root,
            training_root=args.training_root,
            qwen_model_path=args.qwen_model_path,
            visual_aux_model_path=args.visual_aux_model_path,
            dataset_path=args.dataset_path,
            swift_bin=args.swift_bin,
            max_rows=args.preflight_max_rows,
        )
        rendered = json.dumps(payload, indent=2, sort_keys=True)
        if args.output_json:
            output_json = Path(args.output_json)
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(rendered + "\n", encoding="utf-8")
        print(json.dumps(payload, sort_keys=True))
        return 0 if payload["status"] == "passed" else 2

    if not args.output_root or not args.recipe_output_dir:
        raise SystemExit("--output-root and --recipe-output-dir are required unless --preflight-only is set")

    recipe = build_onevl_training_recipe(
        qwen_model_path=args.qwen_model_path,
        visual_aux_model_path=args.visual_aux_model_path,
        dataset_path=args.dataset_path,
        output_root=args.output_root,
        stage0_model_path=args.stage0_model_path,
        stage1_model_path=args.stage1_model_path,
        pythonpath_prefix=args.pythonpath_prefix,
        swift_bin=args.swift_bin,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        image_root=args.image_root,
        per_device_train_batch_size=args.per_device_train_batch_size,
        deepspeed=args.deepspeed,
        stage2_resume_from_checkpoint=args.stage2_resume_from_checkpoint,
    )
    written = write_onevl_training_recipe(recipe, args.recipe_output_dir, overwrite=not args.no_overwrite)
    print(
        json.dumps(
            {
                "format": FORMAT_VERSION,
                "recipe_json": str(written.recipe_json),
                "stage_scripts": [str(path) for path in written.stage_scripts],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
