"""Build and optionally submit upstream OneVL DLC jobs.

These jobs run the released OneVL repositories under ``third_party``. They are
for checkpoint parity, metric parity, and upstream training evidence, not for
StarVLA-native compatibility smokes.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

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
)

FORMAT_VERSION = "starvla_onevl_dlc_submission_v1"

OneVLPhase = Literal[
    "assets",
    "infer",
    "metric_exact",
    "train_all",
    "train_env_probe",
    "train_stage0",
    "train_stage1",
    "train_stage2",
    "reproduce",
]


@dataclass(frozen=True)
class OneVLDlcJob:
    phase: OneVLPhase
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
        return {
            "format": FORMAT_VERSION,
            "phase": self.phase,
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


def build_onevl_dlc_job(
    *,
    phase: OneVLPhase,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    resource_id: str = DEFAULT_RESOURCE_ID,
    image: str = DEFAULT_IMAGE,
    data_source_uri: str,
    data_mount: str = DEFAULT_DATA_MOUNT,
    code_root: str,
    output_root: str,
    suffix: str,
    model_path: str = "",
    manifest_path: str = "",
    test_set_path: str = "",
    image_base_path: str = "",
    navsim_ref_json: str = "",
    navsim_score_csv: str = "",
    navsim_score_txt: str = "",
    navsim_eval_command: str = "",
    navsim_token_map_csv: str = "",
    navsim_submission_pkl: str = "",
    navsim_predictions_json: str = "",
    navsim_eval_json: str = "",
    navsim_devkit_root: str = "",
    navsim_metric_cache: str = "",
    navsim_eval_python: str = "",
    inference_use_run_infer: bool = False,
    qwen_model_path: str = "",
    visual_aux_model_path: str = "",
    train_jsonl: str = "",
    swift_bin: str = "",
    training_max_steps: int | None = None,
    training_save_steps: int | None = None,
    training_image_root: str = "",
    training_batch_size: int | None = None,
    training_deepspeed: str = "",
    training_cuda_alloc_conf: str = "",
    training_stage0_model_path: str = "",
    training_stage1_model_path: str = "",
    training_stage2_resume_from_checkpoint: str = "",
    training_launch_mode: str = "swift_cli",
    worker_count: str = DEFAULT_WORKER_COUNT,
    worker_cpu: str = DEFAULT_WORKER_CPU,
    worker_gpu: str = DEFAULT_WORKER_GPU,
    worker_memory: str = DEFAULT_WORKER_MEMORY,
    worker_shared_memory: str = DEFAULT_WORKER_SHARED_MEMORY,
    priority: int = DEFAULT_PRIORITY,
    oversold_type: str = DEFAULT_OVERSOLD_TYPE,
    aimaster_args: str = DEFAULT_AIMASTER_ARGS,
) -> OneVLDlcJob:
    run_id = f"onevl_{phase}_{suffix}"
    display_name = f"starvla-onevl-{phase.replace('_', '-')}-{suffix}"
    if phase == "assets":
        command = _build_assets_command(code_root=code_root, output_root=output_root, run_id=run_id)
        claim_boundary = (
            "Downloads public OneVL/Qwen checkpoint assets into a CPFS-mounted output root. "
            "It is only asset materialization, not inference, training, or metric evidence."
        )
    elif phase == "reproduce":
        command = _build_reproduction_command(
            code_root=code_root,
            output_root=output_root,
            run_id=run_id,
            model_path=model_path,
            manifest_path=manifest_path,
            test_set_path=test_set_path,
            image_base_path=image_base_path,
            navsim_ref_json=navsim_ref_json,
            navsim_score_csv=navsim_score_csv,
            navsim_score_txt=navsim_score_txt,
            navsim_eval_command=navsim_eval_command,
            navsim_token_map_csv=navsim_token_map_csv,
            navsim_devkit_root=navsim_devkit_root,
            navsim_metric_cache=navsim_metric_cache,
            navsim_eval_python=navsim_eval_python,
            qwen_model_path=qwen_model_path,
            visual_aux_model_path=visual_aux_model_path,
            train_jsonl=train_jsonl,
            swift_bin=swift_bin,
            use_run_infer=_positive_int(worker_gpu) > 1,
        )
        claim_boundary = (
            "Runs the StarVLA-managed upstream-first OneVL reproduction chain in one DLC job: "
            "manifest export, checkpoint audit, upstream inference, prediction conversion, caller-provided "
            "official NAVSIM evaluator command, metric collection, and training recipe generation. "
            "The job is still not a faithful reproduction until its artifacts prove official metric parity "
            "and staged training parity."
        )
    elif phase == "infer":
        command = _build_infer_command(
            code_root=code_root,
            output_root=output_root,
            run_id=run_id,
            model_path=model_path,
            manifest_path=manifest_path,
            test_set_path=test_set_path,
            image_base_path=image_base_path,
            navsim_ref_json=navsim_ref_json,
            use_run_infer=inference_use_run_infer,
        )
        claim_boundary = (
            "Runs released OneVL inference code against a provided checkpoint and converts outputs into "
            "StarVLA/NAVSIM metric artifacts. It is a metric claim only after the official NAVSIM evaluator "
            "consumes the generated eval input and writes the reviewed metric JSON."
        )
    elif phase == "metric_exact":
        command = _build_exact_metric_command(
            code_root=code_root,
            output_root=output_root,
            run_id=run_id,
            navsim_submission_pkl=navsim_submission_pkl,
            navsim_score_csv=navsim_score_csv,
            navsim_predictions_json=navsim_predictions_json,
            navsim_eval_json=navsim_eval_json,
            navsim_devkit_root=navsim_devkit_root,
            navsim_metric_cache=navsim_metric_cache,
            navsim_eval_python=navsim_eval_python,
        )
        claim_boundary = (
            "Runs the NAVSIM run_pdm_score_from_submission.py entrypoint directly against an existing "
            "OneVL submission pickle and metric cache. This is script-level metric replay only; it does "
            "not prove checkpoint conversion, inference, or training parity by itself."
        )
    elif phase == "train_env_probe":
        command = _build_training_env_probe_command(
            code_root=code_root,
            output_root=output_root,
            run_id=run_id,
            qwen_model_path=qwen_model_path,
            swift_bin=swift_bin,
        )
        claim_boundary = (
            "Probes the upstream OneVL ms-swift GPU training environment in isolated subprocesses. "
            "It is diagnostic evidence only, not training or reproduction evidence."
        )
    else:
        command = _build_training_command(
            code_root=code_root,
            output_root=output_root,
            run_id=run_id,
            phase=phase,
            qwen_model_path=qwen_model_path,
            visual_aux_model_path=visual_aux_model_path,
            train_jsonl=train_jsonl,
            swift_bin=swift_bin,
            training_max_steps=training_max_steps,
            training_save_steps=training_save_steps,
            training_image_root=training_image_root,
            training_batch_size=training_batch_size,
            training_deepspeed=training_deepspeed,
            training_cuda_alloc_conf=training_cuda_alloc_conf,
            training_stage0_model_path=training_stage0_model_path,
            training_stage1_model_path=training_stage1_model_path,
            training_stage2_resume_from_checkpoint=training_stage2_resume_from_checkpoint,
            training_launch_mode=training_launch_mode,
        )
        claim_boundary = (
            "Runs the upstream OneVL ms-swift training recipe stage through third_party/onevl_training. "
            "For train_all, each stage is chained through the latest checkpoint produced by the previous "
            "stage. It is not a faithful reproduction until all stages complete and the resulting "
            "checkpoint passes the released-checkpoint and official NAVSIM metric gates."
        )
    return OneVLDlcJob(
        phase=phase,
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
        claim_boundary=claim_boundary,
    )


def _build_infer_command(
    *,
    code_root: str,
    output_root: str,
    run_id: str,
    model_path: str,
    manifest_path: str,
    test_set_path: str,
    image_base_path: str,
    navsim_ref_json: str,
    use_run_infer: bool = False,
) -> str:
    if test_set_path:
        test_set_setup = f"""TEST_SET_PATH="{test_set_path}"
test -f "${{TEST_SET_PATH}}"
"""
    else:
        test_set_setup = f"""python3 -m starVLA.tools.onevl_upstream_inference export-set \\
  --manifest "{manifest_path}" \\
  --output "${{WORK_DIR}}/onevl_navsim_test.json" \\
  --image-base-path "{image_base_path}" \\
  --action-horizon 8 \\
  --action-dim 3 \\
  --overwrite
TEST_SET_PATH="${{WORK_DIR}}/onevl_navsim_test.json"
"""
    inference_command = (
        f"""MODEL_PATH="{model_path}" \\
TEST_SET_PATH="${{TEST_SET_PATH}}" \\
IMAGE_BASE_PATH="{image_base_path}" \\
OUTPUT_PATH="${{WORK_DIR}}/onevl_navsim_predictions.json" \\
NUM_LATENT="2" \\
NUM_LATENT_VIS="4" \\
MAX_NEW_TOKENS="1024" \\
ANSWER_PREFIX="[" \\
PREFIX_K="0" \\
FLOAT_HEAD_TYPE="mlp" \\
FLOAT_HEAD_OUTPUT_DIM="24" \\
FLOAT_HEAD_ONLY="true" \\
VISUAL_DECODER_EXPLAIN="false" \\
bash "${{ONEVL_ROOT}}/run_infer.sh"
"""
        if use_run_infer
        else f"""python3 "${{ONEVL_ROOT}}/infer_onevl.py" \\
  --model_path "{model_path}" \\
  --test_set_path "${{TEST_SET_PATH}}" \\
  --output_path "${{WORK_DIR}}/onevl_navsim_predictions.json" \\
  --image_base_path "{image_base_path}" \\
  --device cuda:0 \\
  --num_latent 2 \\
  --num_latent_vis 4 \\
  --max_new_tokens 1024 \\
  --answer_prefix "[" \\
  --prefix_k 0 \\
  --float_head_type mlp \\
  --float_head_output_dim 24 \\
  --float_head_only
"""
    )
    return f"""set -eu
CODE_ROOT="{code_root}"
OUTPUT_ROOT="{output_root}"
RUN_ID="{run_id}"
WORK_DIR="${{OUTPUT_ROOT}}/${{RUN_ID}}"
ONEVL_ROOT="${{CODE_ROOT}}/third_party/onevl"
mkdir -p "${{WORK_DIR}}"
cd "${{CODE_ROOT}}"
export PYTHONPATH="${{CODE_ROOT}}:${{ONEVL_ROOT}}:${{PYTHONPATH:-}}"
# upstream: third_party/onevl/infer_onevl.py
test -f "${{ONEVL_ROOT}}/infer_onevl.py"
{test_set_setup}python3 -m starVLA.tools.patch_onevl_upstream \\
  --repo-root "${{CODE_ROOT}}" \\
  --output-json "${{WORK_DIR}}/onevl_upstream_patch.json"
{inference_command}python3 -m starVLA.tools.onevl_upstream_inference convert-predictions \\
  --input "${{WORK_DIR}}/onevl_navsim_predictions.json" \\
  --output "${{WORK_DIR}}/onevl_navsim_predictions_starvla.json" \\
  --action-dim 3
python3 -m starVLA.tools.onevl_upstream_inference convert-navsim-eval \\
  --input "${{WORK_DIR}}/onevl_navsim_predictions.json" \\
  --ref "{navsim_ref_json}" \\
  --output "${{WORK_DIR}}/onevl_navsim_eval_input.json" \\
  --action-dim 3
echo "[onevl-done] infer artifacts at ${{WORK_DIR}}"
"""


def _build_exact_metric_command(
    *,
    code_root: str,
    output_root: str,
    run_id: str,
    navsim_submission_pkl: str,
    navsim_score_csv: str,
    navsim_predictions_json: str,
    navsim_eval_json: str,
    navsim_devkit_root: str,
    navsim_metric_cache: str,
    navsim_eval_python: str,
) -> str:
    predictions_arg = (
        f' \\\n  --predictions-json "{navsim_predictions_json}"' if navsim_predictions_json else ""
    )
    eval_json_arg = f' \\\n  --eval-json "{navsim_eval_json}"' if navsim_eval_json else ""
    return f"""set -eu
CODE_ROOT="{code_root}"
OUTPUT_ROOT="{output_root}"
RUN_ID="{run_id}"
WORK_DIR="${{OUTPUT_ROOT}}/${{RUN_ID}}"
SCORE_DIR="${{WORK_DIR}}/official_metrics"
mkdir -p "${{SCORE_DIR}}"
cd "{navsim_devkit_root}"
export PYTHONPATH="{navsim_devkit_root}:${{CODE_ROOT}}:${{PYTHONPATH:-}}"
EVAL_PYTHON="{navsim_eval_python}"
if [ -z "${{EVAL_PYTHON}}" ]; then
  EVAL_PYTHON=python3
fi
ENTRYPOINT="{navsim_devkit_root}/navsim/planning/script/run_pdm_score_from_submission.py"
SUBMISSION_FILE="{navsim_submission_pkl}"
METRIC_CACHE="{navsim_metric_cache}"
SCORE_CSV="{navsim_score_csv}"
if [ -z "${{SCORE_CSV}}" ]; then
  SCORE_CSV="${{SCORE_DIR}}/onevl_navsim_exact_score.csv"
fi
METRIC_JSON="${{SCORE_DIR}}/onevl_navsim_exact.json"
LOG_PATH="${{SCORE_DIR}}/run_pdm_score_from_submission.log"
test -f "${{ENTRYPOINT}}"
test -f "${{SUBMISSION_FILE}}"
test -d "${{METRIC_CACHE}}"
"${{EVAL_PYTHON}}" "${{ENTRYPOINT}}" \\
  submission_file_path="${{SUBMISSION_FILE}}" \\
  metric_cache_path="${{METRIC_CACHE}}" \\
  output_dir="${{SCORE_DIR}}" \\
  > "${{LOG_PATH}}" 2>&1
LATEST_CSV="$(ls -t "${{SCORE_DIR}}"/*.csv | head -1)"
cp "${{LATEST_CSV}}" "${{SCORE_CSV}}"
cd "${{CODE_ROOT}}"
python3 -m starVLA.tools.collect_onevl_navsim_metric \\
  "${{SCORE_CSV}}" \\
  --artifact-origin starvla_official_run \\
  --output "${{METRIC_JSON}}"{predictions_arg}{eval_json_arg}
python3 - <<'PY' "${{SCORE_DIR}}/onevl_navsim_exact_manifest.json" "${{ENTRYPOINT}}" "${{SUBMISSION_FILE}}" "${{METRIC_CACHE}}" "${{SCORE_CSV}}" "${{METRIC_JSON}}" "${{LOG_PATH}}" "${{LATEST_CSV}}"
import json
import sys

output, entrypoint, submission, metric_cache, score_csv, metric_json, log_path, timestamped_csv = sys.argv[1:]
payload = {{
    "format": "starvla_onevl_navsim_exact_metric_manifest_v1",
    "entrypoint": entrypoint,
    "submission_file_path": submission,
    "metric_cache_path": metric_cache,
    "score_csv": score_csv,
    "metric_json": metric_json,
    "log_path": log_path,
    "timestamped_csv": timestamped_csv,
    "claim_boundary": "Exact NAVSIM run_pdm_score_from_submission.py script replay artifact.",
}}
with open(output, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\\n")
PY
echo "[onevl-done] exact NAVSIM metric artifacts at ${{SCORE_DIR}}"
"""


def _build_assets_command(*, code_root: str, output_root: str, run_id: str) -> str:
    return f"""set -eu
CODE_ROOT="{code_root}"
OUTPUT_ROOT="{output_root}"
RUN_ID="{run_id}"
WORK_DIR="${{OUTPUT_ROOT}}/${{RUN_ID}}"
ASSET_ROOT="${{OUTPUT_ROOT}}/onevl_public_assets"
mkdir -p "${{WORK_DIR}}" "${{ASSET_ROOT}}"
cd "${{CODE_ROOT}}"
export PYTHONPATH="${{CODE_ROOT}}:${{PYTHONPATH:-}}"
export HF_ENDPOINT="${{STARVLA_HF_ENDPOINT:-https://huggingface.co}}"
python3 -m starVLA.tools.resolve_onevl_assets \\
  --repo-root "${{CODE_ROOT}}" \\
  --asset-root "${{ASSET_ROOT}}" \\
  --check-remote \\
  --remote-timeout-sec 30 \\
  --download \\
  --output-json "${{WORK_DIR}}/onevl_public_assets.json" \\
  --export-env "${{WORK_DIR}}/onevl_public_assets.env"
echo "[onevl-done] public assets at ${{ASSET_ROOT}}"
"""


def _build_training_env_probe_command(
    *,
    code_root: str,
    output_root: str,
    run_id: str,
    qwen_model_path: str,
    swift_bin: str = "",
) -> str:
    qwen_probe = ""
    if qwen_model_path:
        qwen_probe = f"""
run_probe qwen_config "${{TRAINING_PYTHON}}" -c 'from transformers import AutoConfig; cfg = AutoConfig.from_pretrained("{qwen_model_path}", trust_remote_code=True); print(type(cfg).__name__)'
run_probe qwen_processor "${{TRAINING_PYTHON}}" -c 'from transformers import AutoProcessor; proc = AutoProcessor.from_pretrained("{qwen_model_path}", trust_remote_code=True); print(type(proc).__name__)'
"""
    return f"""set -eu
CODE_ROOT="{code_root}"
OUTPUT_ROOT="{output_root}"
RUN_ID="{run_id}"
WORK_DIR="${{OUTPUT_ROOT}}/${{RUN_ID}}"
TRAINING_ROOT="${{CODE_ROOT}}/third_party/onevl_training"
mkdir -p "${{WORK_DIR}}"
cd "${{CODE_ROOT}}"
export PYTHONPATH="${{CODE_ROOT}}:${{TRAINING_ROOT}}:${{PYTHONPATH:-}}"
export PYTHONFAULTHANDLER=1
export TORCH_SHOW_CPP_STACKTRACES=1
export TORCH_DISABLE_ADDR2LINE=1
export BITSANDBYTES_NOWELCOME=1
export STARVLA_ONEVL_DISABLE_BNB_LORA_IMPORT=1
{_training_bnb_sitecustomize_block()}
test -d "${{TRAINING_ROOT}}"
TRAINING_PYTHON="{swift_bin}"
if [ -z "${{TRAINING_PYTHON}}" ]; then
  TRAINING_PYTHON=python3
fi
python3 -m starVLA.tools.patch_onevl_upstream \\
  --repo-root "${{CODE_ROOT}}" \\
  --output-json "${{WORK_DIR}}/onevl_upstream_patch.json"
cat > "${{WORK_DIR}}/record_probe.py" <<'PY'
import json
import sys
from pathlib import Path

out, name, status, stdout_path, stderr_path = sys.argv[1:]

def tail(path: str, limit: int = 6000) -> str:
    data = Path(path).read_text(encoding="utf-8", errors="replace")
    return data[-limit:]

payload = {{
    "name": name,
    "status": int(status),
    "stdout_tail": tail(stdout_path),
    "stderr_tail": tail(stderr_path),
}}
with Path(out).open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(payload, sort_keys=True) + "\\n")
PY
RESULTS="${{WORK_DIR}}/onevl_training_env_probe.jsonl"
: > "${{RESULTS}}"
run_probe() {{
  NAME="$1"
  shift
  echo "[onevl-probe-start] ${{NAME}}"
  set +e
  "$@" > "${{WORK_DIR}}/${{NAME}}.stdout" 2> "${{WORK_DIR}}/${{NAME}}.stderr"
  STATUS=$?
  set -e
  python3 "${{WORK_DIR}}/record_probe.py" "${{RESULTS}}" "${{NAME}}" "${{STATUS}}" "${{WORK_DIR}}/${{NAME}}.stdout" "${{WORK_DIR}}/${{NAME}}.stderr"
  echo "[onevl-probe-done] ${{NAME}} status=${{STATUS}}"
}}
run_probe python_version "${{TRAINING_PYTHON}}" -c 'import sys; print(sys.version); print(sys.executable)'
run_probe torch_cuda_info "${{TRAINING_PYTHON}}" -c 'import json, torch; print(json.dumps({{"torch": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available(), "device_count": torch.cuda.device_count(), "device0": torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""}}, sort_keys=True))'
run_probe torch_cuda_alloc "${{TRAINING_PYTHON}}" -c 'import torch; x = torch.empty((1,), device="cuda"); torch.cuda.synchronize(); print(x.device, x.dtype)'
run_probe import_cpm_kernels "${{TRAINING_PYTHON}}" -c 'import cpm_kernels; print("cpm_kernels", getattr(cpm_kernels, "__version__", "unknown"))'
run_probe import_bitsandbytes "${{TRAINING_PYTHON}}" -c 'import bitsandbytes as bnb; print("bitsandbytes", getattr(bnb, "__version__", "unknown"))'
run_probe import_deepspeed "${{TRAINING_PYTHON}}" -c 'import deepspeed; print("deepspeed", getattr(deepspeed, "__version__", "unknown"))'
run_probe import_swift_utils "${{TRAINING_PYTHON}}" -c 'from swift.cli.utils import try_use_single_device_mode; try_use_single_device_mode(); print("swift.cli.utils ok")'
run_probe import_swift_pipelines "${{TRAINING_PYTHON}}" -c 'from swift.pipelines import sft_main; print("swift.pipelines.sft_main ok", sft_main)'
run_probe sft_help "${{TRAINING_PYTHON}}" "${{TRAINING_ROOT}}/swift/cli/sft.py" --help
{qwen_probe}python3 - "${{RESULTS}}" <<'PY'
import json
import sys
from pathlib import Path

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if line.strip()]
expected_fail = {{"import_bitsandbytes"}}
raw_failed = [row for row in rows if row["status"] != 0]
failed = [row for row in raw_failed if row["name"] not in expected_fail]
print(json.dumps({{"format": "starvla_onevl_training_env_probe_v1", "results": sys.argv[1], "steps": len(rows), "failed": [row["name"] for row in failed], "raw_failed": [row["name"] for row in raw_failed], "expected_fail": sorted(expected_fail)}}, sort_keys=True))
raise SystemExit(2 if failed else 0)
PY
"""


def _build_training_command(
    *,
    code_root: str,
    output_root: str,
    run_id: str,
    phase: OneVLPhase,
    qwen_model_path: str,
    visual_aux_model_path: str,
    train_jsonl: str,
    swift_bin: str = "",
    training_max_steps: int | None = None,
    training_save_steps: int | None = None,
    training_image_root: str = "",
    training_batch_size: int | None = None,
    training_deepspeed: str = "",
    training_cuda_alloc_conf: str = "",
    training_stage0_model_path: str = "",
    training_stage1_model_path: str = "",
    training_stage2_resume_from_checkpoint: str = "",
    training_launch_mode: str = "swift_cli",
    use_run_infer: bool = False,
) -> str:
    max_steps_arg = f' \\\n  --max-steps "{training_max_steps}"' if training_max_steps is not None else ""
    save_steps_arg = f' \\\n  --save-steps "{training_save_steps}"' if training_save_steps is not None else ""
    image_root_arg = f' \\\n  --image-root "{training_image_root}"' if training_image_root else ""
    batch_size_arg = (
        f' \\\n  --per-device-train-batch-size "{training_batch_size}"' if training_batch_size is not None else ""
    )
    deepspeed_arg = f' \\\n  --deepspeed "{training_deepspeed}"' if training_deepspeed else ""
    cuda_alloc_export = (
        f'export PYTORCH_CUDA_ALLOC_CONF="{training_cuda_alloc_conf}"\n' if training_cuda_alloc_conf else ""
    )
    stage0_model_arg = f' \\\n  --stage0-model-path "{training_stage0_model_path}"' if training_stage0_model_path else ""
    stage1_model_arg = f' \\\n  --stage1-model-path "{training_stage1_model_path}"' if training_stage1_model_path else ""
    stage2_resume_arg = (
        f' \\\n  --stage2-resume-from-checkpoint "{training_stage2_resume_from_checkpoint}"'
        if training_stage2_resume_from_checkpoint
        else ""
    )
    swift_setup = _training_swift_setup(training_launch_mode=training_launch_mode)
    recipe_base_command = f"""python3 -m starVLA.tools.onevl_training_recipe \\
  --qwen-model-path "{qwen_model_path}" \\
  --visual-aux-model-path "{visual_aux_model_path}" \\
  --dataset-path "{train_jsonl}" \\
  --output-root "${{WORK_DIR}}/training" \\
  --pythonpath-prefix "${{CODE_ROOT}}/third_party/onevl_training" \\
  --swift-bin "${{SWIFT_BIN}}"{max_steps_arg}{save_steps_arg}{image_root_arg}{batch_size_arg}{deepspeed_arg}"""
    if phase == "train_all":
        return f"""set -eu
CODE_ROOT="{code_root}"
OUTPUT_ROOT="{output_root}"
RUN_ID="{run_id}"
WORK_DIR="${{OUTPUT_ROOT}}/${{RUN_ID}}"
RECIPE_DIR="${{WORK_DIR}}/recipe"
TRAINING_LAUNCH_MODE="{training_launch_mode}"
mkdir -p "${{WORK_DIR}}" "${{RECIPE_DIR}}"
cd "${{CODE_ROOT}}"
export PYTHONPATH="${{CODE_ROOT}}:${{CODE_ROOT}}/third_party/onevl_training:${{PYTHONPATH:-}}"
export PYTHONFAULTHANDLER=1
export TORCH_SHOW_CPP_STACKTRACES=1
export TORCH_DISABLE_ADDR2LINE=1
export BITSANDBYTES_NOWELCOME=1
export STARVLA_ONEVL_DISABLE_BNB_LORA_IMPORT=1
{cuda_alloc_export}{_training_bnb_sitecustomize_block()}
test -d "${{CODE_ROOT}}/third_party/onevl_training"
SWIFT_BIN="{swift_bin}"
if [ -z "${{SWIFT_BIN}}" ]; then
  if [ "${{TRAINING_LAUNCH_MODE}}" = "swift_cli" ]; then
    mkdir -p "${{WORK_DIR}}/bin"
    SWIFT_BIN="${{WORK_DIR}}/bin/swift"
    printf '%s\n' '#!/usr/bin/env bash' 'python3 -m swift.cli.main "$@"' > "${{SWIFT_BIN}}"
    chmod +x "${{SWIFT_BIN}}"
  else
    SWIFT_BIN="${{PYTHON:-python3}}"
  fi
fi
{swift_setup}
python3 -m starVLA.tools.patch_onevl_upstream \\
  --repo-root "${{CODE_ROOT}}" \\
  --output-json "${{WORK_DIR}}/onevl_upstream_patch.json"
export PATH="$(dirname "${{SWIFT_BIN}}"):${{PATH}}"
latest_checkpoint() {{
  python3 - "$1" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoints = sorted(root.glob("**/checkpoint-*"), key=lambda path: path.stat().st_mtime)
if not checkpoints:
    raise SystemExit(f"no checkpoint-* found under {{root}}")
print(checkpoints[-1])
PY
}}
existing_checkpoint() {{
  python3 - "$1" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoints = sorted(root.glob("**/checkpoint-*"), key=lambda path: path.stat().st_mtime)
if checkpoints:
    print(checkpoints[-1])
PY
}}
{recipe_base_command} \\
  --recipe-output-dir "${{RECIPE_DIR}}/stage0"{stage0_model_arg}{stage1_model_arg}
STAGE0_CKPT="$(existing_checkpoint "${{WORK_DIR}}/training/stage0_sft")"
if [ -n "${{STAGE0_CKPT}}" ]; then
  echo "[onevl-skip] stage0_sft reusing checkpoint ${{STAGE0_CKPT}}"
else
  bash "${{RECIPE_DIR}}/stage0/stage0_sft.sh"
  STAGE0_CKPT="$(latest_checkpoint "${{WORK_DIR}}/training/stage0_sft")"
fi
{recipe_base_command} \\
  --recipe-output-dir "${{RECIPE_DIR}}/stage1" \\
  --stage0-model-path "${{STAGE0_CKPT}}"{stage1_model_arg}
STAGE1_CKPT="$(existing_checkpoint "${{WORK_DIR}}/training/stage1_aux_init")"
if [ -n "${{STAGE1_CKPT}}" ]; then
  echo "[onevl-skip] stage1_aux_init reusing checkpoint ${{STAGE1_CKPT}}"
else
  bash "${{RECIPE_DIR}}/stage1/stage1_aux_init.sh"
  STAGE1_CKPT="$(latest_checkpoint "${{WORK_DIR}}/training/stage1_aux_init")"
fi
{recipe_base_command} \\
  --recipe-output-dir "${{RECIPE_DIR}}/stage2" \\
  --stage0-model-path "${{STAGE0_CKPT}}" \\
  --stage1-model-path "${{STAGE1_CKPT}}"{stage2_resume_arg}
STAGE2_CKPT="$(existing_checkpoint "${{WORK_DIR}}/training/stage2_e2e")"
if [ -n "${{STAGE2_CKPT}}" ]; then
  echo "[onevl-skip] stage2_e2e reusing checkpoint ${{STAGE2_CKPT}}"
else
  bash "${{RECIPE_DIR}}/stage2/stage2_e2e.sh"
  STAGE2_CKPT="$(latest_checkpoint "${{WORK_DIR}}/training/stage2_e2e")"
fi
python3 - <<'PY' "${{WORK_DIR}}/onevl_train_all_manifest.json" "${{STAGE0_CKPT}}" "${{STAGE1_CKPT}}" "${{STAGE2_CKPT}}"
import json
import sys

output, stage0, stage1, stage2 = sys.argv[1:]
payload = {{
    "format": "starvla_onevl_train_all_manifest_v1",
    "stage0_checkpoint": stage0,
    "stage1_checkpoint": stage1,
    "stage2_checkpoint": stage2,
    "claim_boundary": "Three-stage upstream OneVL ms-swift training chain completed; metric replay is still required for faithful reproduction.",
}}
with open(output, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\\n")
PY
echo "[onevl-done] train_all artifacts at ${{WORK_DIR}}"
"""
    stage_script = {
        "train_stage0": "stage0_sft.sh",
        "train_stage1": "stage1_aux_init.sh",
        "train_stage2": "stage2_e2e.sh",
    }[phase]
    stage_name = {
        "train_stage0": "stage0_sft",
        "train_stage1": "stage1_aux_init",
        "train_stage2": "stage2_e2e",
    }[phase]
    return f"""set -eu
CODE_ROOT="{code_root}"
OUTPUT_ROOT="{output_root}"
RUN_ID="{run_id}"
WORK_DIR="${{OUTPUT_ROOT}}/${{RUN_ID}}"
RECIPE_DIR="${{WORK_DIR}}/recipe"
TRAINING_LAUNCH_MODE="{training_launch_mode}"
mkdir -p "${{WORK_DIR}}"
cd "${{CODE_ROOT}}"
export PYTHONPATH="${{CODE_ROOT}}:${{CODE_ROOT}}/third_party/onevl_training:${{PYTHONPATH:-}}"
export PYTHONFAULTHANDLER=1
export TORCH_SHOW_CPP_STACKTRACES=1
export TORCH_DISABLE_ADDR2LINE=1
export BITSANDBYTES_NOWELCOME=1
export STARVLA_ONEVL_DISABLE_BNB_LORA_IMPORT=1
{cuda_alloc_export}{_training_bnb_sitecustomize_block()}
test -d "${{CODE_ROOT}}/third_party/onevl_training"
SWIFT_BIN="{swift_bin}"
if [ -z "${{SWIFT_BIN}}" ]; then
  if [ "${{TRAINING_LAUNCH_MODE}}" = "swift_cli" ]; then
    mkdir -p "${{WORK_DIR}}/bin"
    SWIFT_BIN="${{WORK_DIR}}/bin/swift"
    printf '%s\n' '#!/usr/bin/env bash' 'python3 -m swift.cli.main "$@"' > "${{SWIFT_BIN}}"
    chmod +x "${{SWIFT_BIN}}"
  else
    SWIFT_BIN="${{PYTHON:-python3}}"
  fi
fi
{swift_setup}
python3 -m starVLA.tools.patch_onevl_upstream \\
  --repo-root "${{CODE_ROOT}}" \\
  --output-json "${{WORK_DIR}}/onevl_upstream_patch.json"
export PATH="$(dirname "${{SWIFT_BIN}}"):${{PATH}}"
latest_checkpoint() {{
  python3 - "$1" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoints = sorted(root.glob("**/checkpoint-*"), key=lambda path: path.stat().st_mtime)
if not checkpoints:
    raise SystemExit(f"no checkpoint-* found under {{root}}")
print(checkpoints[-1])
PY
}}
{recipe_base_command} \\
  --recipe-output-dir "${{RECIPE_DIR}}"{stage0_model_arg}{stage1_model_arg}{stage2_resume_arg if phase == "train_stage2" else ""}
bash "${{RECIPE_DIR}}/{stage_script}"
STAGE_CKPT="$(latest_checkpoint "${{WORK_DIR}}/training/{stage_name}")"
python3 - <<'PY' "${{WORK_DIR}}/onevl_train_stage_manifest.json" "{phase}" "{stage_name}" "${{STAGE_CKPT}}"
import json
import sys

output, phase, stage_name, checkpoint = sys.argv[1:]
payload = {{
    "format": "starvla_onevl_train_stage_manifest_v1",
    "phase": phase,
    "stage_name": stage_name,
    "checkpoint": checkpoint,
    "claim_boundary": "Single upstream OneVL ms-swift training stage completed; downstream metric replay is still required for reproduction claims.",
}}
with open(output, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\\n")
PY
echo "[onevl-done] {phase} artifacts at ${{WORK_DIR}}"
"""


def _training_bnb_sitecustomize_block() -> str:
    return """STARVLA_ONEVL_SITECUSTOMIZE_DIR="${WORK_DIR}/sitecustomize"
mkdir -p "${STARVLA_ONEVL_SITECUSTOMIZE_DIR}"
cat > "${STARVLA_ONEVL_SITECUSTOMIZE_DIR}/sitecustomize.py" <<'PY'
import importlib.metadata as _metadata
import importlib.util as _util

_ORIG_FIND_SPEC = _util.find_spec
_ORIG_VERSION = _metadata.version
_ORIG_METADATA = _metadata.metadata


def _is_bitsandbytes(name):
    normalized = str(name).replace("_", "-").lower()
    return normalized == "bitsandbytes" or normalized.startswith("bitsandbytes.")


def _find_spec(name, *args, **kwargs):
    if _is_bitsandbytes(name):
        return None
    return _ORIG_FIND_SPEC(name, *args, **kwargs)


def _version(distribution_name):
    if _is_bitsandbytes(distribution_name):
        raise _metadata.PackageNotFoundError(distribution_name)
    return _ORIG_VERSION(distribution_name)


def _metadata_fn(distribution_name):
    if _is_bitsandbytes(distribution_name):
        raise _metadata.PackageNotFoundError(distribution_name)
    return _ORIG_METADATA(distribution_name)


_util.find_spec = _find_spec
_metadata.version = _version
_metadata.metadata = _metadata_fn

try:
    import inspect as _inspect
    from accelerate import Accelerator as _Accelerator

    _ORIG_UNWRAP_MODEL = _Accelerator.unwrap_model
    if "keep_torch_compile" not in _inspect.signature(_ORIG_UNWRAP_MODEL).parameters:

        def _unwrap_model(self, model, *args, **kwargs):
            kwargs.pop("keep_torch_compile", None)
            return _ORIG_UNWRAP_MODEL(self, model, *args, **kwargs)

        _Accelerator.unwrap_model = _unwrap_model
except Exception:
    pass
PY
export PYTHONPATH="${STARVLA_ONEVL_SITECUSTOMIZE_DIR}:${PYTHONPATH}"
"""


def _training_swift_setup(*, training_launch_mode: str) -> str:
    if training_launch_mode == "swift_cli":
        return ""
    if training_launch_mode == "python_module_swift_cli":
        return """TRAINING_PYTHON="${SWIFT_BIN}"
mkdir -p "${WORK_DIR}/bin"
SWIFT_BIN="${WORK_DIR}/bin/swift_python_module"
cat > "${SWIFT_BIN}" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
exec "${STARVLA_ONEVL_TRAINING_PYTHON}" -m swift.cli.main "$@"
SH
chmod +x "${SWIFT_BIN}"
export STARVLA_ONEVL_TRAINING_PYTHON="${TRAINING_PYTHON}"
"""
    if training_launch_mode != "direct_sft":
        raise ValueError("training_launch_mode must be one of: swift_cli, python_module_swift_cli, direct_sft")
    return """TRAINING_PYTHON="${SWIFT_BIN}"
mkdir -p "${WORK_DIR}/bin"
SWIFT_BIN="${WORK_DIR}/bin/swift_direct_sft"
cat > "${SWIFT_BIN}" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "sft" ]; then
  shift
fi
unset NPROC_PER_NODE NNODES NODE_RANK
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export RANK="${RANK:-0}"
export LOCAL_RANK="${LOCAL_RANK:-0}"
export WORLD_SIZE="${WORLD_SIZE:-1}"
exec "${STARVLA_ONEVL_TRAINING_PYTHON}" "${STARVLA_ONEVL_TRAINING_ROOT}/swift/cli/sft.py" "$@"
SH
chmod +x "${SWIFT_BIN}"
export STARVLA_ONEVL_TRAINING_PYTHON="${TRAINING_PYTHON}"
export STARVLA_ONEVL_TRAINING_ROOT="${CODE_ROOT}/third_party/onevl_training"
"""


def _build_reproduction_command(
    *,
    code_root: str,
    output_root: str,
    run_id: str,
    model_path: str,
    manifest_path: str,
    test_set_path: str,
    image_base_path: str,
    navsim_ref_json: str,
    navsim_score_csv: str,
    navsim_score_txt: str,
    navsim_eval_command: str,
    navsim_token_map_csv: str,
    navsim_devkit_root: str,
    navsim_metric_cache: str,
    navsim_eval_python: str,
    qwen_model_path: str,
    visual_aux_model_path: str,
    train_jsonl: str,
    swift_bin: str = "",
    use_run_infer: bool = False,
) -> str:
    score_txt_export = _optional_export("STARVLA_ONEVL_NAVSIM_SCORE_TXT", navsim_score_txt)
    eval_command_export = (
        f"export STARVLA_ONEVL_NAVSIM_EVAL_COMMAND={_single_quote(navsim_eval_command)}\n"
        if navsim_eval_command
        else ""
    )
    navsim_eval_exports = "".join(
        [
            _optional_export("STARVLA_ONEVL_NAVSIM_TOKEN_MAP_CSV", navsim_token_map_csv),
            _optional_export("NAVSIM_DEVKIT_ROOT", navsim_devkit_root),
            _optional_export("NAVSIM_METRIC_CACHE", navsim_metric_cache),
            _optional_export("NAVSIM_EVAL_PYTHON", navsim_eval_python),
        ]
    )
    return f"""set -eu
CODE_ROOT="{code_root}"
OUTPUT_ROOT="{output_root}"
RUN_ID="{run_id}"
WORK_DIR="${{OUTPUT_ROOT}}/${{RUN_ID}}"
PLAN_DIR="${{WORK_DIR}}/reproduction_plan"
mkdir -p "${{WORK_DIR}}"
cd "${{CODE_ROOT}}"
export PYTHONPATH="${{CODE_ROOT}}:${{CODE_ROOT}}/third_party/onevl:${{CODE_ROOT}}/third_party/onevl_training:${{PYTHONPATH:-}}"
test -f "${{CODE_ROOT}}/third_party/onevl/infer_onevl.py"
test -d "${{CODE_ROOT}}/third_party/onevl_training"
export STARVLA_ONEVL_MANIFEST="{manifest_path}"
{_optional_export("STARVLA_ONEVL_TEST_SET_PATH", test_set_path)}
export STARVLA_ONEVL_IMAGE_BASE_PATH="{image_base_path}"
export STARVLA_ONEVL_NAVSIM_REF_JSON="{navsim_ref_json}"
export STARVLA_ONEVL_NAVSIM_SCORE_CSV="{navsim_score_csv}"
{score_txt_export}{eval_command_export}{navsim_eval_exports}{_optional_export("STARVLA_ONEVL_MODEL_PATH", model_path)}{_optional_export("STARVLA_ONEVL_QWEN3VL_4B", qwen_model_path)}{_optional_export("STARVLA_ONEVL_VISUAL_AUX_DECODER", visual_aux_model_path)}export STARVLA_ONEVL_TRAIN_JSONL="{train_jsonl}"
{_optional_export("STARVLA_ONEVL_USE_RUN_INFER", "true" if use_run_infer else "")}
{_optional_export("STARVLA_ONEVL_SWIFT_BIN", swift_bin)}
if [ -z "${{STARVLA_ONEVL_SWIFT_BIN:-}}" ]; then
  mkdir -p "${{WORK_DIR}}/bin"
  STARVLA_ONEVL_SWIFT_BIN="${{WORK_DIR}}/bin/swift"
  printf '%s\n' '#!/usr/bin/env bash' 'python3 -m swift.cli.main "$@"' > "${{STARVLA_ONEVL_SWIFT_BIN}}"
  chmod +x "${{STARVLA_ONEVL_SWIFT_BIN}}"
  export STARVLA_ONEVL_SWIFT_BIN
fi
export PATH="$(dirname "${{STARVLA_ONEVL_SWIFT_BIN}}"):${{PATH}}"
python3 -m starVLA.tools.onevl_reproduction_runner \\
  --repo-root "${{CODE_ROOT}}" \\
  --output-root "${{WORK_DIR}}" \\
  --manifest-path "{manifest_path}" \\
  --output-dir "${{PLAN_DIR}}"
python3 -m starVLA.tools.patch_onevl_upstream \\
  --repo-root "${{CODE_ROOT}}" \\
  --output-json "${{WORK_DIR}}/onevl_upstream_patch.json"
bash "${{PLAN_DIR}}/run_onevl_reproduction.sh"
echo "[onevl-done] reproduce artifacts at ${{WORK_DIR}}"
"""


def _optional_export(env_name: str, value: str) -> str:
    if not value:
        return ""
    if value in {f"${env_name}", f"${{{env_name}}}"}:
        return f'if [ -n "${{{env_name}:-}}" ]; then export {env_name}="${{{env_name}}}"; fi\n'
    return f'export {env_name}="{value}"\n'


def _single_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        return 0
    return parsed if parsed > 0 else 0


def submit_job(job: OneVLDlcJob, *, dlc_bin: str) -> dict[str, Any]:
    proc = subprocess.run(job.argv(dlc_bin), check=False, capture_output=True, text=True)
    status = "submitted" if proc.returncode == 0 else "submit_failed"
    payload = job.to_dict(dlc_bin=dlc_bin, status=status, job_id=_extract_job_id(proc.stdout) if status == "submitted" else "")
    payload.update({"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr})
    return payload


def _extract_job_id(stdout: str) -> str:
    table_match = re.search(r"\|\s*(dlc[0-9A-Za-z_-]+)\s*\|", stdout)
    if table_match:
        return table_match.group(1)
    json_match = re.search(r'"JobId"\s*:\s*"([^"]+)"', stdout)
    return json_match.group(1) if json_match else ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or submit upstream OneVL DLC jobs.")
    parser.add_argument(
        "--phase",
        choices=[
            "assets",
            "infer",
            "metric_exact",
            "train_all",
            "train_env_probe",
            "train_stage0",
            "train_stage1",
            "train_stage2",
            "reproduce",
        ],
        required=True,
    )
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--data-source-uri", required=True)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--workspace-id", default=DEFAULT_WORKSPACE_ID)
    parser.add_argument("--resource-id", default=DEFAULT_RESOURCE_ID)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--data-mount", default=DEFAULT_DATA_MOUNT)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--manifest-path", default="")
    parser.add_argument("--test-set-path", default="")
    parser.add_argument("--image-base-path", default="")
    parser.add_argument("--navsim-ref-json", default="")
    parser.add_argument("--navsim-score-csv", default="")
    parser.add_argument("--navsim-score-txt", default="")
    parser.add_argument("--navsim-eval-command", default="")
    parser.add_argument("--navsim-token-map-csv", default="")
    parser.add_argument("--navsim-submission-pkl", default="")
    parser.add_argument("--navsim-predictions-json", default="")
    parser.add_argument("--navsim-eval-json", default="")
    parser.add_argument("--navsim-devkit-root", default="")
    parser.add_argument("--navsim-metric-cache", default="")
    parser.add_argument("--navsim-eval-python", default="")
    parser.add_argument("--inference-use-run-infer", action="store_true")
    parser.add_argument("--qwen-model-path", default="")
    parser.add_argument("--visual-aux-model-path", default="")
    parser.add_argument("--train-jsonl", default="")
    parser.add_argument("--swift-bin", default="")
    parser.add_argument("--training-max-steps", type=int)
    parser.add_argument("--training-save-steps", type=int)
    parser.add_argument("--training-image-root", default="")
    parser.add_argument("--training-batch-size", type=int)
    parser.add_argument("--training-deepspeed", default="")
    parser.add_argument("--training-cuda-alloc-conf", default="")
    parser.add_argument("--training-stage0-model-path", default="")
    parser.add_argument("--training-stage1-model-path", default="")
    parser.add_argument("--training-stage2-resume-from-checkpoint", default="")
    parser.add_argument(
        "--training-launch-mode",
        choices=["swift_cli", "python_module_swift_cli", "direct_sft"],
        default="swift_cli",
    )
    parser.add_argument("--worker-count", default=DEFAULT_WORKER_COUNT)
    parser.add_argument("--worker-cpu", default=DEFAULT_WORKER_CPU)
    parser.add_argument("--worker-gpu", default=DEFAULT_WORKER_GPU)
    parser.add_argument("--worker-memory", default=DEFAULT_WORKER_MEMORY)
    parser.add_argument("--worker-shared-memory", default=DEFAULT_WORKER_SHARED_MEMORY)
    parser.add_argument("--priority", type=int, default=DEFAULT_PRIORITY)
    parser.add_argument("--aimaster-args", default=DEFAULT_AIMASTER_ARGS)
    parser.add_argument(
        "--oversold-type",
        choices=["AcceptQuotaOverSold", "ForceQuotaOverSold", "ForbiddenQuotaOverSold"],
        default=DEFAULT_OVERSOLD_TYPE,
    )
    parser.add_argument("--dlc-bin", default="dlc")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)

    job = build_onevl_dlc_job(
        phase=args.phase,
        workspace_id=args.workspace_id,
        resource_id=args.resource_id,
        image=args.image,
        data_source_uri=args.data_source_uri,
        data_mount=args.data_mount,
        code_root=args.code_root,
        output_root=args.output_root,
        suffix=args.suffix,
        model_path=args.model_path,
        manifest_path=args.manifest_path,
        test_set_path=args.test_set_path,
        image_base_path=args.image_base_path,
        navsim_ref_json=args.navsim_ref_json,
        navsim_score_csv=args.navsim_score_csv,
        navsim_score_txt=args.navsim_score_txt,
        navsim_eval_command=args.navsim_eval_command,
        navsim_token_map_csv=args.navsim_token_map_csv,
        navsim_submission_pkl=args.navsim_submission_pkl,
        navsim_predictions_json=args.navsim_predictions_json,
        navsim_eval_json=args.navsim_eval_json,
        navsim_devkit_root=args.navsim_devkit_root,
        navsim_metric_cache=args.navsim_metric_cache,
        navsim_eval_python=args.navsim_eval_python,
        inference_use_run_infer=args.inference_use_run_infer,
        qwen_model_path=args.qwen_model_path,
        visual_aux_model_path=args.visual_aux_model_path,
        train_jsonl=args.train_jsonl,
        swift_bin=args.swift_bin,
        training_max_steps=args.training_max_steps,
        training_save_steps=args.training_save_steps,
        training_image_root=args.training_image_root,
        training_batch_size=args.training_batch_size,
        training_deepspeed=args.training_deepspeed,
        training_cuda_alloc_conf=args.training_cuda_alloc_conf,
        training_stage0_model_path=args.training_stage0_model_path,
        training_stage1_model_path=args.training_stage1_model_path,
        training_stage2_resume_from_checkpoint=args.training_stage2_resume_from_checkpoint,
        training_launch_mode=args.training_launch_mode,
        worker_count=args.worker_count,
        worker_cpu=args.worker_cpu,
        worker_gpu=args.worker_gpu,
        worker_memory=args.worker_memory,
        worker_shared_memory=args.worker_shared_memory,
        priority=args.priority,
        oversold_type=args.oversold_type,
        aimaster_args=args.aimaster_args,
    )
    payload = submit_job(job, dlc_bin=args.dlc_bin) if args.submit else job.to_dict(dlc_bin=args.dlc_bin)
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
