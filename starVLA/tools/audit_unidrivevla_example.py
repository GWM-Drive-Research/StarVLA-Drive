"""Audit the UniDriveVLA example against the StarVLA reproduction workflow.

The audit is intentionally evidence-oriented. It records what is already
runnable in the local checkout, what public upstream/Hugging Face artifacts
exist, and which heavyweight assets still block released-checkpoint metrics or
0-1 training parity. It does not run CARLA, download model weights, or promote
compatibility smokes to official claims.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_unidrivevla_example_audit_v1"

HF_MODELS: tuple[tuple[str, str], ...] = (
    ("nuscenes_base_stage1", "owl10/UniDriveVLA_Nusc_Base_Stage1"),
    ("nuscenes_base_stage2", "owl10/UniDriveVLA_Nusc_Base_Stage2"),
    ("nuscenes_base_stage3", "owl10/UniDriveVLA_Nusc_Base_Stage3"),
    ("nuscenes_large_stage1", "owl10/UniDriveVLA_Nusc_Large_Stage1"),
    ("nuscenes_large_stage2", "owl10/UniDriveVLA_Nusc_Large_Stage2"),
    ("nuscenes_large_stage3", "owl10/UniDriveVLA_Nusc_Large_Stage3"),
    ("bench2drive_base_stage1", "owl10/UniDriveVLA_B2D_Base_Stage1"),
    ("bench2drive_base_stage2", "owl10/UniDriveVLA_B2D_Base_Stage2"),
    ("bench2drive_base_stage3", "owl10/UniDriveVLA_B2D_Base_Stage3"),
)

REQUIRED_SOURCE_FILES = (
    "third_party/unidrivevla/LICENSE.txt",
    "third_party/unidrivevla/README.md",
    "third_party/unidrivevla/docs/train_eval_bench2drive.md",
    "third_party/unidrivevla/docs/train_eval_nuscenes.md",
    "third_party/unidrivevla/Bench2Drive/projects/configs/unidrivevla_b2d_stage2_unified_2b.py",
    "third_party/unidrivevla/Bench2Drive/bench2drive/leaderboard/scripts/run_evaluation_multi_unidrivevla.sh",
    "third_party/unidrivevla/nuScenes/projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py",
    "third_party/unidrivevla/nuScenes/tools/dist_eval.sh",
)

REQUIRED_STARVLA_FILES = (
    "docs/reproductions/unidrivevlacompat.md",
    "docs/reproductions/unidrivevlacompat.recipe.json",
    "docs/reproductions/unidrivevla_nuscenes_upstream.md",
    "examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl",
    "examples/Bench2Drive/train_files/unidrive_vla_compat_smoke.yaml",
    "starVLA/model/modules/unidrive_vla.py",
    "starVLA/eval/bench2drive_eval.py",
    "starVLA/eval/bench2drive_score_artifact.py",
)

DEFAULT_TRAINABILITY_ARTIFACT = "outputs/starvla_drive/trainability/unidrivevlacompat_goal_local.json"
DEFAULT_CONTROL_ARTIFACT = "outputs/starvla_drive/bench2drive/unidrivevlacompat_goal_control.jsonl"
DEFAULT_NUSCENES_METRIC_ARTIFACT = "outputs/starvla_drive/official_metrics/unidrivevlacompat.json"


def build_unidrivevla_example_audit(
    *,
    repo_root: str | Path = ".",
    check_hf: bool = False,
    trainability_artifact: str | Path = DEFAULT_TRAINABILITY_ARTIFACT,
    control_artifact: str | Path = DEFAULT_CONTROL_ARTIFACT,
    nuscenes_metric_artifact: str | Path = DEFAULT_NUSCENES_METRIC_ARTIFACT,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return the current UniDriveVLA reproduction state."""

    root = Path(repo_root)
    environment = dict(os.environ if env is None else env)
    upstream_root = root / "third_party" / "unidrivevla"
    source_gate = _file_gate("upstream_source", root, REQUIRED_SOURCE_FILES)
    starvla_gate = _file_gate("starvla_compatibility_assets", root, REQUIRED_STARVLA_FILES)
    trainability_gate = _json_status_gate(
        "starvla_trainability_smoke",
        root / trainability_artifact,
        expected_format="starvla_trainability_smoke_v1",
    )
    control_gate = _control_gate(root / control_artifact)
    syntax_gate = _script_syntax_gate(
        root,
        (
            "third_party/unidrivevla/Bench2Drive/bench2drive/leaderboard/scripts/run_evaluation_multi_unidrivevla.sh",
            "third_party/unidrivevla/Bench2Drive/tools/dist_train.sh",
            "third_party/unidrivevla/nuScenes/tools/dist_eval.sh",
            "third_party/unidrivevla/nuScenes/tools/dist_train.sh",
        ),
    )
    hf_gate = _hf_gate(check_hf=check_hf)
    bench2drive_gate = _bench2drive_released_checkpoint_gate(root, environment)
    nuscenes_gate = _nuscenes_released_checkpoint_gate(root, environment)
    nuscenes_metric_gate = _nuscenes_released_metric_artifact_gate(root / nuscenes_metric_artifact)
    zero_to_one_gate = _zero_to_one_training_gate(root, environment)
    gates = (
        source_gate,
        starvla_gate,
        trainability_gate,
        control_gate,
        syntax_gate,
        hf_gate,
        bench2drive_gate,
        nuscenes_gate,
        nuscenes_metric_gate,
        zero_to_one_gate,
    )
    return {
        "format": FORMAT_VERSION,
        "status": "pass" if all(gate["status"] == "pass" for gate in gates) else "blocked",
        "upstream": {
            "repo": "https://github.com/xiaomi-research/unidrivevla",
            "local_path": "third_party/unidrivevla",
            "head_revision": _git_head(upstream_root),
            "working_tree": _git_status(upstream_root),
        },
        "hf_models": hf_gate.get("models", []),
        "gates": list(gates),
        "summary": _summary(gates),
        "commands": _commands(),
        "claim_boundary": (
            "Passing StarVLA fixture gates proves compatibility only. Official UniDriveVLA reproduction "
            "requires released Stage 3 checkpoint evaluation with the upstream official evaluator, and "
            "0-1 training parity requires the full upstream staged recipe plus official metrics."
        ),
    }


def write_unidrivevla_example_audit(
    payload: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write JSON and/or Markdown audit artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown(payload), encoding="utf-8")


def render_markdown(payload: Mapping[str, Any]) -> str:
    """Render a compact Markdown audit."""

    lines = [
        "# UniDriveVLA Example Audit",
        "",
        f"- Status: `{payload['status']}`",
        f"- Upstream revision: `{payload['upstream']['head_revision']}`",
        "",
        "## Gates",
        "",
        "| Gate | Status | Missing | Evidence |",
        "| --- | --- | --- | --- |",
    ]
    for gate in payload.get("gates", []):
        if not isinstance(gate, Mapping):
            continue
        missing = ", ".join(str(item) for item in gate.get("missing", [])) or "none"
        evidence = ", ".join(str(item) for item in gate.get("evidence", [])) or "none"
        lines.append(f"| `{gate['gate_id']}` | `{gate['status']}` | {missing} | {evidence} |")
    lines.extend(("", "## Claim Boundary", "", str(payload["claim_boundary"])))
    return "\n".join(lines) + "\n"


def _file_gate(gate_id: str, root: Path, paths: Sequence[str]) -> dict[str, Any]:
    missing = [path for path in paths if not (root / path).exists()]
    return {
        "gate_id": gate_id,
        "status": "pass" if not missing else "blocked",
        "evidence": [path for path in paths if path not in missing],
        "missing": missing,
    }


def _json_status_gate(gate_id: str, path: Path, *, expected_format: str) -> dict[str, Any]:
    if not path.exists():
        return {"gate_id": gate_id, "status": "blocked", "evidence": [], "missing": [str(path)]}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"gate_id": gate_id, "status": "blocked", "evidence": [], "missing": [f"invalid_json:{exc}"]}
    issues = []
    if payload.get("format") != expected_format:
        issues.append(f"format:{expected_format}")
    if payload.get("status") != "pass":
        issues.append("status:pass")
    return {
        "gate_id": gate_id,
        "status": "pass" if not issues else "blocked",
        "evidence": [str(path)],
        "missing": issues,
    }


def _control_gate(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"gate_id": "bench2drive_control_export", "status": "blocked", "evidence": [], "missing": [str(path)]}
    records = 0
    issues: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            records += 1
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                issues.append(f"line_{line_no}:invalid_json:{exc}")
                continue
            if row.get("format") != "starvla_bench2drive_control_jsonl_v1":
                issues.append(f"line_{line_no}:format")
            if row.get("dataset") != "bench2drive":
                issues.append(f"line_{line_no}:dataset")
    if records == 0:
        issues.append("records>0")
    return {
        "gate_id": "bench2drive_control_export",
        "status": "pass" if not issues else "blocked",
        "evidence": [str(path)] if not issues else [],
        "missing": issues,
        "records": records,
    }


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _script_syntax_gate(root: Path, scripts: Sequence[str]) -> dict[str, Any]:
    missing = [script for script in scripts if not (root / script).exists()]
    failed: list[str] = []
    for script in scripts:
        if script in missing:
            continue
        result = subprocess.run(["bash", "-n", str(root / script)], check=False, capture_output=True, text=True)
        if result.returncode != 0:
            failed.append(f"{script}:{result.stderr.strip()}")
    return {
        "gate_id": "upstream_script_syntax",
        "status": "pass" if not missing and not failed else "blocked",
        "evidence": [script for script in scripts if script not in missing and not failed],
        "missing": [*missing, *failed],
    }


def _hf_gate(*, check_hf: bool) -> dict[str, Any]:
    if not check_hf:
        return {
            "gate_id": "released_hf_checkpoint_metadata",
            "status": "not_checked",
            "evidence": [],
            "missing": ["rerun with --check-hf"],
            "models": [{"key": key, "model_id": model_id} for key, model_id in HF_MODELS],
        }
    rows = []
    missing = []
    for key, model_id in HF_MODELS:
        row = _fetch_hf_model_metadata(key, model_id)
        rows.append(row)
        if row["status"] != "present":
            missing.append(model_id)
    return {
        "gate_id": "released_hf_checkpoint_metadata",
        "status": "pass" if not missing else "blocked",
        "evidence": [row["model_id"] for row in rows if row["status"] == "present"],
        "missing": missing,
        "models": rows,
    }


def _fetch_hf_model_metadata(key: str, model_id: str) -> dict[str, Any]:
    hub_row = _fetch_hf_model_metadata_with_hub(key, model_id)
    if hub_row is not None:
        return hub_row

    url = f"https://huggingface.co/api/models/{model_id}"
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"key": key, "model_id": model_id, "status": "missing", "error": str(exc)}
    siblings = payload.get("siblings", [])
    files = [item.get("rfilename", "") for item in siblings if isinstance(item, Mapping)]
    weight_files = [
        name for name in files if name.endswith((".pt", ".pth", ".bin", ".safetensors", ".index.json"))
    ]
    return {
        "key": key,
        "model_id": model_id,
        "status": "present",
        "sha": payload.get("sha", ""),
        "files": len(files),
        "weight_files": weight_files,
    }


def _fetch_hf_model_metadata_with_hub(key: str, model_id: str) -> dict[str, Any] | None:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return None
    try:
        info = HfApi().model_info(model_id, files_metadata=True)
    except Exception as exc:
        return {"key": key, "model_id": model_id, "status": "missing", "error": str(exc)}
    files = []
    total_size = 0
    for sibling in info.siblings:
        name = getattr(sibling, "rfilename", "")
        files.append(name)
        total_size += int(getattr(sibling, "size", 0) or 0)
    weight_files = [
        name for name in files if name.endswith((".pt", ".pth", ".bin", ".safetensors", ".index.json"))
    ]
    return {
        "key": key,
        "model_id": model_id,
        "status": "present",
        "sha": getattr(info, "sha", ""),
        "files": len(files),
        "total_size_bytes": total_size,
        "weight_files": weight_files,
    }


def _bench2drive_released_checkpoint_gate(root: Path, env: Mapping[str, str]) -> dict[str, Any]:
    checkpoint = _first_existing_env_path(env, ("STARVLA_UNIDRIVEVLA_B2D_STAGE3", "CHECKPOINT"))
    carla_root = _first_existing_env_path(env, ("CARLA_ROOT",))
    work_dir = _env_path(env, "WORK_DIR") or root / "third_party" / "unidrivevla" / "Bench2Drive"
    required = {
        "STARVLA_UNIDRIVEVLA_B2D_STAGE3 or CHECKPOINT": checkpoint,
        "CARLA_ROOT": carla_root,
        "Bench2Drive WORK_DIR": work_dir if work_dir.exists() else None,
        "Bench2Drive route xml": root
        / "third_party"
        / "unidrivevla"
        / "Bench2Drive"
        / "bench2drive"
        / "leaderboard"
        / "data"
        / "bench2drive220.xml",
    }
    missing = [name for name, path in required.items() if path is None or not Path(path).exists()]
    return {
        "gate_id": "bench2drive_released_checkpoint_official_metric",
        "status": "pass" if not missing else "blocked",
        "evidence": [f"{name}:{path}" for name, path in required.items() if path is not None and Path(path).exists()],
        "missing": missing,
        "paper_target": {"driving_score": 78.37, "success": 51.82, "multi_ability_mean": 51.53},
    }


def _nuscenes_released_checkpoint_gate(root: Path, env: Mapping[str, str]) -> dict[str, Any]:
    checkpoint = _first_existing_env_path(
        env,
        ("STARVLA_UNIDRIVEVLA_NUSC_BASE_STAGE3", "STARVLA_UNIDRIVEVLA_NUSC_STAGE3", "CHECKPOINT"),
    )
    data_root = _first_existing_env_path(env, ("NUSCENES_ROOT", "STARVLA_NUSCENES_ROOT"))
    infos_root = _first_existing_env_path(env, ("DATA_INFOS_ROOT", "STARVLA_NUSCENES_INFOS_ROOT"))
    occworld = _first_existing_env_path(env, ("OCCWORLD_VAE_PATH", "STARVLA_OCCWORLD_VAE_PATH"))
    required = {
        "STARVLA_UNIDRIVEVLA_NUSC_BASE_STAGE3 or CHECKPOINT": checkpoint,
        "NUSCENES_ROOT": data_root,
        "DATA_INFOS_ROOT": infos_root,
        "OCCWORLD_VAE_PATH": occworld,
        "upstream nuScenes eval script": root / "third_party" / "unidrivevla" / "nuScenes" / "tools" / "dist_eval.sh",
    }
    missing = [name for name, path in required.items() if path is None or not Path(path).exists()]
    return {
        "gate_id": "nuscenes_released_checkpoint_official_metric",
        "status": "pass" if not missing else "blocked",
        "evidence": [f"{name}:{path}" for name, path in required.items() if path is not None and Path(path).exists()],
        "missing": missing,
        "paper_target": {"base_avg_l2": 0.54, "base_avg_col": 0.17, "large_avg_l2": 0.51, "large_avg_col": 0.11},
    }


def _nuscenes_released_metric_artifact_gate(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "gate_id": "nuscenes_released_checkpoint_metric_artifact",
            "status": "blocked",
            "evidence": [],
            "missing": [str(path)],
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {
            "gate_id": "nuscenes_released_checkpoint_metric_artifact",
            "status": "blocked",
            "evidence": [],
            "missing": [f"invalid_json:{exc}"],
        }

    issues: list[str] = []
    if payload.get("format") != "starvla_unidrivevla_nuscenes_metric_v1":
        issues.append("format:starvla_unidrivevla_nuscenes_metric_v1")
    comparable = payload.get("official_metric_comparable_surfaces", [])
    not_comparable = payload.get("not_paper_comparable_surfaces", [])
    fidelity_audit = _mapping(payload.get("fidelity_audit"))
    metrics = _mapping(payload.get("metrics"))
    tracking = _mapping(metrics.get("tracking"))
    planning = _mapping(metrics.get("planning"))
    if "detection" not in comparable:
        issues.append("official_metric_comparable_surfaces:detection")
    if "map" not in comparable:
        issues.append("official_metric_comparable_surfaces:map")
    if payload.get("claim_level") != "official_metric_comparable_partial":
        issues.append("claim_level:official_metric_comparable_partial")
    if payload.get("faithful_reproduction_ready") is not False:
        issues.append("faithful_reproduction_ready:false")
    if fidelity_audit.get("faithful_reproduction_ready") is not False:
        issues.append("fidelity_audit.faithful_reproduction_ready:false")
    if fidelity_audit.get("claim_level") != "official_metric_comparable_partial":
        issues.append("fidelity_audit.claim_level:official_metric_comparable_partial")
    if "tracking" not in not_comparable:
        issues.append("not_paper_comparable_surfaces:tracking")
    if "planning" not in not_comparable:
        issues.append("not_paper_comparable_surfaces:planning")
    if tracking.get("claim") != "tracking_motfix_nonzero_not_paper_comparable":
        issues.append("metrics.tracking.claim:tracking_motfix_nonzero_not_paper_comparable")
    if tracking.get("metric_nonzero_after_motfix") is not True:
        issues.append("metrics.tracking.metric_nonzero_after_motfix:true")
    if tracking.get("paper_comparable") is not False:
        issues.append("metrics.tracking.paper_comparable:false")
    if planning.get("claim") != "strict_planning_artifact_exists_bev_parity_missing":
        issues.append("metrics.planning.claim:strict_planning_artifact_exists_bev_parity_missing")
    if planning.get("strict_planning_artifact_exists") is not True:
        issues.append("metrics.planning.strict_planning_artifact_exists:true")
    if planning.get("bev_planning_parity_ready") is not False:
        issues.append("metrics.planning.bev_planning_parity_ready:false")
    if planning.get("paper_comparable") is not False:
        issues.append("metrics.planning.paper_comparable:false")
    evidence = []
    if not issues:
        evidence = [
            str(path),
            "claim_level:official_metric_comparable_partial",
            "tracking:motfix_nonzero_not_paper_comparable",
            "planning:strict_artifact_exists_bev_parity_missing",
            "faithful_reproduction_ready:false",
        ]
    return {
        "gate_id": "nuscenes_released_checkpoint_metric_artifact",
        "status": "pass" if not issues else "blocked",
        "evidence": evidence,
        "missing": issues,
    }


def _zero_to_one_training_gate(root: Path, env: Mapping[str, str]) -> dict[str, Any]:
    qwen = _first_existing_env_path(env, ("VLM_PRETRAINED_PATH", "STARVLA_QWEN3_VL_2B_ROOT"))
    occworld = _first_existing_env_path(env, ("OCCWORLD_VAE_PATH", "STARVLA_OCCWORLD_VAE_PATH"))
    nuscenes = _first_existing_env_path(env, ("NUSCENES_ROOT", "STARVLA_NUSCENES_ROOT"))
    infos = _first_existing_env_path(env, ("DATA_INFOS_ROOT", "STARVLA_NUSCENES_INFOS_ROOT"))
    bench2drive = _first_existing_env_path(env, ("STARVLA_BENCH2DRIVE_DATA_ROOT", "BENCH2DRIVE_ROOT"))
    required = {
        "Qwen3-VL base or self-trained Stage0": qwen,
        "OCCWORLD_VAE_PATH": occworld,
        "NUSCENES_ROOT": nuscenes,
        "DATA_INFOS_ROOT": infos,
        "Bench2Drive data root": bench2drive,
        "nuScenes Stage1 config": root
        / "third_party"
        / "unidrivevla"
        / "nuScenes"
        / "projects"
        / "configs"
        / "UniDriveVLA"
        / "unidrivevla_stage1_2b_no_cotraining.py",
        "Bench2Drive Stage1 config": root
        / "third_party"
        / "unidrivevla"
        / "Bench2Drive"
        / "projects"
        / "configs"
        / "unidrivevla_b2d_stage1_unified_2b.py",
    }
    missing = [name for name, path in required.items() if path is None or not Path(path).exists()]
    return {
        "gate_id": "zero_to_one_training_recipe_inputs",
        "status": "pass" if not missing else "blocked",
        "evidence": [f"{name}:{path}" for name, path in required.items() if path is not None and Path(path).exists()],
        "missing": missing,
    }


def _first_existing_env_path(env: Mapping[str, str], names: Sequence[str]) -> Path | None:
    for name in names:
        path = _env_path(env, name)
        if path is not None and path.exists():
            return path
    return None


def _env_path(env: Mapping[str, str], name: str) -> Path | None:
    value = env.get(name)
    if not value:
        return None
    return Path(value).expanduser()


def _git_head(path: Path) -> str:
    if not (path / ".git").exists():
        return "missing"
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=False, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _git_status(path: Path) -> str:
    if not (path / ".git").exists():
        return "missing"
    result = subprocess.run(["git", "-C", str(path), "status", "--short"], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        return "unknown"
    return "clean" if not result.stdout.strip() else "dirty"


def _summary(gates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    statuses: dict[str, int] = {}
    for gate in gates:
        status = str(gate.get("status", "unknown"))
        statuses[status] = statuses.get(status, 0) + 1
    return {
        "gates": len(gates),
        "pass": statuses.get("pass", 0),
        "blocked": statuses.get("blocked", 0),
        "not_checked": statuses.get("not_checked", 0),
        "next_blockers": [
            {"gate_id": gate["gate_id"], "missing": gate.get("missing", [])}
            for gate in gates
            if gate.get("status") != "pass"
        ],
    }


def _commands() -> dict[str, str]:
    return {
        "starvla_trainability": (
            "KMP_DUPLICATE_LIB_OK=TRUE /usr/local/bin/python3 -m starVLA.tools.run_trainability_smoke "
            "--case bench2drive_fixture --framework UniDriveVLACompat --device cpu "
            "--output outputs/starvla_drive/trainability/unidrivevlacompat_goal_local.json"
        ),
        "starvla_control_export": (
            "KMP_DUPLICATE_LIB_OK=TRUE /usr/local/bin/python3 -m starVLA.eval.bench2drive_eval "
            "export-control-jsonl examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl "
            "--output outputs/starvla_drive/bench2drive/unidrivevlacompat_goal_control.jsonl "
            "--model-name UniDriveVLACompat"
        ),
        "upstream_bench2drive_stage3_eval": (
            "cd third_party/unidrivevla/Bench2Drive && WORK_DIR=$PWD "
            "CHECKPOINT=$STARVLA_UNIDRIVEVLA_B2D_STAGE3 SAVE_PATH=evaluation/unidrivevla_b2d_stage3 "
            "bash bench2drive/leaderboard/scripts/run_evaluation_multi_unidrivevla.sh"
        ),
        "upstream_bench2drive_metrics": (
            "cd third_party/unidrivevla/Bench2Drive && "
            "python ./bench2drive/tools/statistic_route_json.py --route_dir evaluation/unidrivevla_b2d_stage3"
        ),
        "upstream_nuscenes_stage3_eval": (
            "cd third_party/unidrivevla/nuScenes && "
            "bash tools/dist_eval.sh projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py "
            "$STARVLA_UNIDRIVEVLA_NUSC_BASE_STAGE3 8"
        ),
        "zero_to_one_nuscenes_stage1": (
            "cd third_party/unidrivevla/nuScenes && "
            "bash tools/dist_train.sh projects/configs/UniDriveVLA/unidrivevla_stage1_2b_no_cotraining.py "
            "8 unidrivevla_stage1_2b_no_cotrain"
        ),
        "zero_to_one_nuscenes_stage2": (
            "cd third_party/unidrivevla/nuScenes && "
            "STAGE1_CHECKPOINT=$STAGE1_CHECKPOINT "
            "bash tools/dist_train.sh projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py 8 unidrivevla_stage2_2b"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit UniDriveVLA example reproduction readiness.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--check-hf", action="store_true")
    parser.add_argument("--trainability-artifact", default=DEFAULT_TRAINABILITY_ARTIFACT)
    parser.add_argument("--control-artifact", default=DEFAULT_CONTROL_ARTIFACT)
    parser.add_argument("--nuscenes-metric-artifact", default=DEFAULT_NUSCENES_METRIC_ARTIFACT)
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    payload = build_unidrivevla_example_audit(
        repo_root=args.repo_root,
        check_hf=args.check_hf,
        trainability_artifact=args.trainability_artifact,
        control_artifact=args.control_artifact,
        nuscenes_metric_artifact=args.nuscenes_metric_artifact,
    )
    write_unidrivevla_example_audit(payload, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
