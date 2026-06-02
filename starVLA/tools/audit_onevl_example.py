"""Audit the OneVL migration against the StarVLA reproduction workflow."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_onevl_example_audit_v1"

DEFAULT_TRAINABILITY_ARTIFACT = "outputs/starvla_drive/trainability/onevlcompat_local.json"

REQUIRED_STARVLA_FILES = (
    "docs/reproductions/onevlcompat.md",
    "docs/reproductions/onevlcompat.recipe.json",
    "examples/NAVSIM/train_files/onevl_compat_smoke.yaml",
    "starVLA/model/modules/onevl.py",
    "starVLA/model/modules/onevl_upstream.py",
    "starVLA/tools/build_onevl_navsim_manifest.py",
    "starVLA/tools/onevl_upstream_inference.py",
    "starVLA/tools/onevl_training_recipe.py",
    "starVLA/tools/submit_onevl_dlc.py",
    "starVLA/tools/collect_onevl_navsim_metric.py",
    "starVLA/tools/collect_onevl_reproduction_evidence.py",
    "starVLA/tools/audit_onevl_checkpoint.py",
    "starVLA/tools/onevl_reproduction_runner.py",
    "starVLA/tools/resolve_onevl_assets.py",
    "starVLA/tools/onevl_navsim_submission.py",
    "starVLA/tools/onevl_navsim_parallel_score.py",
    "starVLA/model/framework/reproductions/driving_algorithm_zoo.py",
)

RELEASED_CHECKPOINT_ENV = (
    "STARVLA_ONEVL_MODEL_PATH",
    "STARVLA_ONEVL_IMAGE_BASE_PATH",
    "STARVLA_ONEVL_NAVSIM_REF_JSON",
)

ZERO_TO_ONE_TRAINING_ENV = (
    "STARVLA_ONEVL_QWEN3VL_4B",
    "STARVLA_ONEVL_VISUAL_AUX_DECODER",
    "STARVLA_ONEVL_TRAIN_JSONL",
)


def build_onevl_example_audit(
    *,
    repo_root: str | Path = ".",
    trainability_artifact: str | Path = DEFAULT_TRAINABILITY_ARTIFACT,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return the current OneVL source, migration, and evidence state."""

    root = Path(repo_root)
    environment = dict(os.environ if env is None else env)
    source_paths = tuple(_relative_to_root(path, root) for path in _expected_upstream_paths(root).values())
    gates = (
        _file_gate("upstream_source", root, source_paths),
        _file_gate("starvla_migration_assets", root, REQUIRED_STARVLA_FILES),
        _json_status_gate(
            "starvla_trainability_smoke",
            root / trainability_artifact,
            expected_format="starvla_trainability_smoke_v1",
        ),
        _env_path_gate("released_checkpoint_parity_inputs", root, environment, RELEASED_CHECKPOINT_ENV),
        _env_path_gate("zero_to_one_training_inputs", root, environment, ZERO_TO_ONE_TRAINING_ENV),
        _onevl_metric_artifact_gate("official_navsim_metric", root, environment, "STARVLA_ONEVL_NAVSIM_METRIC_JSON"),
    )
    passed = [gate["name"] for gate in gates if gate["status"] == "passed"]
    blocked = [gate["name"] for gate in gates if gate["status"] != "passed"]
    return {
        "format": FORMAT_VERSION,
        "framework": "OneVLCompat",
        "upstream": {
            "inference_repo": "https://github.com/xiaomi-research/onevl",
            "training_repo": "https://github.com/GeorgeLuImmortal/OneVL_training",
            "required_paths": list(source_paths),
        },
        "claim_boundary": _claim_boundary(gates),
        "gates": list(gates),
        "passed_gates": passed,
        "blocked_gates": blocked,
        "next_evidence": _next_evidence(gates),
    }


def _file_gate(name: str, root: Path, paths: Sequence[str]) -> dict[str, Any]:
    missing = [path for path in paths if not (root / path).exists()]
    return {
        "name": name,
        "status": "passed" if not missing else "missing",
        "missing": missing,
        "paths": list(paths),
    }


def _relative_to_root(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _expected_upstream_paths(repo_root: str | Path = ".") -> dict[str, Path]:
    """Return source paths expected for a OneVL migration without importing torch."""

    root = Path(repo_root)
    return {
        "inference_repo": root / "third_party" / "onevl",
        "training_repo": root / "third_party" / "onevl_training",
        "inference_script": root / "third_party" / "onevl" / "infer_onevl.py",
        "navsim_converter": root / "third_party" / "onevl" / "output" / "navsim" / "convert_to_eval.py",
        "latent_cot_patch": root / "third_party" / "onevl_training" / "swift" / "model" / "models" / "latent_cot.py",
        "latent_cot_template": root / "third_party" / "onevl_training" / "swift" / "template" / "templates" / "qwen.py",
        "latent_cot_loss": root / "third_party" / "onevl_training" / "swift" / "loss" / "latent_cot.py",
    }


def _json_status_gate(name: str, path: Path, *, expected_format: str) -> dict[str, Any]:
    if not path.exists():
        return {
            "name": name,
            "status": "missing",
            "artifact": str(path),
            "expected_format": expected_format,
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"name": name, "status": "invalid", "artifact": str(path), "error": str(exc)}
    status = "passed" if payload.get("format") == expected_format and payload.get("ok", True) else "invalid"
    return {
        "name": name,
        "status": status,
        "artifact": str(path),
        "expected_format": expected_format,
        "artifact_format": payload.get("format"),
    }


def _env_path_gate(
    name: str,
    root: Path,
    env: Mapping[str, str],
    keys: Sequence[str],
) -> dict[str, Any]:
    entries = []
    for key in keys:
        value = env.get(key, "")
        path = Path(value) if value else None
        exists = bool(path and (path if path.is_absolute() else root / path).exists())
        entries.append({"env": key, "value": value, "exists": exists})
    return {
        "name": name,
        "status": "passed" if all(entry["exists"] for entry in entries) else "blocked",
        "requirements": entries,
    }


def _single_env_artifact_gate(name: str, root: Path, env: Mapping[str, str], key: str) -> dict[str, Any]:
    value = env.get(key, "")
    candidate = Path(value) if value else None
    exists = bool(candidate and (candidate if candidate.is_absolute() else root / candidate).exists())
    return {
        "name": name,
        "status": "passed" if exists else "blocked",
        "env": key,
        "artifact": value,
    }


def _onevl_metric_artifact_gate(name: str, root: Path, env: Mapping[str, str], key: str) -> dict[str, Any]:
    value = env.get(key, "")
    candidate = Path(value) if value else None
    path = candidate if candidate and candidate.is_absolute() else root / candidate if candidate else None
    if path is None or not path.exists():
        return {
            "name": name,
            "status": "blocked",
            "env": key,
            "artifact": value,
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"name": name, "status": "invalid", "env": key, "artifact": value, "error": str(exc)}
    if payload.get("format") == "starvla_onevl_navsim_metric_v1":
        status = "passed" if payload.get("starvla_promotable") else "reference_only"
        return {
            "name": name,
            "status": status,
            "env": key,
            "artifact": value,
            "artifact_format": payload.get("format"),
            "artifact_origin": payload.get("artifact_origin"),
            "metric_scope": payload.get("metric_scope"),
            "claim_scope": payload.get("claim_scope"),
            "pdms": payload.get("pdms"),
        }
    if payload.get("metric_scope") == "official_navsim" and payload.get("claim_scope") == "official":
        return {
            "name": name,
            "status": "passed",
            "env": key,
            "artifact": value,
            "artifact_format": payload.get("format"),
            "metric_scope": payload.get("metric_scope"),
            "claim_scope": payload.get("claim_scope"),
            "pdms": payload.get("pdms"),
        }
    return {
        "name": name,
        "status": "invalid",
        "env": key,
        "artifact": value,
        "artifact_format": payload.get("format"),
        "metric_scope": payload.get("metric_scope"),
        "claim_scope": payload.get("claim_scope"),
    }


def _claim_boundary(gates: Sequence[Mapping[str, Any]]) -> str:
    statuses = {str(gate["name"]): str(gate["status"]) for gate in gates}
    if statuses.get("official_navsim_metric") == "passed":
        return "official_metric_comparable"
    if statuses.get("starvla_trainability_smoke") == "passed":
        return "public_fixture_smoke"
    if statuses.get("upstream_source") == "passed" and statuses.get("starvla_migration_assets") == "passed":
        return "import_or_shape_smoke"
    return "planned"


def _next_evidence(gates: Sequence[Mapping[str, Any]]) -> list[str]:
    statuses = {str(gate["name"]): str(gate["status"]) for gate in gates}
    missing = {name for name, status in statuses.items() if status != "passed"}
    actions = []
    if "starvla_trainability_smoke" in missing:
        actions.append("run OneVLCompat trainability smoke and save the JSON artifact")
    if "released_checkpoint_parity_inputs" in missing:
        actions.append("resolve the released OneVL checkpoint or set STARVLA_ONEVL_MODEL_PATH, then set image-root and NAVSIM-reference env vars for upstream parity")
    if statuses.get("official_navsim_metric") == "reference_only":
        actions.append("run a StarVLA-managed official NAVSIM metric and collect it with artifact_origin=starvla_official_run")
    elif "official_navsim_metric" in missing:
        actions.append("run official NAVSIM metric and point STARVLA_ONEVL_NAVSIM_METRIC_JSON at the artifact")
    if "zero_to_one_training_inputs" in missing:
        actions.append("resolve Qwen3-VL and visual decoder assets, then set OneVL train JSONL for 0-1 training parity")
    return actions


def _markdown(audit: Mapping[str, Any]) -> str:
    lines = [
        "# OneVLCompat Audit",
        "",
        f"- Format: `{audit['format']}`",
        f"- Framework: `{audit['framework']}`",
        f"- Claim boundary: `{audit['claim_boundary']}`",
        "",
        "## Gates",
    ]
    for gate in audit["gates"]:
        lines.append(f"- `{gate['name']}`: `{gate['status']}`")
    lines.extend(["", "## Next Evidence"])
    for action in audit["next_evidence"]:
        lines.append(f"- {action}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit the StarVLA OneVL migration evidence.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--trainability-artifact", default=DEFAULT_TRAINABILITY_ARTIFACT)
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    audit = build_onevl_example_audit(
        repo_root=args.repo_root,
        trainability_artifact=args.trainability_artifact,
    )
    rendered = json.dumps(audit, indent=2, sort_keys=True)
    if args.output_json:
        output_json = Path(args.output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(rendered + "\n", encoding="utf-8")
    if args.output_md:
        output_md = Path(args.output_md)
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(_markdown(audit), encoding="utf-8")
    if not args.output_json and not args.output_md:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
