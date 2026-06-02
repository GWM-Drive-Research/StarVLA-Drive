"""Audit external blockers for official autonomous-driving benchmark claims.

This preflight is intentionally stricter than the trainability smoke gates. A
finite loss/backward/update row proves a model can train on the canonical
contract; it does not prove Waymo RFS, Bench2Drive closed-loop, or standard
py123d raw-root readiness. This module makes those remaining external blockers
machine-readable.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.eval.bench2drive_eval import validate_bench2drive_control_jsonl
from starVLA.eval.official_benchmark_gates import build_official_benchmark_gates
from starVLA.eval.waymo_e2e_export import (
    validate_waymo_e2e_prediction_jsonl,
    validate_waymo_e2e_submission_json,
)
from starVLA.eval.waymo_rfs_artifact import FORMAT_VERSION as WAYMO_RFS_FORMAT
from starVLA.tools.audit_dwc_gate_inputs import (
    _tfrecord_counts,
    audit_navsim_inputs,
)

FORMAT_VERSION = "starvla_official_blockers_v1"

WAYMO_DATA_PROTO = "waymo_open_dataset.protos.end_to_end_driving_data_pb2"
WAYMO_SUBMISSION_PROTO = "waymo_open_dataset.protos.end_to_end_driving_submission_pb2"
KITTI360_REQUIRED_DIRS = ("data_2d_raw", "data_3d_raw", "data_poses", "calibration")


def build_official_blocker_preflight(
    *,
    env: Mapping[str, str] | None = None,
    installed_modules: set[str] | None = None,
    navsim_metrics_path: str | Path | None = None,
    waymo_rfs_path: str | Path | None = None,
    waymo_submission_path: str | Path | None = None,
    bench2drive_score_path: str | Path | None = None,
    bench2drive_control_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return external official-blocker rows for the current DWC/runtime state."""

    source_env = env or os.environ
    gates = (
        _navsim_gate(source_env, navsim_metrics_path),
        _waymo_gate(source_env, installed_modules, waymo_rfs_path, waymo_submission_path),
        _bench2drive_gate(source_env, installed_modules, bench2drive_score_path, bench2drive_control_path),
        _av2_gate(source_env, installed_modules),
        _kitti360_gate(source_env, installed_modules),
    )
    return {
        "format": FORMAT_VERSION,
        "summary": {
            "gates": len(gates),
            "ready": sum(gate["status"] == "ready" for gate in gates),
            "metric_pending": sum(gate["status"] == "metric_pending" for gate in gates),
            "blocked": sum(gate["status"] not in {"ready", "metric_pending"} for gate in gates),
            "blockers": sum(len(gate["blockers"]) for gate in gates),
        },
        "gates": list(gates),
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render the official-blocker preflight as Markdown."""

    summary = report["summary"]
    lines = [
        "# StarVLA-Drive Official Blockers",
        "",
        f"- Gates: {summary['gates']}",
        f"- Ready: {summary['ready']}",
        f"- Metric pending: {summary['metric_pending']}",
        f"- Blocked: {summary['blocked']}",
        "",
        "| Gate | Dataset | Status | Blockers | Next Actions |",
        "| --- | --- | --- | --- | --- |",
    ]
    for gate in report["gates"]:
        lines.append(
            "| "
            f"`{_escape(gate['gate_id'])}` | "
            f"{_escape(gate['dataset'])} | "
            f"`{_escape(gate['status'])}` | "
            f"{_inline_code_list(gate['blockers'])} | "
            f"{_inline_text_list(gate['next_actions'])} |"
        )
    return "\n".join(lines)


def write_official_blocker_preflight(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write JSON and/or Markdown preflight artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_report(report) + "\n", encoding="utf-8")


def _navsim_gate(
    env: Mapping[str, str],
    navsim_metrics_path: str | Path | None,
) -> dict[str, Any]:
    metrics_path = navsim_metrics_path or env.get("NAVSIM_METRICS_ARTIFACT")
    official_gate = build_official_benchmark_gates(navsim_metrics_path=metrics_path)[0]
    audit = audit_navsim_inputs(
        dataset_root=env.get("DWC_OPENSCENE_LAYOUT_ROOT") or env.get("DWC_OPENSCENE_ROOT"),
        package_root=env.get("DWC_OPENSCENE_PACKAGE_ROOT"),
        devkit_root=env.get("NAVSIM_DEVKIT_ROOT"),
        metric_cache=env.get("NAVSIM_METRIC_CACHE"),
    )
    if official_gate.official_claim_ready:
        status = "ready"
        blockers: list[str] = []
    else:
        blockers = list(audit.get("issues", ()))
        blockers.extend(_artifact_blockers(official_gate.issues, default="missing_navsim_metrics_artifact"))
        status = "metric_pending" if audit.get("official_eval_ready") else _navsim_blocked_status(blockers)
    return _gate(
        gate_id="navsim_official_pdms",
        dataset="NAVSIM/OpenScene",
        benchmark="navsim",
        status=status,
        blockers=blockers,
        evidence={
            "official_eval_ready": bool(audit.get("official_eval_ready")),
            "official_metric_ready": bool(official_gate.official_claim_ready),
            "metrics_artifact": str(metrics_path) if _path_supplied(metrics_path) else None,
        },
        next_actions=(
            "run NAVSIM official run_pdm_score.py and convert the full score CSV"
            if status != "ready"
            else "rerun per promoted checkpoint/config before each public metric claim"
        ),
    )


def _waymo_gate(
    env: Mapping[str, str],
    installed_modules: set[str] | None,
    waymo_rfs_path: str | Path | None,
    waymo_submission_path: str | Path | None,
) -> dict[str, Any]:
    root = _env_path(env, "DWC_WAYMO_E2E_ROOT")
    sdk_path = _env_path(env, "WAYMO_OPEN_DATASET_SDK_PATH")
    rfs_path = waymo_rfs_path or env.get("WAYMO_RFS_ARTIFACT") or env.get("WAYMO_RFS_PATH")
    submission_path = (
        waymo_submission_path
        or env.get("WAYMO_SUBMISSION_ARTIFACT")
        or env.get("WAYMO_SUBMISSION_PATH")
    )
    counts = _tfrecord_counts(root) if root is not None else {"train": 0, "val": 0, "test": 0, "other": 0}
    train_val_ready = bool(root is not None and root.exists() and counts["train"] + counts["val"] > 0)
    data_proto_ready = _module_available(WAYMO_DATA_PROTO, installed_modules, sdk_path=sdk_path)
    submission_proto_ready = _module_available(WAYMO_SUBMISSION_PROTO, installed_modules, sdk_path=sdk_path)
    submission = _waymo_submission_artifact(submission_path)
    submission_exists = submission["exists"]
    submission_ready = submission["ready"]
    rfs = _metric_artifact(
        rfs_path,
        ("rfs", "RFS", "realism_factor_score"),
        expected_format=WAYMO_RFS_FORMAT,
        expected_fields={
            "benchmark": "waymo_e2e",
            "metric_scope": "official_waymo_rfs",
            "claim_scope": "official",
            "source_format": "waymo_e2ed_rfs_json",
        },
    )

    blockers: list[str] = []
    if root is None or not root.exists():
        blockers.append("missing_waymo_root")
    elif not train_val_ready:
        blockers.append("missing_waymo_train_or_val_tfrecords")
    if not data_proto_ready:
        blockers.append("missing_waymo_e2e_data_proto")
    if not submission_proto_ready:
        blockers.append("missing_waymo_e2e_submission_proto")
    if not submission_exists:
        blockers.append("missing_waymo_submission_artifact")
    elif not submission_ready:
        blockers.append("invalid_waymo_submission_artifact")
        blockers.extend(submission["issues"])
    if not rfs["metric_ready"]:
        blockers.append("missing_waymo_rfs_artifact" if not rfs["exists"] else "invalid_waymo_rfs_artifact")
        blockers.extend(rfs["issues"])

    if rfs["metric_ready"] and submission_ready:
        status = "ready"
        blockers = []
    elif not train_val_ready:
        status = "data_blocked"
    elif not (data_proto_ready and submission_proto_ready):
        status = "runtime_blocked"
    elif submission_ready and not rfs["metric_ready"]:
        status = "metric_pending"
    else:
        status = "artifact_blocked"
    return _gate(
        gate_id="waymo_official_rfs",
        dataset="Waymo E2E/WOD-E2E",
        benchmark="waymo_e2e",
        status=status,
        blockers=blockers,
        evidence={
            "root": str(root) if root is not None else None,
            "tfrecord_counts": counts,
            "train_val_tfrecords_ready": train_val_ready,
            "waymo_data_proto_ready": data_proto_ready,
            "waymo_submission_proto_ready": submission_proto_ready,
            "submission_artifact_exists": submission_exists,
            "submission_artifact_ready": submission_ready,
            "rfs_metric_ready": rfs["metric_ready"],
        },
        next_actions=(
            "install or point WAYMO_OPEN_DATASET_SDK_PATH at the E2ED proto runtime"
            if status == "runtime_blocked"
            else "score the exported Waymo submission with official RFS/challenge tooling"
            if status == "metric_pending"
            else "generate accepted Waymo submission and RFS artifacts"
            if status != "ready"
            else "append the RFS artifact to official_benchmark_gates"
        ),
    )


def _bench2drive_gate(
    env: Mapping[str, str],
    installed_modules: set[str] | None,
    bench2drive_score_path: str | Path | None,
    bench2drive_control_path: str | Path | None,
) -> dict[str, Any]:
    score_path = (
        bench2drive_score_path
        or env.get("BENCH2DRIVE_SCORE_ARTIFACT")
        or env.get("BENCH2DRIVE_SCORE_JSON")
    )
    control_path = bench2drive_control_path or env.get("BENCH2DRIVE_CONTROL_EXPORT")
    official_gate = build_official_benchmark_gates(
        bench2drive_score_path=score_path,
        bench2drive_control_path=control_path,
    )[2]
    control = _bench2drive_control_validation(control_path)
    carla_ready = _runtime_path_ready(env, ("CARLA_ROOT", "BENCH2DRIVE_CARLA_ROOT")) or _module_available(
        "carla",
        installed_modules,
    )
    bench_runtime_ready = _runtime_path_ready(env, ("BENCH2DRIVE_ROOT", "BENCH2DRIVE_DEVKIT_ROOT")) or _module_available(
        "leaderboard",
        installed_modules,
    )

    blockers: list[str] = []
    if not control["ready"]:
        blockers.append("missing_or_invalid_bench2drive_control_export")
        blockers.extend(control["issues"])
    if not carla_ready:
        blockers.append("missing_carla_runtime")
    if not bench_runtime_ready:
        blockers.append("missing_bench2drive_runtime")
    if not official_gate.official_claim_ready:
        if official_gate.status in {"control_artifact_missing", "control_artifact_invalid"}:
            blockers.extend(official_gate.issues)
        elif _path_supplied(score_path):
            blockers.append("invalid_bench2drive_score_artifact")
            blockers.extend(official_gate.issues)
        else:
            blockers.append("missing_bench2drive_score_artifact")
            blockers.extend(official_gate.issues)

    if official_gate.official_claim_ready:
        status = "ready"
        blockers = []
    elif not control["ready"]:
        status = "artifact_blocked"
    elif not (carla_ready and bench_runtime_ready):
        status = "runtime_blocked"
    else:
        status = "metric_pending"
    return _gate(
        gate_id="bench2drive_carla_closed_loop",
        dataset="Bench2Drive",
        benchmark="bench2drive",
        status=status,
        blockers=blockers,
        evidence={
            "control_export": str(control_path) if _path_supplied(control_path) else None,
            "control_export_ready": bool(control["ready"]),
            "carla_runtime_ready": bool(carla_ready),
            "bench2drive_runtime_ready": bool(bench_runtime_ready),
            "official_score_ready": bool(official_gate.official_claim_ready),
        },
        next_actions=(
            "provide CARLA and Bench2Drive runtime paths, then run the closed-loop bridge"
            if status == "runtime_blocked"
            else "run CARLA closed-loop scoring and normalize the score artifact"
            if status == "metric_pending"
            else "export and validate Bench2Drive control rows before closed-loop scoring"
            if status != "ready"
            else "append the normalized score artifact to official_benchmark_gates"
        ),
    )


def _av2_gate(env: Mapping[str, str], installed_modules: set[str] | None) -> dict[str, Any]:
    root = _env_path(env, "DWC_AV2_ROOT")
    py123d_ready = _py123d_ready(env, installed_modules)
    split_dirs = _av2_split_dirs(root)
    blockers: list[str] = []
    if root is None or not root.exists():
        blockers.append("missing_av2_root")
    if not split_dirs:
        blockers.append("missing_av2_standard_sensor_split")
    if not py123d_ready:
        blockers.append("missing_py123d_conversion_environment")
    status = "ready" if not blockers else "data_blocked"
    return _gate(
        gate_id="av2_standard_sensor_root",
        dataset="Argoverse 2",
        benchmark="py123d_av2",
        status=status,
        blockers=blockers,
        evidence={
            "root": str(root) if root is not None else None,
            "standard_sensor_splits": split_dirs,
            "py123d_ready": py123d_ready,
        },
        next_actions=(
            "run py123d export into CanonicalDrivingWindow manifest"
            if status == "ready"
            else "locate or extract an AV2 sensor root with train/val/test split directories"
        ),
    )


def _kitti360_gate(env: Mapping[str, str], installed_modules: set[str] | None) -> dict[str, Any]:
    root = _env_path(env, "DWC_KITTI360_ROOT")
    py123d_ready = _py123d_ready(env, installed_modules)
    missing_dirs = [
        f"missing_kitti360_standard_dir:{name}"
        for name in KITTI360_REQUIRED_DIRS
        if root is None or not (root / name).exists()
    ]
    blockers = list(missing_dirs)
    if root is None or not root.exists():
        blockers.insert(0, "missing_kitti360_root")
    elif (root / "data").exists() and missing_dirs:
        blockers.append("non_standard_kitti360_fallback_data_dir")
    if not py123d_ready:
        blockers.append("missing_py123d_conversion_environment")
    status = "ready" if not blockers else "data_blocked"
    return _gate(
        gate_id="kitti360_standard_raw_root",
        dataset="KITTI-360",
        benchmark="py123d_kitti360",
        status=status,
        blockers=blockers,
        evidence={
            "root": str(root) if root is not None else None,
            "required_dirs": list(KITTI360_REQUIRED_DIRS),
            "py123d_ready": py123d_ready,
        },
        next_actions=(
            "run py123d export into CanonicalDrivingWindow manifest"
            if status == "ready"
            else "locate or extract the raw KITTI-360 dirs required by py123d"
        ),
    )


def _gate(
    *,
    gate_id: str,
    dataset: str,
    benchmark: str,
    status: str,
    blockers: Sequence[str],
    evidence: Mapping[str, Any],
    next_actions: str | Sequence[str],
) -> dict[str, Any]:
    actions = (next_actions,) if isinstance(next_actions, str) else tuple(next_actions)
    return {
        "gate_id": gate_id,
        "dataset": dataset,
        "benchmark": benchmark,
        "status": status,
        "ready": status == "ready",
        "blockers": _dedupe(blockers),
        "evidence": dict(evidence),
        "next_actions": list(actions),
    }


def _module_available(
    module_name: str,
    installed_modules: set[str] | None,
    *,
    sdk_path: Path | None = None,
) -> bool:
    if installed_modules is not None and module_name in installed_modules:
        return True
    if sdk_path is not None and _module_file_exists(sdk_path, module_name):
        return True
    if installed_modules is not None:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _module_file_exists(root: Path, module_name: str) -> bool:
    relative = Path(*module_name.split(".")).with_suffix(".py")
    candidates = (root / relative, root / "src" / relative)
    return any(candidate.exists() for candidate in candidates)


def _metric_artifact(
    path: str | Path | None,
    metric_names: Sequence[str],
    *,
    expected_format: str | None = None,
    expected_fields: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if not _path_supplied(path):
        return {"exists": False, "metric_ready": False, "issues": []}
    artifact_path = Path(path)
    if not artifact_path.exists():
        return {
            "exists": False,
            "metric_ready": False,
            "issues": [f"artifact path does not exist: {artifact_path}"],
        }
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"exists": True, "metric_ready": False, "issues": [f"invalid JSON artifact: {exc}"]}
    if not isinstance(payload, Mapping):
        return {"exists": True, "metric_ready": False, "issues": ["artifact must be a JSON object"]}
    issues: list[str] = []
    if expected_format is not None and payload.get("format") != expected_format:
        issues.append(f"artifact must be normalized {expected_format}")
    for field, expected in (expected_fields or {}).items():
        if str(payload.get(field, "")).lower() != expected.lower():
            issues.append(f"artifact must set {field}={expected}")
    metric_ready = any(payload.get(name) is not None for name in metric_names)
    if not metric_ready:
        issues.append(f"missing one of expected metrics: {', '.join(metric_names)}")
    metric_ready = metric_ready and not issues
    return {"exists": True, "metric_ready": metric_ready, "issues": issues}


def _waymo_submission_artifact(path: str | Path | None) -> dict[str, Any]:
    if not _path_supplied(path):
        return {"exists": False, "ready": False, "issues": []}
    artifact_path = Path(path)
    if not artifact_path.exists():
        return {"exists": False, "ready": False, "issues": [f"submission path does not exist: {artifact_path}"]}
    if not artifact_path.is_file():
        return {"exists": False, "ready": False, "issues": [f"submission path is not a file: {artifact_path}"]}
    try:
        if artifact_path.suffix == ".json":
            validation = validate_waymo_e2e_submission_json(artifact_path)
        elif artifact_path.suffix == ".jsonl":
            validation = validate_waymo_e2e_prediction_jsonl(artifact_path)
        else:
            return {"exists": True, "ready": True, "issues": []}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"exists": True, "ready": False, "issues": [f"Waymo submission artifact is invalid: {exc}"]}
    return {
        "exists": True,
        "ready": bool(validation.get("ok")),
        "issues": [str(issue) for issue in validation.get("issues", ())],
    }


def _bench2drive_control_validation(path: str | Path | None) -> dict[str, Any]:
    if not _path_supplied(path):
        return {"ready": False, "issues": ["missing_bench2drive_control_export"]}
    try:
        payload = validate_bench2drive_control_jsonl(path)
    except OSError as exc:
        return {"ready": False, "issues": [f"cannot_read_bench2drive_control_export:{exc}"]}
    issues = [str(issue) for issue in payload.get("issues", ())]
    return {"ready": bool(payload.get("ok")), "issues": issues}


def _artifact_blockers(issues: Sequence[str], *, default: str) -> list[str]:
    return [str(issue) for issue in issues] if issues else [default]


def _navsim_blocked_status(blockers: Sequence[str]) -> str:
    if any("devkit" in blocker or "metric_cache" in blocker for blocker in blockers):
        return "runtime_blocked"
    return "data_blocked"


def _av2_split_dirs(root: Path | None) -> list[str]:
    if root is None or not root.exists():
        return []
    sensor_root = root / "sensor" if (root / "sensor").exists() else root
    return [split for split in ("train", "val", "test") if (sensor_root / split).exists()]


def _py123d_ready(env: Mapping[str, str], installed_modules: set[str] | None) -> bool:
    if _module_available("py123d", installed_modules):
        return True
    configured = env.get("PY123D_PYTHON")
    if not configured:
        return False
    path = Path(configured)
    return path.exists() or shutil.which(configured) is not None


def _runtime_path_ready(env: Mapping[str, str], names: Sequence[str]) -> bool:
    return any(_env_path(env, name) is not None and _env_path(env, name).exists() for name in names)


def _env_path(env: Mapping[str, str], name: str) -> Path | None:
    value = env.get(name)
    if value is None or not value.strip():
        return None
    return Path(value)


def _file_exists(path: str | Path | None) -> bool:
    return _path_supplied(path) and Path(path).is_file()


def _path_supplied(path: str | Path | None) -> bool:
    return path is not None and bool(str(path).strip())


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def _inline_code_list(values: object) -> str:
    if not isinstance(values, list) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _inline_text_list(values: object) -> str:
    if not isinstance(values, list) or not values:
        return "none"
    return "<br>".join(_escape(value) for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit DWC official benchmark blockers.")
    parser.add_argument("--navsim-metrics")
    parser.add_argument("--waymo-rfs")
    parser.add_argument("--waymo-submission")
    parser.add_argument("--bench2drive-score")
    parser.add_argument("--bench2drive-control-export")
    parser.add_argument("--waymo-root")
    parser.add_argument("--waymo-sdk-path")
    parser.add_argument("--av2-root")
    parser.add_argument("--kitti360-root")
    parser.add_argument("--py123d-python")
    parser.add_argument("--carla-root")
    parser.add_argument("--bench2drive-root")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    env = dict(os.environ)
    _set_if_supplied(env, "DWC_WAYMO_E2E_ROOT", args.waymo_root)
    _set_if_supplied(env, "WAYMO_OPEN_DATASET_SDK_PATH", args.waymo_sdk_path)
    _set_if_supplied(env, "DWC_AV2_ROOT", args.av2_root)
    _set_if_supplied(env, "DWC_KITTI360_ROOT", args.kitti360_root)
    _set_if_supplied(env, "PY123D_PYTHON", args.py123d_python)
    _set_if_supplied(env, "CARLA_ROOT", args.carla_root)
    _set_if_supplied(env, "BENCH2DRIVE_ROOT", args.bench2drive_root)

    report = build_official_blocker_preflight(
        env=env,
        navsim_metrics_path=args.navsim_metrics,
        waymo_rfs_path=args.waymo_rfs,
        waymo_submission_path=args.waymo_submission,
        bench2drive_score_path=args.bench2drive_score,
        bench2drive_control_path=args.bench2drive_control_export,
    )
    write_official_blocker_preflight(report, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


def _set_if_supplied(env: dict[str, str], key: str, value: str | None) -> None:
    if value:
        env[key] = value


if __name__ == "__main__":
    raise SystemExit(main())
