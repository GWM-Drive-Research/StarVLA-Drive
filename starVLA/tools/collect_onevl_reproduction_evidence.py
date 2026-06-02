"""Collect reviewable OneVL reproduction evidence from run directories."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


FORMAT_VERSION = "starvla_onevl_reproduction_evidence_v1"
PROGRESS_RE = re.compile(r"(?P<current>\d+)/(?P<total>\d+)\s+\[(?P<elapsed>[0-9:]+)<")
TRAINING_STEP_RE = re.compile(r"(?P<current>\d+)\s*/\s*(?P<total>\d+)")
CHECKPOINT_RE = re.compile(r"checkpoint-(?P<step>\d+)$")
INFERENCE_OUTPUT_FILES = {
    "predictions": "onevl_navsim_predictions.json",
    "starvla_predictions": "onevl_navsim_predictions_starvla.json",
    "eval_input": "onevl_navsim_eval_input.json",
    "upstream_patch": "onevl_upstream_patch.json",
}


def parse_exact_metric_progress(text: str) -> dict[str, Any] | None:
    """Parse the latest tqdm progress marker from NAVSIM exact-score logs."""

    matches = list(PROGRESS_RE.finditer(text))
    if not matches:
        return None
    latest = matches[-1]
    current = int(latest.group("current"))
    total = int(latest.group("total"))
    return {
        "current": current,
        "total": total,
        "elapsed": latest.group("elapsed"),
        "fraction": current / total if total else 0.0,
    }


def collect_exact_metric_evidence(run_dir: str | Path) -> dict[str, Any]:
    """Collect exact NAVSIM script replay evidence from one run directory."""

    root = Path(run_dir)
    score_dir = root / "official_metrics"
    metric_json = score_dir / "onevl_navsim_exact.json"
    manifest_json = score_dir / "onevl_navsim_exact_manifest.json"
    score_csv = score_dir / "onevl_navsim_exact_score.csv"
    log_path = score_dir / "run_pdm_score_from_submission.log"
    payload: dict[str, Any] = {
        "run_dir": str(root),
        "exists": root.exists(),
        "metric_json": _file_status(metric_json),
        "manifest_json": _file_status(manifest_json),
        "score_csv": _file_status(score_csv),
        "log": _file_status(log_path),
        "status": "missing_run_dir",
        "claim_boundary": "Exact NAVSIM script replay is passed only when metric_json and manifest_json both exist.",
    }
    if not root.exists():
        return payload
    payload["status"] = "running_or_incomplete"
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        payload["progress"] = parse_exact_metric_progress(text)
    if metric_json.exists():
        metric_payload = _load_json_object(metric_json)
        payload["metric"] = {
            key: metric_payload.get(key)
            for key in (
                "pdms",
                "pdms_source",
                "valid_scenario_records",
                "artifact_origin",
                "starvla_promotable",
            )
            if key in metric_payload
        }
    if metric_json.exists() and manifest_json.exists():
        payload["status"] = "complete"
    return payload


def collect_training_run_evidence(name: str, run_dir: str | Path) -> dict[str, Any]:
    """Collect stage/checkpoint evidence for one upstream OneVL training run."""

    root = Path(run_dir)
    stage_manifest = root / "onevl_train_stage_manifest.json"
    all_manifest = root / "onevl_train_all_manifest.json"
    stage2_root = root / "training" / "stage2_e2e"
    checkpoints = _checkpoint_statuses(stage2_root)
    log_paths = sorted((root / "training" / "logs").glob("*.log"))
    logs = [_file_status(path) for path in log_paths]
    logging_jsonl = sorted(stage2_root.glob("**/logging.jsonl"))
    latest_log = _latest_logging_jsonl(logging_jsonl)
    failure_markers = _training_failure_markers(log_paths)
    payload = {
        "name": name,
        "run_dir": str(root),
        "exists": root.exists(),
        "stage_manifest": _file_status(stage_manifest),
        "train_all_manifest": _file_status(all_manifest),
        "stage2_root": str(stage2_root),
        "stage2_root_exists": stage2_root.exists(),
        "stage2_checkpoints": checkpoints,
        "latest_stage2_checkpoint": checkpoints[-1] if checkpoints else None,
        "stage_logs": logs,
        "stage2_logging_jsonl": [_file_status(path) for path in logging_jsonl],
        "latest_stage2_log_record": latest_log,
        "latest_stage2_progress": _training_progress_from_record(latest_log),
        "failure_markers": failure_markers,
        "status": "missing_run_dir",
        "claim_boundary": (
            "Stage2 training evidence is passed only when a stage/train-all manifest and at least one "
            "stage2 checkpoint exist; downstream official NAVSIM scoring is still required."
        ),
    }
    has_stage_manifest = stage_manifest.exists() or all_manifest.exists()
    if root.exists():
        payload["status"] = "running_or_incomplete"
    if root.exists() and failure_markers and not has_stage_manifest:
        payload["status"] = "failed_or_interrupted_after_checkpoint" if checkpoints else "failed_or_interrupted"
    if root.exists() and has_stage_manifest and checkpoints:
        payload["status"] = "stage2_checkpoint_ready"
    return payload


def collect_inference_run_evidence(name: str, run_dir: str | Path) -> dict[str, Any]:
    """Collect prediction/conversion evidence for one upstream OneVL inference run."""

    root = Path(run_dir)
    files = {key: _file_status(root / filename) for key, filename in INFERENCE_OUTPUT_FILES.items()}
    prediction_shards = _inference_prediction_shards(root)
    payload = {
        "name": name,
        "run_dir": str(root),
        "exists": root.exists(),
        "files": files,
        "prediction_record_count": _json_record_count(root / INFERENCE_OUTPUT_FILES["predictions"]),
        "starvla_prediction_record_count": _json_record_count(root / INFERENCE_OUTPUT_FILES["starvla_predictions"]),
        "eval_input_record_count": _json_record_count(root / INFERENCE_OUTPUT_FILES["eval_input"]),
        "prediction_shards": prediction_shards,
        "prediction_shard_count": len(prediction_shards),
        "status": "missing_run_dir",
        "claim_boundary": (
            "Inference evidence is passed only when upstream predictions, StarVLA-normalized predictions, "
            "and NAVSIM eval input all exist; downstream official NAVSIM scoring is still required."
        ),
    }
    if not root.exists():
        return payload
    payload["status"] = "running_or_incomplete"
    if files["predictions"]["exists"]:
        payload["status"] = "predictions_ready"
    if files["predictions"]["exists"] and files["starvla_predictions"]["exists"] and files["eval_input"]["exists"]:
        payload["status"] = "converted_ready"
    return payload


def collect_onevl_reproduction_evidence(
    *,
    exact_run_dir: str | Path | None = None,
    training_runs: dict[str, str | Path] | None = None,
    inference_runs: dict[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Collect exact-metric and stage-training evidence for OneVL reproduction."""

    payload: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "claim_boundary": (
            "This file is an evidence index only. OneVL faithful reproduction still requires exact official "
            "metric artifacts plus newly trained checkpoint scoring."
        ),
        "exact_metric": None,
        "training_runs": {},
        "inference_runs": {},
    }
    if exact_run_dir is not None:
        payload["exact_metric"] = collect_exact_metric_evidence(exact_run_dir)
    for name, path in (training_runs or {}).items():
        payload["training_runs"][name] = collect_training_run_evidence(name, path)
    for name, path in (inference_runs or {}).items():
        payload["inference_runs"][name] = collect_inference_run_evidence(name, path)
    return payload


def _file_status(path: Path) -> dict[str, Any]:
    exists = path.exists()
    return {
        "path": str(path),
        "exists": exists,
        "size_bytes": path.stat().st_size if exists and path.is_file() else 0,
        "mtime": path.stat().st_mtime if exists else None,
    }


def _load_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def _checkpoint_statuses(root: Path) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    checkpoints = []
    for path in root.glob("**/checkpoint-*"):
        if not path.is_dir():
            continue
        match = CHECKPOINT_RE.search(path.name)
        step = int(match.group("step")) if match else -1
        checkpoints.append(
            {
                "path": str(path),
                "step": step,
                "mtime": path.stat().st_mtime,
            }
        )
    return sorted(checkpoints, key=lambda item: (item["step"], item["mtime"], item["path"]))


def _latest_logging_jsonl(paths: list[Path]) -> dict[str, Any] | None:
    records: list[tuple[float, dict[str, Any]]] = []
    for path in paths:
        try:
            lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        except OSError:
            continue
        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append((path.stat().st_mtime, {"path": str(path), **record}))
    if not records:
        return None
    return max(records, key=lambda item: (_training_step_for_sort(item[1]), item[0]))[1]


def _training_step_for_sort(record: dict[str, Any]) -> int:
    raw_global_step = record.get("global_step")
    if isinstance(raw_global_step, int):
        return raw_global_step
    raw_step = record.get("global_step/max_steps")
    if isinstance(raw_step, str):
        match = TRAINING_STEP_RE.search(raw_step)
        if match:
            return int(match.group("current"))
    return -1


def _training_progress_from_record(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    raw_step = record.get("global_step/max_steps")
    if isinstance(raw_step, str):
        match = TRAINING_STEP_RE.search(raw_step)
        if match:
            current = int(match.group("current"))
            total = int(match.group("total"))
            return {
                "current": current,
                "total": total,
                "fraction": current / total if total else 0.0,
            }
    raw_global_step = record.get("global_step")
    if isinstance(raw_global_step, int):
        return {"current": raw_global_step, "total": None, "fraction": None}
    return None


def _training_failure_markers(paths: list[Path]) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")[-200_000:]
        except OSError:
            continue
        if "CUDA out of memory" in text:
            markers.append(_marker(path, "cuda_out_of_memory", _line_with(text, "CUDA out of memory")))
        if re.search(r"\bKilled\b", text):
            markers.append(_marker(path, "process_killed", _line_with(text, "Killed")))
        if "Terminated" in text:
            markers.append(_marker(path, "terminated", _line_with(text, "Terminated")))
    return markers


def _inference_prediction_shards(root: Path) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    return [_file_status(path) for path in sorted(root.glob("_splits_*/predict_*.json"))]


def _json_record_count(path: Path) -> int | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict):
        for key in ("predictions", "results", "records", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return len(value)
        return len(payload)
    return None


def _marker(path: Path, kind: str, line: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "path": str(path),
        "line": line[:1000],
    }


def _line_with(text: str, needle: str) -> str:
    for line in reversed(text.splitlines()):
        if needle in line:
            return line.strip()
    return ""


def _parse_named_path_arg(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, path = value.split("=", 1)
    if not name:
        raise argparse.ArgumentTypeError("name cannot be empty")
    if not path:
        raise argparse.ArgumentTypeError("path cannot be empty")
    return name, path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect OneVL reproduction evidence from run directories.")
    parser.add_argument("--exact-run-dir")
    parser.add_argument("--training-run", action="append", type=_parse_named_path_arg, default=[])
    parser.add_argument("--inference-run", action="append", type=_parse_named_path_arg, default=[])
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)

    payload = collect_onevl_reproduction_evidence(
        exact_run_dir=args.exact_run_dir,
        training_runs=dict(args.training_run),
        inference_runs=dict(args.inference_run),
    )
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
