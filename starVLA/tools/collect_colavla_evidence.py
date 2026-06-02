"""Collect reviewable ColaVLA reproduction evidence from one run directory."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from starVLA.model.framework.reproductions.upstream_nuscenes_recipes import (
    COLAVLA_NUSCENES_RECIPE,
    MetricGate,
)


ITER_RE = re.compile(r"Iter \[(?P<iter>\d+)/(?P<max_iter>\d+)\](?P<body>.*)")
METRIC_ITER_RE = re.compile(r"(?:^|_)iter(?P<iteration>\d+)(?:_|\.|$)")
FLOAT_FIELD_RE = re.compile(
    r"(?P<key>[A-Za-z_][A-Za-z0-9_.]*):\s*"
    r"(?P<value>-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)"
    r"(?=\s*(?:,|\t|$))"
)
METRIC_LINE_RE = re.compile(
    r"^(?P<key>[A-Za-z_][A-Za-z0-9_.]*):\s*"
    r"(?P<value>-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*$",
    re.MULTILINE,
)
METRIC_VALUE_LINE_RE = re.compile(
    r"^(?P<key>[A-Za-z_][A-Za-z0-9_.]*):\s*"
    r"(?P<value>[+-]?(?:nan|inf|infinity|(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?))\s*$",
    re.IGNORECASE | re.MULTILINE,
)
CLASSIFICATION_RE = re.compile(
    r"^Classification Accuracy:\s*"
    r"(?P<accuracy>-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)"
    r"(?:\s*\((?P<correct>\d+)/(?:\s*)?(?P<total>\d+)\))?\s*$",
    re.MULTILINE,
)
DEFAULT_METRIC_GATES = (
    MetricGate("mean_l2", 1.5),
    MetricGate("l2_3s", 2.0),
)


@dataclass(frozen=True)
class TrainIteration:
    """Latest training iteration parsed from a ColaVLA log line."""

    iteration: int
    max_iteration: int
    fields: dict[str, float]
    source_path: str


def parse_train_iteration_line(line: str, *, source_path: str = "") -> TrainIteration | None:
    """Parse a single upstream mmdet iteration log line."""

    match = ITER_RE.search(line)
    if not match:
        return None
    fields = {
        item.group("key"): float(item.group("value"))
        for item in FLOAT_FIELD_RE.finditer(match.group("body"))
    }
    return TrainIteration(
        iteration=int(match.group("iter")),
        max_iteration=int(match.group("max_iter")),
        fields=fields,
        source_path=source_path,
    )


def collect_latest_train_iteration(run_dir: str | Path) -> TrainIteration | None:
    """Return the highest iteration found in logs under ``run_dir``."""

    latest: TrainIteration | None = None
    for path in sorted(Path(run_dir).rglob("*.log")):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            parsed = parse_train_iteration_line(line, source_path=str(path))
            if parsed is None:
                continue
            if latest is None or parsed.iteration > latest.iteration:
                latest = parsed
    return latest


def collect_latest_checkpoint(run_dir: str | Path) -> dict[str, Any] | None:
    """Return the highest ``iter_*.pth`` checkpoint under ``run_dir``."""

    checkpoints: list[tuple[int, Path]] = []
    for path in Path(run_dir).glob("iter_*.pth"):
        match = re.fullmatch(r"iter_(\d+)\.pth", path.name)
        if match:
            checkpoints.append((int(match.group(1)), path))
    if not checkpoints:
        return None
    iteration, path = max(checkpoints, key=lambda item: item[0])
    return {
        "iteration": iteration,
        "path": str(path),
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _numeric_payload(payload: Mapping[str, Any], *, excluded_keys: set[str]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in payload.items():
        if key in excluded_keys:
            continue
        parsed = _finite_float(value)
        if parsed is not None:
            metrics[key] = parsed
    return metrics


def _parse_auxiliary_metric_text(text: str) -> dict[str, float]:
    auxiliary = {
        item.group("key"): float(item.group("value"))
        for item in METRIC_LINE_RE.finditer(text)
        if item.group("key") not in COLAVLA_NUSCENES_RECIPE.metric_keys
    }
    classification = CLASSIFICATION_RE.search(text)
    if classification is not None:
        auxiliary["classification_accuracy"] = float(classification.group("accuracy"))
        if classification.group("correct") is not None and classification.group("total") is not None:
            auxiliary["classification_correct"] = float(classification.group("correct"))
            auxiliary["classification_total"] = float(classification.group("total"))
    return auxiliary


def _parse_metric_text_allowing_nonfinite(text: str) -> dict[str, float]:
    metrics_by_key = {
        item.group("key"): float(item.group("value"))
        for item in METRIC_VALUE_LINE_RE.finditer(text)
    }
    metrics: dict[str, float] = {}
    for key in COLAVLA_NUSCENES_RECIPE.metric_keys:
        if key not in metrics_by_key:
            raise ValueError(f"missing metric {key}")
        metrics[key] = metrics_by_key[key]
    return metrics


def _load_metric_text_payload(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    return {
        "source_path": str(path),
        "metrics": _parse_metric_text_allowing_nonfinite(text),
        "auxiliary_metrics": _parse_auxiliary_metric_text(text),
    }


def _checkpoint_iteration_from_metric_path(path: Path) -> int | None:
    match = METRIC_ITER_RE.search(path.name)
    if match is None:
        return None
    return int(match.group("iteration"))


def _metric_json_candidates(run_path: Path) -> list[Path]:
    """Return metric JSON files, preferring checkpoint-tagged summaries."""

    candidates = [
        path
        for path in run_path.glob("colavla_metric_summary*.json")
        if path.is_file()
    ]
    overfit_path = run_path / "colavla_overfit_metric_summary.json"
    if overfit_path.exists():
        candidates.append(overfit_path)
    return sorted(
        candidates,
        key=lambda path: (
            _checkpoint_iteration_from_metric_path(path) is not None,
            _checkpoint_iteration_from_metric_path(path) or -1,
            path.stat().st_mtime,
            path.name,
        ),
        reverse=True,
    )


def collect_metrics(run_dir: str | Path) -> dict[str, Any] | None:
    """Load ColaVLA metric JSON or parse the upstream planning eval text."""

    run_path = Path(run_dir)
    metric_text_payloads = [
        payload
        for path in (
            run_path / "colavla_planning_eval.txt",
            run_path / "colavla_overfit_planning_eval.txt",
        )
        if (payload := _load_metric_text_payload(path)) is not None
    ]
    text_auxiliary_metrics: dict[str, float] = {}
    text_source_paths: list[str] = []
    for payload in metric_text_payloads:
        text_auxiliary_metrics.update(payload["auxiliary_metrics"])
        text_source_paths.append(payload["source_path"])

    for path in _metric_json_candidates(run_path):
        payload = _load_json(path)
        if payload is not None:
            metrics = {key: float(payload[key]) for key in COLAVLA_NUSCENES_RECIPE.metric_keys if key in payload}
            auxiliary_metrics = {
                **_numeric_payload(
                    payload,
                    excluded_keys={
                        *COLAVLA_NUSCENES_RECIPE.metric_keys,
                        "max_mean_l2_gate",
                        "max_l2_3s_gate",
                        "metric_gate_passed",
                    },
                ),
                **text_auxiliary_metrics,
            }
            return {
                "source_path": str(path),
                "text_source_paths": text_source_paths,
                "checkpoint_iteration": _checkpoint_iteration_from_metric_path(path),
                "metrics": metrics,
                "auxiliary_metrics": auxiliary_metrics,
                "gate": evaluate_metric_gate(metrics),
                "raw": payload,
            }

    for payload in metric_text_payloads:
        metrics = payload["metrics"]
        if metrics:
            return {
                "source_path": payload["source_path"],
                "text_source_paths": [payload["source_path"]],
                "metrics": metrics,
                "auxiliary_metrics": payload["auxiliary_metrics"],
                "gate": evaluate_metric_gate(metrics),
                "raw": {},
            }
    return None


def evaluate_metric_gate(metrics: Mapping[str, float]) -> dict[str, Any]:
    """Evaluate finite L2 gates used before allowing longer ColaVLA training."""

    per_metric = {gate.metric: gate.evaluate(metrics) for gate in DEFAULT_METRIC_GATES}
    finite = {
        key: math.isfinite(float(value))
        for key, value in metrics.items()
        if key in COLAVLA_NUSCENES_RECIPE.metric_keys
    }
    return {
        "passed": all(per_metric.values()) and all(finite.values()),
        "per_metric": per_metric,
        "finite": finite,
        "limits": {gate.metric: gate.max_value for gate in DEFAULT_METRIC_GATES},
    }


def collect_source_manifest(run_dir: str | Path, *, code_root: str | Path | None = None) -> dict[str, Any] | None:
    """Collect the source-sync manifest when available."""

    candidates = []
    if code_root is not None:
        candidates.append(Path(code_root) / "starvla_upstream_source_manifest.json")
    candidates.append(Path(run_dir) / "starvla_upstream_source_manifest.json")
    for path in candidates:
        payload = _load_json(path)
        if payload is None:
            continue
        return {
            "path": str(path),
            "algorithm": payload.get("algorithm", ""),
            "upstream_root": payload.get("upstream_root", ""),
            "source_remote": payload.get("source_remote", ""),
            "source_revision": payload.get("source_revision", ""),
            "files_copied": payload.get("files_copied", 0),
            "missing_required_paths": payload.get("missing_required_paths", []),
            "private_path_violations": payload.get("private_path_violations", []),
        }
    return None


def collect_colavla_evidence(
    *,
    run_dir: str | Path,
    code_root: str | Path | None = None,
    run_id: str = "",
) -> dict[str, Any]:
    """Collect a compact evidence summary for one ColaVLA run."""

    latest_iteration = collect_latest_train_iteration(run_dir)
    checkpoint = collect_latest_checkpoint(run_dir)
    metrics = collect_metrics(run_dir)
    source_manifest = collect_source_manifest(run_dir, code_root=code_root)
    return {
        "algorithm": "colavla",
        "run_id": run_id or Path(run_dir).name,
        "run_dir": str(Path(run_dir)),
        "latest_iteration": None
        if latest_iteration is None
        else {
            "iteration": latest_iteration.iteration,
            "max_iteration": latest_iteration.max_iteration,
            "fields": latest_iteration.fields,
            "source_path": latest_iteration.source_path,
        },
        "latest_checkpoint": checkpoint,
        "metrics": metrics,
        "source_manifest": source_manifest,
        "claim_boundary": (
            "Finite training logs, checkpoints, and diagnostic metrics are evidence only. "
            "Do not claim paper alignment until a StarVLA-trained checkpoint passes the "
            "same upstream ColaVLA L2 evaluation protocol."
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--code-root")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--output-json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = collect_colavla_evidence(
        run_dir=args.run_dir,
        code_root=args.code_root,
        run_id=args.run_id,
    )
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
