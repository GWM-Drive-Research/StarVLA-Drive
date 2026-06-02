"""Unified autonomous-driving evaluation board.

This module normalizes dataset-specific smoke or official metrics into one
StarVLA-native table. It deliberately keeps official benchmark claims separate
from fixture/debug gates through `metric_scope` and `claim_level`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from starVLA.eval.bench2drive_eval import validate_bench2drive_manifest_actions
from starVLA.eval.navsim_eval import evaluate_navsim_manifest
from starVLA.eval.nuscenes_open_loop import evaluate_nuscenes_open_loop
from starVLA.eval.official_benchmark_gates import (
    OfficialBenchmarkGate,
    build_official_benchmark_gates,
)
from starVLA.eval.waymo_e2e_export import (
    export_waymo_e2e_predictions,
    validate_waymo_e2e_prediction_jsonl,
)
from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, SMOKE_OR_COMPATIBILITY

DEFAULT_NAVSIM_MANIFEST = "examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_NUSCENES_MANIFEST = "examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_WAYMO_E2E_MANIFEST = "examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_BENCH2DRIVE_MANIFEST = "examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl"

_BENCHMARK_ORDER = {
    "navsim": 0,
    "nuscenes": 1,
    "waymo_e2e": 2,
    "bench2drive": 3,
}

_NUSCENES_CONFIG_FRAMEWORKS = {
    "opendrive_vla_compat": ("OpenDriveVLA compatibility", "OpenDriveVLACompat"),
    "fsdrive_compat": ("FSDrive compatibility", "FSDriveCompat"),
    "colavla_compat": ("ColaVLA compatibility", "ColaVLACompat"),
}

_OFFICIAL_GATE_FRAMEWORKS = {
    "navsim": ("Official NAVSIM gate", "DrivingPDMPlanner"),
    "nuscenes": ("Open-loop debug gate", "QwenDrivingTrajectory"),
    "waymo_e2e": ("Official Waymo RFS gate", "DiffusionLTFPlanner"),
    "bench2drive": ("Official Bench2Drive gate", "UniDriveVLACompat"),
}


@dataclass(frozen=True)
class UnifiedEvalRecord:
    """One normalized row in the cross-dataset autonomous-driving eval board."""

    dataset: str
    benchmark: str
    algorithm: str
    framework: str
    metric_scope: str
    claim_level: str
    status: str
    records: int
    primary_metric_name: str
    primary_metric: float | None
    higher_is_better: bool
    metrics: Mapping[str, Any]
    artifact_path: str = ""
    notes: Sequence[str] = ()

    def __post_init__(self) -> None:
        if not self.dataset.strip():
            raise ValueError("dataset must be non-empty")
        if not self.benchmark.strip():
            raise ValueError("benchmark must be non-empty")
        if not self.framework.strip():
            raise ValueError("framework must be non-empty")
        if self.records < 0:
            raise ValueError("records must be non-negative")
        object.__setattr__(self, "metrics", dict(self.metrics))
        object.__setattr__(self, "notes", tuple(str(note) for note in self.notes))

    @property
    def direction(self) -> str:
        return "higher" if self.higher_is_better else "lower"

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "benchmark": self.benchmark,
            "algorithm": self.algorithm,
            "framework": self.framework,
            "metric_scope": self.metric_scope,
            "claim_level": self.claim_level,
            "status": self.status,
            "records": self.records,
            "primary_metric_name": self.primary_metric_name,
            "primary_metric": self.primary_metric,
            "direction": self.direction,
            "higher_is_better": self.higher_is_better,
            "metrics": dict(self.metrics),
            "artifact_path": self.artifact_path,
            "notes": list(self.notes),
        }


def record_from_navsim_metrics(
    metrics: Mapping[str, Any],
    *,
    artifact_path: str | Path = "",
) -> UnifiedEvalRecord:
    """Normalize NAVSIM fixture or official metrics."""

    metric_scope = str(metrics.get("metric_scope", "unknown"))
    is_official_navsim = (
        metric_scope == "official_navsim"
        and str(metrics.get("claim_scope", "")).lower() == "official"
        and (metrics.get("pdms") is not None or metrics.get("epdms") is not None)
    )
    if metrics.get("pdms") is not None:
        primary_name = "pdms"
        primary_metric = _optional_float(metrics.get("pdms"))
        higher_is_better = True
    elif metrics.get("epdms") is not None:
        primary_name = "epdms"
        primary_metric = _optional_float(metrics.get("epdms"))
        higher_is_better = True
    elif metrics.get("score_mean") is not None:
        primary_name = "score_mean"
        primary_metric = _optional_float(metrics.get("score_mean"))
        higher_is_better = True
    else:
        primary_name = "fde"
        primary_metric = _optional_float(metrics.get("fde"))
        higher_is_better = False

    return UnifiedEvalRecord(
        dataset="NAVSIM/OpenScene",
        benchmark=str(metrics.get("benchmark", "navsim")),
        algorithm="PDM-style baseline",
        framework="DrivingPDMPlanner",
        metric_scope=metric_scope,
        claim_level=OFFICIAL_REPRODUCTION if is_official_navsim else SMOKE_OR_COMPATIBILITY,
        status=_status_from_records(metrics),
        records=_records(metrics),
        primary_metric_name=primary_name,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        metrics=metrics,
        artifact_path=str(artifact_path),
        notes=("PDMS/EPDMS are official only when metric_scope is official_navsim.",),
    )


def record_from_nuscenes_metrics(
    metrics: Mapping[str, Any],
    *,
    artifact_path: str | Path = "",
) -> UnifiedEvalRecord:
    """Normalize nuScenes open-loop debug metrics."""

    return UnifiedEvalRecord(
        dataset="nuScenes mini",
        benchmark=str(metrics.get("benchmark", "nuscenes")),
        algorithm="Direct VLA",
        framework="QwenDrivingTrajectory",
        metric_scope=str(metrics.get("metric_scope", "unknown")),
        claim_level=SMOKE_OR_COMPATIBILITY,
        status=_status_from_records(metrics),
        records=_records(metrics),
        primary_metric_name="fde",
        primary_metric=_optional_float(metrics.get("fde")),
        higher_is_better=False,
        metrics=metrics,
        artifact_path=str(artifact_path),
        notes=("Open-loop debug smoke; not a nuScenes planning leaderboard claim.",),
    )


def record_from_nuscenes_planning_metrics(
    metrics: Mapping[str, Any],
    *,
    artifact_path: str | Path = "",
) -> UnifiedEvalRecord:
    """Normalize full nuScenes StarVLA planning L2 metrics."""

    algorithm, framework = _nuscenes_algorithm_and_framework(metrics)
    return UnifiedEvalRecord(
        dataset=str(metrics.get("dataset", "nuScenes full trainval")),
        benchmark=str(metrics.get("benchmark", "nuscenes")),
        algorithm=algorithm,
        framework=framework,
        metric_scope=str(metrics.get("metric_scope", "starvla_open_loop_model")),
        claim_level=SMOKE_OR_COMPATIBILITY,
        status=_status_from_records(metrics),
        records=_records(metrics),
        primary_metric_name="l2_avg",
        primary_metric=_optional_float(metrics.get("l2_avg")),
        higher_is_better=False,
        metrics=metrics,
        artifact_path=str(artifact_path),
        notes=(
            "StarVLA open-loop L2@1s/2s/3s/Avg; not an official nuScenes collision leaderboard claim.",
        ),
    )


def pending_nuscenes_planning_record(
    *,
    framework: str,
    run_id: str,
    artifact_path: str | Path,
    algorithm: str = "nuScenes full training",
) -> UnifiedEvalRecord:
    """Return a pending full-run row when the metrics artifact is not ready yet."""

    return UnifiedEvalRecord(
        dataset="nuScenes full trainval",
        benchmark="nuscenes",
        algorithm=algorithm,
        framework=framework,
        metric_scope="starvla_open_loop_model",
        claim_level=SMOKE_OR_COMPATIBILITY,
        status="pending",
        records=0,
        primary_metric_name="l2_avg",
        primary_metric=None,
        higher_is_better=False,
        metrics={
            "benchmark": "nuscenes",
            "dataset": "nuScenes full trainval",
            "metric_scope": "starvla_open_loop_model",
            "claim_scope": "model_eval_not_official_leaderboard",
            "run_id": run_id,
            "artifact_missing": True,
        },
        artifact_path=str(artifact_path),
        notes=("Metrics artifact is pending; keep training/eval monitoring active.",),
    )


def record_from_waymo_export_validation(
    validation: Mapping[str, Any],
    *,
    artifact_path: str | Path = "",
) -> UnifiedEvalRecord:
    """Normalize Waymo E2E SDK-free export validation."""

    ok = bool(validation.get("ok"))
    metrics = {
        "benchmark": "waymo_e2e",
        "metric_scope": "fixture_export_schema",
        **dict(validation),
    }
    return UnifiedEvalRecord(
        dataset="Waymo E2E/WOD-E2E",
        benchmark="waymo_e2e",
        algorithm="Diffusion planner",
        framework="DiffusionLTFPlanner",
        metric_scope="fixture_export_schema",
        claim_level=SMOKE_OR_COMPATIBILITY,
        status="pass" if ok else "fail",
        records=_records(validation),
        primary_metric_name="export_valid",
        primary_metric=1.0 if ok else 0.0,
        higher_is_better=True,
        metrics=metrics,
        artifact_path=str(artifact_path),
        notes=("Waymo RFS requires official challenge scoring; this row validates export shape only.",),
    )


def record_from_bench2drive_validation(
    validation: Mapping[str, Any],
    *,
    artifact_path: str | Path = "",
) -> UnifiedEvalRecord:
    """Normalize Bench2Drive route/action schema validation."""

    ok = bool(validation.get("ok"))
    return UnifiedEvalRecord(
        dataset="Bench2Drive",
        benchmark=str(validation.get("benchmark", "bench2drive")),
        algorithm="UniDriveVLA compatibility",
        framework="UniDriveVLACompat",
        metric_scope=str(validation.get("metric_scope", "fixture_action_schema")),
        claim_level=SMOKE_OR_COMPATIBILITY,
        status="pass" if ok else "fail",
        records=_records(validation),
        primary_metric_name="schema_valid",
        primary_metric=1.0 if ok else 0.0,
        higher_is_better=True,
        metrics=validation,
        artifact_path=str(artifact_path),
        notes=("Closed-loop CARLA score requires Bench2Drive runtime; this row validates route/action schema.",),
    )


def record_from_official_benchmark_gate(
    gate: OfficialBenchmarkGate,
) -> UnifiedEvalRecord:
    """Normalize an official benchmark readiness gate into a leaderboard row."""

    algorithm, framework = _OFFICIAL_GATE_FRAMEWORKS.get(
        gate.benchmark,
        ("Official benchmark gate", "OfficialBenchmarkGate"),
    )
    artifact_path = next(iter(gate.artifact_paths.values()), "")
    if gate.official_claim_ready:
        status = "pass"
    elif gate.status == "official_artifact_invalid":
        status = "fail"
    else:
        status = "pending"
    return UnifiedEvalRecord(
        dataset=gate.dataset,
        benchmark=gate.benchmark,
        algorithm=algorithm,
        framework=framework,
        metric_scope=gate.metric_scope,
        claim_level=gate.claim_level,
        status=status,
        records=gate.records,
        primary_metric_name=gate.primary_metric_name,
        primary_metric=gate.primary_metric,
        higher_is_better=gate.higher_is_better,
        metrics=gate.to_dict(),
        artifact_path=artifact_path,
        notes=(
            *gate.notes,
            "This row is an official metric claim only when status=pass and claim_level=official_reproduction.",
        ),
    )


def build_unified_eval_board(records: Sequence[UnifiedEvalRecord]) -> list[dict[str, Any]]:
    """Return deterministic JSON-serializable leaderboard rows."""

    return [record.to_dict() for record in _sort_records(records)]


def write_unified_eval_board(
    records: Sequence[UnifiedEvalRecord],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Write normalized eval rows to JSON and/or Markdown."""

    board = build_unified_eval_board(records)
    if output_json is not None:
        _write_json(Path(output_json), board)
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_board(board) + "\n", encoding="utf-8")
    return board


def render_markdown_board(board: Sequence[Mapping[str, Any]]) -> str:
    rows = [
        "| Dataset | Benchmark | Framework | Metric Scope | Claim Level | Primary Metric | Records | Status |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for row in board:
        metric = _format_primary_metric(row)
        rows.append(
            "| "
            f"{_escape_markdown(row['dataset'])} | "
            f"`{_escape_markdown(row['benchmark'])}` | "
            f"`{_escape_markdown(row['framework'])}` | "
            f"`{_escape_markdown(row['metric_scope'])}` | "
            f"{_escape_markdown(row['claim_level'])} | "
            f"{metric} | "
            f"{int(row['records'])} | "
            f"{_escape_markdown(row['status'])} |"
        )
    return "\n".join(rows)


def collect_fixture_smoke_eval_board(
    output_dir: str | Path,
    *,
    navsim_manifest: str | Path = DEFAULT_NAVSIM_MANIFEST,
    nuscenes_manifest: str | Path = DEFAULT_NUSCENES_MANIFEST,
    waymo_e2e_manifest: str | Path = DEFAULT_WAYMO_E2E_MANIFEST,
    bench2drive_manifest: str | Path = DEFAULT_BENCH2DRIVE_MANIFEST,
) -> tuple[UnifiedEvalRecord, ...]:
    """Run all current public fixture eval smokes and return normalized rows."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    navsim_artifact = output / "navsim_metrics.json"
    navsim_metrics = evaluate_navsim_manifest(navsim_manifest, output_path=navsim_artifact)

    nuscenes_artifact = output / "nuscenes_open_loop_metrics.json"
    nuscenes_metrics = evaluate_nuscenes_open_loop(nuscenes_manifest)
    _write_json(nuscenes_artifact, nuscenes_metrics)

    waymo_artifact = output / "waymo_e2e_predictions.jsonl"
    export_waymo_e2e_predictions(waymo_e2e_manifest, waymo_artifact)
    waymo_validation = validate_waymo_e2e_prediction_jsonl(waymo_artifact)
    _write_json(output / "waymo_e2e_export_validation.json", waymo_validation)

    bench2drive_artifact = output / "bench2drive_action_schema.json"
    bench2drive_validation = validate_bench2drive_manifest_actions(bench2drive_manifest)
    _write_json(bench2drive_artifact, bench2drive_validation)

    return _sort_records(
        (
            record_from_navsim_metrics(navsim_metrics, artifact_path=navsim_artifact),
            record_from_nuscenes_metrics(nuscenes_metrics, artifact_path=nuscenes_artifact),
            record_from_waymo_export_validation(waymo_validation, artifact_path=waymo_artifact),
            record_from_bench2drive_validation(bench2drive_validation, artifact_path=bench2drive_artifact),
        )
    )


def collect_official_benchmark_eval_board(
    *,
    navsim_metrics_path: str | Path | None = None,
    waymo_rfs_path: str | Path | None = None,
    waymo_submission_path: str | Path | None = None,
    bench2drive_score_path: str | Path | None = None,
    bench2drive_control_path: str | Path | None = None,
) -> tuple[UnifiedEvalRecord, ...]:
    """Return official metric/pending rows with the same leaderboard schema."""

    gates = build_official_benchmark_gates(
        navsim_metrics_path=navsim_metrics_path,
        waymo_rfs_path=waymo_rfs_path,
        waymo_submission_path=waymo_submission_path,
        bench2drive_score_path=bench2drive_score_path,
        bench2drive_control_path=bench2drive_control_path,
    )
    return _sort_records(tuple(record_from_official_benchmark_gate(gate) for gate in gates))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run StarVLA autonomous-driving fixture eval smokes.")
    parser.add_argument("--output-dir", default="outputs/unified_eval_smoke")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    parser.add_argument("--navsim-manifest", default=DEFAULT_NAVSIM_MANIFEST)
    parser.add_argument("--nuscenes-manifest", default=DEFAULT_NUSCENES_MANIFEST)
    parser.add_argument("--waymo-e2e-manifest", default=DEFAULT_WAYMO_E2E_MANIFEST)
    parser.add_argument("--bench2drive-manifest", default=DEFAULT_BENCH2DRIVE_MANIFEST)
    parser.add_argument("--include-official-gates", action="store_true")
    parser.add_argument("--navsim-score-artifact", default=None)
    parser.add_argument("--nuscenes-planning-artifact", action="append", default=[])
    parser.add_argument("--navsim-metrics", default=None)
    parser.add_argument("--waymo-rfs", default=None)
    parser.add_argument("--waymo-submission", default=None)
    parser.add_argument("--bench2drive-score", default=None)
    parser.add_argument("--bench2drive-control-export", default=None)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    records = list(
        collect_fixture_smoke_eval_board(
            output_dir,
            navsim_manifest=args.navsim_manifest,
            nuscenes_manifest=args.nuscenes_manifest,
            waymo_e2e_manifest=args.waymo_e2e_manifest,
            bench2drive_manifest=args.bench2drive_manifest,
        )
    )
    if args.navsim_score_artifact:
        navsim_score_path = Path(args.navsim_score_artifact)
        records.append(
            record_from_navsim_metrics(
                _read_json(navsim_score_path),
                artifact_path=navsim_score_path,
            )
        )
    for artifact in args.nuscenes_planning_artifact:
        nuscenes_path = Path(artifact)
        records.append(
            record_from_nuscenes_planning_metrics(
                _read_json(nuscenes_path),
                artifact_path=nuscenes_path,
            )
        )
    if args.include_official_gates:
        records.extend(
            collect_official_benchmark_eval_board(
                navsim_metrics_path=args.navsim_metrics,
                waymo_rfs_path=args.waymo_rfs,
                waymo_submission_path=args.waymo_submission,
                bench2drive_score_path=args.bench2drive_score,
                bench2drive_control_path=args.bench2drive_control_export,
            )
        )
    output_json = Path(args.output_json) if args.output_json else output_dir / "leaderboard.json"
    output_md = Path(args.output_md) if args.output_md else output_dir / "leaderboard.md"
    board = write_unified_eval_board(records, output_json=output_json, output_md=output_md)
    print(
        json.dumps(
            {
                "records": len(board),
                "output_json": str(output_json),
                "output_md": str(output_md),
                "pending": sum(1 for row in board if row["status"] == "pending"),
                "status": "fail" if any(row["status"] == "fail" for row in board) else "pass",
            },
            sort_keys=True,
        )
    )
    return 0


def _sort_records(records: Sequence[UnifiedEvalRecord]) -> tuple[UnifiedEvalRecord, ...]:
    return tuple(sorted(records, key=lambda record: (_BENCHMARK_ORDER.get(record.benchmark, 99), record.framework)))


def _nuscenes_algorithm_and_framework(metrics: Mapping[str, Any]) -> tuple[str, str]:
    raw_framework = str(metrics.get("framework", "")).strip()
    if raw_framework:
        return _algorithm_for_framework(raw_framework), raw_framework
    config_yaml = str(metrics.get("config_yaml", "")).lower()
    for config_key, values in _NUSCENES_CONFIG_FRAMEWORKS.items():
        if config_key in config_yaml:
            return values
    return "Direct VLA", "QwenDrivingTrajectory"


def _algorithm_for_framework(framework: str) -> str:
    for algorithm, candidate in _NUSCENES_CONFIG_FRAMEWORKS.values():
        if framework == candidate:
            return algorithm
    return "Direct VLA"


def _status_from_records(metrics: Mapping[str, Any]) -> str:
    if "ok" in metrics:
        return "pass" if metrics.get("ok") else "fail"
    l2_gate = metrics.get("l2_gate")
    if isinstance(l2_gate, Mapping) and "passed" in l2_gate:
        return "pass" if bool(l2_gate.get("passed")) else "fail"
    return "pass" if _records(metrics) > 0 else "fail"


def _records(metrics: Mapping[str, Any]) -> int:
    return int(metrics.get("records", 0) or 0)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def _format_primary_metric(row: Mapping[str, Any]) -> str:
    value = row.get("primary_metric")
    if value is None:
        rendered = "n/a"
    else:
        rendered = f"{float(value):.6g}"
    return f"`{_escape_markdown(row['primary_metric_name'])}`={rendered} ({_escape_markdown(row['direction'])})"


def _escape_markdown(value: Any) -> str:
    return str(value).replace("|", "\\|")


if __name__ == "__main__":
    raise SystemExit(main())
