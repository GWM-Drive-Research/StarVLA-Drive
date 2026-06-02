"""Official benchmark readiness gates for StarVLA-Drive.

The unified leaderboard can compare fixture/debug rows and official benchmark
rows with the same schema, but SOTA claims need an extra guard: a row is
official only when the benchmark-specific metric artifact exists and contains
the expected metric fields. This module keeps that guard deterministic and
SDK-free.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from starVLA.eval.bench2drive_eval import validate_bench2drive_control_jsonl
from starVLA.eval.bench2drive_score_artifact import (
    BENCH2DRIVE_MIN_OFFICIAL_ROUTES,
)
from starVLA.eval.bench2drive_score_artifact import (
    FORMAT_VERSION as BENCH2DRIVE_SCORE_FORMAT,
)
from starVLA.eval.navsim_score_artifact import NAVSIM_MIN_OFFICIAL_VALID_RECORDS
from starVLA.eval.waymo_e2e_export import (
    validate_waymo_e2e_prediction_jsonl,
    validate_waymo_e2e_submission_json,
)
from starVLA.eval.waymo_rfs_artifact import FORMAT_VERSION as WAYMO_RFS_FORMAT
from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, SMOKE_OR_COMPATIBILITY

FORMAT_VERSION = "starvla_official_benchmark_gates_v1"


@dataclass(frozen=True)
class OfficialBenchmarkGate:
    """One official benchmark claim gate."""

    dataset: str
    benchmark: str
    metric_scope: str
    claim_level: str
    status: str
    official_claim_ready: bool
    primary_metric_name: str
    primary_metric: float | None
    higher_is_better: bool
    records: int
    required_artifacts: Sequence[str]
    artifact_paths: Mapping[str, str]
    metrics: Mapping[str, Any]
    issues: Sequence[str] = ()
    notes: Sequence[str] = ()

    def __post_init__(self) -> None:
        if not self.dataset.strip():
            raise ValueError("dataset must be non-empty")
        if not self.benchmark.strip():
            raise ValueError("benchmark must be non-empty")
        if not self.metric_scope.strip():
            raise ValueError("metric_scope must be non-empty")
        if self.records < 0:
            raise ValueError("records must be non-negative")
        if self.official_claim_ready and self.claim_level != OFFICIAL_REPRODUCTION:
            raise ValueError("official gates must use official_reproduction claim_level")
        if self.official_claim_ready and self.primary_metric is None:
            raise ValueError("official gates require a primary metric")
        object.__setattr__(self, "required_artifacts", tuple(str(item) for item in self.required_artifacts))
        object.__setattr__(self, "artifact_paths", dict(self.artifact_paths))
        object.__setattr__(self, "metrics", dict(self.metrics))
        object.__setattr__(self, "issues", tuple(str(issue) for issue in self.issues))
        object.__setattr__(self, "notes", tuple(str(note) for note in self.notes))

    @property
    def direction(self) -> str:
        return "higher" if self.higher_is_better else "lower"

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "benchmark": self.benchmark,
            "metric_scope": self.metric_scope,
            "claim_level": self.claim_level,
            "status": self.status,
            "official_claim_ready": self.official_claim_ready,
            "primary_metric_name": self.primary_metric_name,
            "primary_metric": self.primary_metric,
            "higher_is_better": self.higher_is_better,
            "direction": self.direction,
            "records": self.records,
            "required_artifacts": list(self.required_artifacts),
            "artifact_paths": dict(self.artifact_paths),
            "metrics": dict(self.metrics),
            "issues": list(self.issues),
            "notes": list(self.notes),
        }


def build_official_benchmark_gates(
    *,
    navsim_metrics_path: str | Path | None = None,
    waymo_rfs_path: str | Path | None = None,
    waymo_submission_path: str | Path | None = None,
    bench2drive_score_path: str | Path | None = None,
    bench2drive_control_path: str | Path | None = None,
) -> tuple[OfficialBenchmarkGate, ...]:
    """Build deterministic official benchmark gates from optional artifacts."""

    return (
        _navsim_gate(navsim_metrics_path),
        _waymo_gate(waymo_rfs_path=waymo_rfs_path, waymo_submission_path=waymo_submission_path),
        _bench2drive_gate(bench2drive_score_path, bench2drive_control_path=bench2drive_control_path),
        _nuscenes_debug_gate(),
    )


def gates_payload(gates: Sequence[OfficialBenchmarkGate]) -> dict[str, Any]:
    """Return a JSON-serializable official benchmark gate report."""

    rows = [gate.to_dict() for gate in gates]
    return {
        "format": FORMAT_VERSION,
        "summary": {
            "total": len(rows),
            "official_ready": sum(1 for gate in gates if gate.official_claim_ready),
            "official_pending": sum(1 for gate in gates if not gate.official_claim_ready),
            "invalid_artifacts": sum(1 for gate in gates if gate.status == "official_artifact_invalid"),
        },
        "gates": rows,
    }


def render_markdown_gates(gates: Sequence[OfficialBenchmarkGate]) -> str:
    """Render official benchmark gates as a compact Markdown table."""

    rows = [
        "| Dataset | Benchmark | Official Ready | Status | Metric Scope | Primary Metric | Required Artifact | Issues |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for gate in gates:
        metric = _format_metric(gate.primary_metric_name, gate.primary_metric)
        required = "<br>".join(_escape_markdown(item) for item in gate.required_artifacts)
        issues = "<br>".join(_escape_markdown(issue) for issue in gate.issues) if gate.issues else "none"
        rows.append(
            "| "
            f"{_escape_markdown(gate.dataset)} | "
            f"`{_escape_markdown(gate.benchmark)}` | "
            f"{'yes' if gate.official_claim_ready else 'no'} | "
            f"`{_escape_markdown(gate.status)}` | "
            f"`{_escape_markdown(gate.metric_scope)}` | "
            f"{metric} | "
            f"{required} | "
            f"{issues} |"
        )
    return "\n".join(rows)


def write_official_benchmark_gates(
    gates: Sequence[OfficialBenchmarkGate],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> dict[str, Any]:
    """Write official gate JSON and/or Markdown artifacts."""

    payload = gates_payload(gates)
    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_gates(gates) + "\n", encoding="utf-8")
    return payload


def _navsim_gate(path: str | Path | None) -> OfficialBenchmarkGate:
    required = ("NAVSIM PDMS/EPDMS metrics JSON",)
    artifact = _load_json_artifact(path)
    if artifact.metrics is not None:
        if _artifact_marked_smoke(artifact.metrics):
            return _pending_gate(
                dataset="NAVSIM/OpenScene",
                benchmark="navsim",
                metric_scope="official_navsim",
                primary_metric_name="pdms",
                required_artifacts=required,
                artifact_paths=_artifact_paths(navsim_metrics=path),
                metrics=artifact.metrics,
                status="official_artifact_invalid",
                issues=(*artifact.issues, "artifact is marked as NAVSIM smoke/capped scoring"),
                notes=("Capped NAVSIM scorer smoke can be compared, but it is not a PDMS/EPDMS claim.",),
            )
        valid_records = int(
            artifact.metrics.get(
                "valid_scenario_records",
                artifact.metrics.get("valid_records", artifact.metrics.get("records", 0)),
            )
            or 0
        )
        if valid_records < NAVSIM_MIN_OFFICIAL_VALID_RECORDS:
            return _pending_gate(
                dataset="NAVSIM/OpenScene",
                benchmark="navsim",
                metric_scope="official_navsim",
                primary_metric_name="pdms",
                required_artifacts=required,
                artifact_paths=_artifact_paths(navsim_metrics=path),
                metrics=artifact.metrics,
                status="official_artifact_invalid",
                issues=(
                    *artifact.issues,
                    "NAVSIM official artifact has too few valid rows: "
                    f"{valid_records} < {NAVSIM_MIN_OFFICIAL_VALID_RECORDS}",
                ),
                notes=("Use a full benchmark split score CSV before promoting NAVSIM official claims.",),
            )
        metric_name, metric_value = _first_metric(artifact.metrics, ("pdms", "epdms"))
        if metric_value is not None:
            return OfficialBenchmarkGate(
                dataset="NAVSIM/OpenScene",
                benchmark="navsim",
                metric_scope="official_navsim",
                claim_level=OFFICIAL_REPRODUCTION,
                status="official_metric_ready",
                official_claim_ready=True,
                primary_metric_name=metric_name,
                primary_metric=metric_value,
                higher_is_better=True,
                records=_records(artifact.metrics),
                required_artifacts=required,
                artifact_paths=_artifact_paths(navsim_metrics=path),
                metrics=artifact.metrics,
                issues=artifact.issues,
                notes=("PDMS/EPDMS row is official only for the dataset split encoded in the artifact.",),
            )
        return _pending_gate(
            dataset="NAVSIM/OpenScene",
            benchmark="navsim",
            metric_scope="official_navsim",
            primary_metric_name="pdms",
            required_artifacts=required,
            artifact_paths=_artifact_paths(navsim_metrics=path),
            metrics=artifact.metrics,
            status="official_artifact_invalid",
            issues=(*artifact.issues, "missing one of expected metrics: pdms, epdms"),
            notes=("Do not claim NAVSIM PDMS/EPDMS until this artifact is valid.",),
        )
    return _pending_gate(
        dataset="NAVSIM/OpenScene",
        benchmark="navsim",
        metric_scope="official_navsim",
        primary_metric_name="pdms",
        required_artifacts=required,
        artifact_paths=_artifact_paths(navsim_metrics=path),
        metrics={},
        status="official_artifact_missing",
        issues=artifact.issues,
        notes=("Fixture FDE is not a NAVSIM PDMS/EPDMS claim.",),
    )


def _artifact_marked_smoke(metrics: Mapping[str, Any]) -> bool:
    return (
        str(metrics.get("claim_scope", "")).lower() == "smoke"
        or str(metrics.get("metric_scope", "")).lower().endswith("_smoke")
        or metrics.get("max_scenes") is not None
    )


def _waymo_gate(
    *,
    waymo_rfs_path: str | Path | None,
    waymo_submission_path: str | Path | None,
) -> OfficialBenchmarkGate:
    required = (
        "official Waymo RFS score JSON",
        "Waymo E2ED submission artifact accepted by official challenge tooling",
    )
    artifact = _load_json_artifact(waymo_rfs_path)
    submission = _waymo_submission_artifact(waymo_submission_path)
    submission_exists = submission["exists"]
    submission_ready = submission["ready"]
    artifact_paths = _artifact_paths(
        waymo_rfs=waymo_rfs_path,
        waymo_submission=waymo_submission_path,
    )

    if artifact.metrics is not None:
        _metric_name, metric_value = _first_metric(artifact.metrics, ("rfs", "RFS", "realism_factor_score"))
        if metric_value is not None:
            if _waymo_artifact_marked_smoke(artifact.metrics):
                return _pending_gate(
                    dataset="Waymo E2E/WOD-E2E",
                    benchmark="waymo_e2e",
                    metric_scope="official_waymo_rfs",
                    primary_metric_name="rfs",
                    required_artifacts=required,
                    artifact_paths=artifact_paths,
                    metrics=artifact.metrics,
                    status="official_artifact_invalid",
                    issues=(*artifact.issues, "artifact is marked as Waymo RFS smoke/capped scoring"),
                    notes=("Waymo export or capped RFS smoke can be compared, but it is not an official claim.",),
                )
            contract_issues = _waymo_contract_issues(artifact.metrics)
            if contract_issues:
                return _pending_gate(
                    dataset="Waymo E2E/WOD-E2E",
                    benchmark="waymo_e2e",
                    metric_scope="official_waymo_rfs",
                    primary_metric_name="rfs",
                    required_artifacts=required,
                    artifact_paths=artifact_paths,
                    metrics=artifact.metrics,
                    status="official_artifact_invalid",
                    issues=(*artifact.issues, *contract_issues),
                    notes=("Normalize official Waymo scorer output with starVLA.eval.waymo_rfs_artifact first.",),
                )
            if not submission_exists:
                return _pending_gate(
                    dataset="Waymo E2E/WOD-E2E",
                    benchmark="waymo_e2e",
                    metric_scope="official_waymo_rfs",
                    primary_metric_name="rfs",
                    required_artifacts=required,
                    artifact_paths=artifact_paths,
                    metrics=artifact.metrics,
                    status="submission_artifact_missing",
                    issues=(
                        *artifact.issues,
                        "Waymo RFS artifact is present but submission artifact is missing",
                    ),
                    notes=("Waymo RFS claims require both official score output and the submitted artifact.",),
                )
            if not submission_ready:
                return _pending_gate(
                    dataset="Waymo E2E/WOD-E2E",
                    benchmark="waymo_e2e",
                    metric_scope="official_waymo_rfs",
                    primary_metric_name="rfs",
                    required_artifacts=required,
                    artifact_paths=artifact_paths,
                    metrics=artifact.metrics,
                    status="submission_artifact_invalid",
                    issues=(*artifact.issues, *submission["issues"]),
                    notes=("Validate the Waymo submission artifact before any RFS claim.",),
                )
            return OfficialBenchmarkGate(
                dataset="Waymo E2E/WOD-E2E",
                benchmark="waymo_e2e",
                metric_scope="official_waymo_rfs",
                claim_level=OFFICIAL_REPRODUCTION,
                status="official_metric_ready",
                official_claim_ready=True,
                primary_metric_name="rfs",
                primary_metric=metric_value,
                higher_is_better=True,
                records=_records(artifact.metrics),
                required_artifacts=required,
                artifact_paths=artifact_paths,
                metrics=artifact.metrics,
                issues=artifact.issues,
                notes=("RFS must come from official Waymo challenge tooling.",),
            )
        return _pending_gate(
            dataset="Waymo E2E/WOD-E2E",
            benchmark="waymo_e2e",
            metric_scope="official_waymo_rfs",
            primary_metric_name="rfs",
            required_artifacts=required,
            artifact_paths=artifact_paths,
            metrics=artifact.metrics,
            status="official_artifact_invalid",
            issues=(*artifact.issues, "missing one of expected metrics: rfs, RFS, realism_factor_score"),
            notes=("Waymo export shape alone is not an RFS claim.",),
        )

    return _pending_gate(
        dataset="Waymo E2E/WOD-E2E",
        benchmark="waymo_e2e",
        metric_scope="official_waymo_rfs",
        primary_metric_name="rfs",
        required_artifacts=required,
        artifact_paths=artifact_paths,
        metrics={},
        status=_waymo_missing_rfs_status(submission_exists=submission_exists, submission_ready=submission_ready),
        issues=(*artifact.issues, *submission["issues"]),
        notes=("SDK-free JSONL/protobuf export smoke must be scored before any Waymo RFS claim.",),
    )


def _waymo_missing_rfs_status(*, submission_exists: bool, submission_ready: bool) -> str:
    if not submission_exists:
        return "official_artifact_missing"
    if not submission_ready:
        return "submission_artifact_invalid"
    return "submission_ready_metric_pending"


def _waymo_submission_artifact(path: str | Path | None) -> dict[str, Any]:
    if not _path_supplied(path):
        return {"exists": False, "ready": False, "issues": ()}
    artifact_path = Path(path)
    if not artifact_path.exists():
        return {"exists": False, "ready": False, "issues": (f"submission path does not exist: {artifact_path}",)}
    if not artifact_path.is_file():
        return {"exists": False, "ready": False, "issues": (f"submission path is not a file: {artifact_path}",)}
    try:
        if artifact_path.suffix == ".json":
            validation = validate_waymo_e2e_submission_json(artifact_path)
        elif artifact_path.suffix == ".jsonl":
            validation = validate_waymo_e2e_prediction_jsonl(artifact_path)
        else:
            return {"exists": True, "ready": True, "issues": ()}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"exists": True, "ready": False, "issues": (f"Waymo submission artifact is invalid: {exc}",)}
    issues = tuple(str(issue) for issue in validation.get("issues", ()))
    return {"exists": True, "ready": bool(validation.get("ok")), "issues": issues}


def _waymo_artifact_marked_smoke(metrics: Mapping[str, Any]) -> bool:
    return (
        str(metrics.get("claim_scope", "")).lower() == "smoke"
        or str(metrics.get("metric_scope", "")).lower().endswith("_smoke")
        or metrics.get("max_records") is not None
    )


def _waymo_contract_issues(metrics: Mapping[str, Any]) -> tuple[str, ...]:
    issues: list[str] = []
    if metrics.get("format") != WAYMO_RFS_FORMAT:
        issues.append(f"Waymo official gate requires normalized {WAYMO_RFS_FORMAT} artifacts")
    if str(metrics.get("benchmark", "")).lower() != "waymo_e2e":
        issues.append("Waymo RFS artifact must set benchmark=waymo_e2e")
    if str(metrics.get("metric_scope", "")).lower() != "official_waymo_rfs":
        issues.append("Waymo RFS artifact must set metric_scope=official_waymo_rfs")
    if str(metrics.get("claim_scope", "")).lower() != "official":
        issues.append("Waymo RFS artifact must set claim_scope=official")
    if str(metrics.get("source_format", "")).lower() != "waymo_e2ed_rfs_json":
        issues.append("Waymo RFS artifact must set source_format=waymo_e2ed_rfs_json")
    record_count = _records(metrics)
    min_records = int(metrics.get("official_min_records", 1) or 0)
    if record_count < min_records:
        issues.append(f"Waymo official RFS artifact has too few records: {record_count} < {min_records}")
    return tuple(issues)


def _bench2drive_gate(
    path: str | Path | None,
    *,
    bench2drive_control_path: str | Path | None = None,
) -> OfficialBenchmarkGate:
    required = (
        "Bench2Drive/CARLA closed-loop normalized score artifact",
        "Bench2Drive control export JSONL accepted by the CARLA bridge",
    )
    artifact = _load_json_artifact(path)
    artifact_paths = _artifact_paths(
        bench2drive_score=path,
        bench2drive_control_export=bench2drive_control_path,
    )
    if artifact.metrics is not None:
        if _bench2drive_artifact_marked_smoke(artifact.metrics):
            return _pending_gate(
                dataset="Bench2Drive",
                benchmark="bench2drive",
                metric_scope="official_bench2drive_closed_loop",
                primary_metric_name="driving_score",
                required_artifacts=required,
                artifact_paths=artifact_paths,
                metrics=artifact.metrics,
                status="official_artifact_invalid",
                issues=(*artifact.issues, "artifact is marked as Bench2Drive smoke/capped scoring"),
                notes=("Route/action schema smoke is not a closed-loop CARLA score.",),
            )
        contract_issues = _bench2drive_contract_issues(artifact.metrics)
        if contract_issues:
            return _pending_gate(
                dataset="Bench2Drive",
                benchmark="bench2drive",
                metric_scope="official_bench2drive_closed_loop",
                primary_metric_name="driving_score",
                required_artifacts=required,
                artifact_paths=artifact_paths,
                metrics=artifact.metrics,
                status="official_artifact_invalid",
                issues=(*artifact.issues, *contract_issues),
                notes=("Normalize CARLA/Bench2Drive outputs with starVLA.eval.bench2drive_score_artifact first.",),
            )
        metric_name, metric_value = _first_metric(
            artifact.metrics,
            ("driving_score",),
        )
        if metric_value is not None:
            control = _bench2drive_control_artifact(bench2drive_control_path)
            if not control["exists"]:
                return _pending_gate(
                    dataset="Bench2Drive",
                    benchmark="bench2drive",
                    metric_scope="official_bench2drive_closed_loop",
                    primary_metric_name="driving_score",
                    required_artifacts=required,
                    artifact_paths=artifact_paths,
                    metrics=artifact.metrics,
                    status="control_artifact_missing",
                    issues=(
                        *artifact.issues,
                        "Bench2Drive official gate requires a valid control export JSONL",
                    ),
                    notes=("Closed-loop score claims require both score and control export artifacts.",),
                )
            if not control["ready"]:
                return _pending_gate(
                    dataset="Bench2Drive",
                    benchmark="bench2drive",
                    metric_scope="official_bench2drive_closed_loop",
                    primary_metric_name="driving_score",
                    required_artifacts=required,
                    artifact_paths=artifact_paths,
                    metrics=artifact.metrics,
                    status="control_artifact_invalid",
                    issues=(*artifact.issues, *control["issues"]),
                    notes=("Validate the Bench2Drive control export before any closed-loop claim.",),
                )
            return OfficialBenchmarkGate(
                dataset="Bench2Drive",
                benchmark="bench2drive",
                metric_scope="official_bench2drive_closed_loop",
                claim_level=OFFICIAL_REPRODUCTION,
                status="official_metric_ready",
                official_claim_ready=True,
                primary_metric_name=metric_name,
                primary_metric=metric_value,
                higher_is_better=True,
                records=_records(artifact.metrics),
                required_artifacts=required,
                artifact_paths=artifact_paths,
                metrics=artifact.metrics,
                issues=artifact.issues,
                notes=("Route/action schema smoke is not a closed-loop CARLA score.",),
            )
        return _pending_gate(
            dataset="Bench2Drive",
            benchmark="bench2drive",
            metric_scope="official_bench2drive_closed_loop",
            primary_metric_name="driving_score",
            required_artifacts=required,
            artifact_paths=artifact_paths,
            metrics=artifact.metrics,
            status="official_artifact_invalid",
            issues=(
                *artifact.issues,
                "missing expected metric: driving_score",
            ),
            notes=("Do not claim Bench2Drive closed-loop score until this artifact is valid.",),
        )
    return _pending_gate(
        dataset="Bench2Drive",
        benchmark="bench2drive",
        metric_scope="official_bench2drive_closed_loop",
        primary_metric_name="driving_score",
        required_artifacts=required,
        artifact_paths=artifact_paths,
        metrics=_bench2drive_control_metrics(bench2drive_control_path),
        status=_bench2drive_missing_score_status(bench2drive_control_path),
        issues=(*artifact.issues, *_bench2drive_control_issues(bench2drive_control_path)),
        notes=("Fixture action/control validation is not a CARLA closed-loop score.",),
    )


def _bench2drive_control_artifact(path: str | Path | None) -> dict[str, Any]:
    if not _path_supplied(path):
        return {"exists": False, "ready": False, "issues": ()}
    try:
        validation = validate_bench2drive_control_jsonl(path)
    except OSError as exc:
        return {"exists": True, "ready": False, "issues": (f"Bench2Drive control export could not be read: {exc}",)}
    issues = tuple(str(issue) for issue in validation.get("issues", ()))
    return {"exists": True, "ready": bool(validation.get("ok")), "issues": issues}


def _nuscenes_debug_gate() -> OfficialBenchmarkGate:
    return OfficialBenchmarkGate(
        dataset="nuScenes mini",
        benchmark="nuscenes",
        metric_scope="open_loop_debug",
        claim_level=SMOKE_OR_COMPATIBILITY,
        status="debug_only",
        official_claim_ready=False,
        primary_metric_name="fde",
        primary_metric=None,
        higher_is_better=False,
        records=0,
        required_artifacts=("nuScenes is used as a debug/open-loop transfer gate in the first review scope",),
        artifact_paths={},
        metrics={},
        issues=(),
        notes=("Use NAVSIM/Waymo/Bench2Drive as the first official planning metric gates.",),
    )


def _bench2drive_artifact_marked_smoke(metrics: Mapping[str, Any]) -> bool:
    return (
        str(metrics.get("claim_scope", "")).lower() == "smoke"
        or str(metrics.get("metric_scope", "")).lower().endswith("_smoke")
        or metrics.get("max_routes") is not None
    )


def _bench2drive_contract_issues(metrics: Mapping[str, Any]) -> tuple[str, ...]:
    issues: list[str] = []
    if metrics.get("format") != BENCH2DRIVE_SCORE_FORMAT:
        issues.append(
            "Bench2Drive official gate requires normalized "
            f"{BENCH2DRIVE_SCORE_FORMAT} artifacts"
        )
    if str(metrics.get("benchmark", "")).lower() != "bench2drive":
        issues.append("Bench2Drive score artifact must set benchmark=bench2drive")
    if str(metrics.get("metric_scope", "")).lower() != "official_bench2drive_closed_loop":
        issues.append("Bench2Drive score artifact must set metric_scope=official_bench2drive_closed_loop")
    if str(metrics.get("claim_scope", "")).lower() != "official":
        issues.append("Bench2Drive score artifact must set claim_scope=official")
    if str(metrics.get("source_format", "")).lower() != "bench2drive_carla_closed_loop_json":
        issues.append("Bench2Drive score artifact must set source_format=bench2drive_carla_closed_loop_json")
    route_count = _records(metrics)
    min_routes = int(metrics.get("official_min_routes", BENCH2DRIVE_MIN_OFFICIAL_ROUTES) or 0)
    if route_count < min_routes:
        issues.append(f"Bench2Drive official artifact has too few routes: {route_count} < {min_routes}")
    for name in ("route_completion", "infraction_score"):
        if metrics.get(name) is None:
            issues.append(f"Bench2Drive score artifact is missing required metric: {name}")
    return tuple(issues)


def _bench2drive_missing_score_status(control_path: str | Path | None) -> str:
    if not _path_supplied(control_path):
        return "official_artifact_missing"
    try:
        validation = validate_bench2drive_control_jsonl(control_path)
    except OSError:
        return "official_artifact_invalid"
    return "closed_loop_runtime_ready_metric_pending" if validation.get("ok") else "official_artifact_invalid"


def _bench2drive_control_metrics(control_path: str | Path | None) -> Mapping[str, Any]:
    if not _path_supplied(control_path):
        return {}
    try:
        return validate_bench2drive_control_jsonl(control_path)
    except OSError:
        return {}


def _bench2drive_control_issues(control_path: str | Path | None) -> tuple[str, ...]:
    if not _path_supplied(control_path):
        return ()
    try:
        validation = validate_bench2drive_control_jsonl(control_path)
    except OSError as exc:
        return (f"Bench2Drive control export could not be read: {control_path}: {exc}",)
    if validation.get("ok"):
        return ()
    return tuple(str(issue) for issue in validation.get("issues", ()))


def _pending_gate(
    *,
    dataset: str,
    benchmark: str,
    metric_scope: str,
    primary_metric_name: str,
    required_artifacts: Sequence[str],
    artifact_paths: Mapping[str, str],
    metrics: Mapping[str, Any],
    status: str,
    issues: Sequence[str],
    notes: Sequence[str],
) -> OfficialBenchmarkGate:
    return OfficialBenchmarkGate(
        dataset=dataset,
        benchmark=benchmark,
        metric_scope=metric_scope,
        claim_level=SMOKE_OR_COMPATIBILITY,
        status=status,
        official_claim_ready=False,
        primary_metric_name=primary_metric_name,
        primary_metric=None,
        higher_is_better=True,
        records=_records(metrics),
        required_artifacts=required_artifacts,
        artifact_paths=artifact_paths,
        metrics=metrics,
        issues=issues,
        notes=notes,
    )


@dataclass(frozen=True)
class _JsonArtifact:
    metrics: Mapping[str, Any] | None
    issues: tuple[str, ...]


def _load_json_artifact(path: str | Path | None) -> _JsonArtifact:
    if not _path_supplied(path):
        return _JsonArtifact(metrics=None, issues=())
    artifact_path = Path(path)
    if not artifact_path.exists():
        return _JsonArtifact(metrics=None, issues=(f"artifact path does not exist: {artifact_path}",))
    if not artifact_path.is_file():
        return _JsonArtifact(metrics=None, issues=(f"artifact path is not a file: {artifact_path}",))
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return _JsonArtifact(metrics={}, issues=(f"artifact is not valid JSON: {artifact_path}: {exc}",))
    except OSError as exc:
        return _JsonArtifact(metrics=None, issues=(f"artifact could not be read: {artifact_path}: {exc}",))
    if not isinstance(payload, dict):
        return _JsonArtifact(metrics={}, issues=(f"artifact must be a JSON object: {artifact_path}",))
    return _JsonArtifact(metrics=payload, issues=())


def _path_supplied(path: str | Path | None) -> bool:
    return path is not None and bool(str(path).strip())


def _artifact_paths(**paths: str | Path | None) -> dict[str, str]:
    return {name: str(Path(path)) for name, path in paths.items() if _path_supplied(path)}


def _first_metric(metrics: Mapping[str, Any], names: Sequence[str]) -> tuple[str, float | None]:
    for name in names:
        if name in metrics and metrics[name] is not None:
            return name, float(metrics[name])
    return names[0], None


def _records(metrics: Mapping[str, Any]) -> int:
    for key in ("records", "num_records", "scenarios", "routes"):
        value = metrics.get(key)
        if value is not None:
            return int(value)
    return 0


def _format_metric(name: str, value: float | None) -> str:
    rendered = "n/a" if value is None else f"{float(value):.6g}"
    return f"`{_escape_markdown(name)}`={rendered}"


def _escape_markdown(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export StarVLA-Drive official benchmark claim gates.")
    parser.add_argument("--navsim-metrics", help="Official NAVSIM metrics JSON containing pdms/epdms.")
    parser.add_argument("--waymo-rfs", help="Official Waymo RFS score JSON.")
    parser.add_argument("--waymo-submission", help="Waymo E2ED submission artifact path, if generated.")
    parser.add_argument("--bench2drive-score", help="Normalized Bench2Drive closed-loop score artifact JSON.")
    parser.add_argument("--bench2drive-control-export", help="Validated Bench2Drive control export JSONL.")
    parser.add_argument("--output-json", help="Optional JSON report path.")
    parser.add_argument("--output-md", help="Optional Markdown report path.")
    args = parser.parse_args(argv)

    gates = build_official_benchmark_gates(
        navsim_metrics_path=args.navsim_metrics,
        waymo_rfs_path=args.waymo_rfs,
        waymo_submission_path=args.waymo_submission,
        bench2drive_score_path=args.bench2drive_score,
        bench2drive_control_path=args.bench2drive_control_export,
    )
    payload = write_official_benchmark_gates(gates, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
