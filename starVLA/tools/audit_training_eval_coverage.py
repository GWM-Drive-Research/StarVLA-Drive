"""Summarize StarVLA-Drive trainability and official-eval evidence.

This report is intentionally evidence-driven: it can say that every planned
framework has a finite-loss trainability row, while still keeping official
benchmark metrics pending until official gate artifacts prove them.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.dataset_plan import DATASET_PLAN, PRIVATE_GATED
from starVLA.eval.official_benchmark_gates import build_official_benchmark_gates, gates_payload
from starVLA.reproduction_plan import REPRODUCTION_PLAN

FORMAT_VERSION = "starvla_training_eval_coverage_v1"


def build_training_eval_coverage(
    *,
    trainability_artifacts: Sequence[str | Path] = (),
    leaderboard_artifacts: Sequence[str | Path] = (),
    official_gates_artifact: str | Path | None = None,
    required_trainability_scope: str = "any",
) -> dict[str, Any]:
    """Build a review-oriented coverage report from existing evidence files."""

    _validate_required_scope(required_trainability_scope)
    trainability_rows = _load_trainability_rows(trainability_artifacts)
    leaderboard_rows = _load_leaderboard_rows(leaderboard_artifacts)
    official_metrics = _load_official_metrics(official_gates_artifact)
    framework_rows = _framework_rows(trainability_rows, required_scope=required_trainability_scope)
    observed_framework_rows = _observed_framework_rows(
        trainability_rows,
        required_scope=required_trainability_scope,
    )
    dataset_rows = _dataset_rows(trainability_rows, required_scope=required_trainability_scope)
    missing_frameworks = [
        row["framework"]
        for row in framework_rows
        if row["trainability_status"] != "passed"
    ]
    official_summary = official_metrics["summary"]
    overall_status = _overall_status(
        missing_frameworks=missing_frameworks,
        official_ready=int(official_summary.get("official_ready", 0) or 0),
    )
    return {
        "format": FORMAT_VERSION,
        "overall_status": overall_status,
        "summary": {
            "planned_reproduction_frameworks": len(REPRODUCTION_PLAN),
            "trainable_reproduction_frameworks": len(REPRODUCTION_PLAN) - len(missing_frameworks),
            "missing_reproduction_frameworks": missing_frameworks,
            "required_trainability_scope": required_trainability_scope,
            "trainability_artifacts": [str(path) for path in trainability_artifacts],
            "trainability_rows": len(trainability_rows),
            "leaderboard_artifacts": [str(path) for path in leaderboard_artifacts],
            "leaderboard_rows": len(leaderboard_rows),
            "official_ready": int(official_summary.get("official_ready", 0) or 0),
            "official_pending": int(official_summary.get("official_pending", 0) or 0),
            "invalid_official_artifacts": int(official_summary.get("invalid_artifacts", 0) or 0),
        },
        "frameworks": framework_rows,
        "observed_trainability_frameworks": observed_framework_rows,
        "datasets": dataset_rows,
        "leaderboard": _leaderboard_summary(leaderboard_rows),
        "official_metrics": official_metrics,
        "claim_boundary": (
            "Trainability rows prove dataloader-to-loss/backward/update wiring only. "
            "SOTA or official reproduction claims require official_metrics.summary.official_ready "
            "and benchmark-specific artifacts."
        ),
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown report for human review."""

    summary = report["summary"]
    lines = [
        "# StarVLA-Drive Training/Eval Coverage",
        "",
        f"- Overall status: `{report['overall_status']}`",
        f"- Trainable planned frameworks: {summary['trainable_reproduction_frameworks']}/"
        f"{summary['planned_reproduction_frameworks']}",
        f"- Official ready gates: {summary['official_ready']}",
        f"- Official pending gates: {summary['official_pending']}",
        f"- Required trainability scope: `{summary.get('required_trainability_scope', 'any')}`",
        "",
        "## Missing planned frameworks",
        "",
        _missing_frameworks(summary["missing_reproduction_frameworks"]),
        "",
        "## Dataset Coverage",
        "",
        "| Dataset | Trainability | Passing Frameworks | Missing Planned Frameworks |",
        "| --- | --- | --- | --- |",
    ]
    for row in report["datasets"]:
        lines.append(
            "| "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['trainability_status'])}` | "
            f"{_inline_code_list(row['passing_frameworks'])} | "
            f"{_inline_code_list(row['missing_planned_frameworks'])} |"
        )
    lines.extend(
        (
            "",
            "## Official Metric Gates",
            "",
            "| Benchmark | Status | Official Ready | Primary Metric |",
            "| --- | --- | --- | --- |",
        )
    )
    for gate in report["official_metrics"]["gates"]:
        primary = f"{gate.get('primary_metric_name', 'metric')}={gate.get('primary_metric')}"
        lines.append(
            "| "
            f"`{_escape(gate.get('benchmark', 'unknown'))}` | "
            f"`{_escape(gate.get('status', 'unknown'))}` | "
            f"{'yes' if gate.get('official_claim_ready') else 'no'} | "
            f"`{_escape(primary)}` |"
        )
    lines.extend(("", "## Claim Boundary", "", str(report["claim_boundary"])))
    return "\n".join(lines)


def write_training_eval_coverage(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write report JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_report(report) + "\n", encoding="utf-8")


def _load_trainability_rows(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    return _load_trainability_rows_from_paths(paths, seen=set())


def _load_trainability_rows_from_paths(
    paths: Sequence[str | Path],
    *,
    seen: set[Path],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        artifact_path = Path(path).expanduser()
        resolved_path = artifact_path.resolve()
        if resolved_path in seen:
            continue
        seen.add(resolved_path)
        payload = _read_json(artifact_path)
        if not isinstance(payload, dict):
            raise ValueError(f"trainability artifact must be a JSON object: {path}")
        nested_artifacts = _nested_trainability_artifacts(payload, artifact_path.parent)
        if nested_artifacts:
            rows.extend(_load_trainability_rows_from_paths(nested_artifacts, seen=seen))
            continue
        embedded_artifact = payload.get("trainability_artifact")
        if isinstance(embedded_artifact, Mapping):
            rows.extend(_load_rows_from_trainability_payload(embedded_artifact, path))
            continue
        rows.extend(_load_rows_from_trainability_payload(payload, path))
    return rows


def _load_rows_from_trainability_payload(payload: Mapping[str, Any], path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw_rows = payload.get("rows", [])
    if not isinstance(raw_rows, list):
        raise ValueError(f"trainability artifact rows must be a list: {path}")
    for row in raw_rows:
        if not isinstance(row, dict):
            raise ValueError(f"trainability row must be an object: {path}")
        rows.append({**row, "artifact_path": str(path)})
    return rows


def _nested_trainability_artifacts(payload: Mapping[str, Any], parent: Path) -> list[Path]:
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        return []
    raw_artifacts = summary.get("trainability_artifacts")
    if not isinstance(raw_artifacts, list):
        return []
    nested: list[Path] = []
    for artifact in raw_artifacts:
        artifact_path = Path(str(artifact)).expanduser()
        if not artifact_path.is_absolute():
            artifact_path = parent / artifact_path
        nested.append(artifact_path)
    return nested


def _load_leaderboard_rows(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        payload = _read_json(Path(path))
        if not isinstance(payload, list):
            raise ValueError(f"leaderboard artifact must be a JSON list: {path}")
        for row in payload:
            if not isinstance(row, dict):
                raise ValueError(f"leaderboard row must be an object: {path}")
            rows.append({**row, "artifact_path": str(path)})
    return rows


def _load_official_metrics(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return gates_payload(build_official_benchmark_gates())
    payload = _read_json(Path(path))
    if not isinstance(payload.get("summary"), dict) or not isinstance(payload.get("gates"), list):
        raise ValueError(f"official gates artifact has invalid shape: {path}")
    return payload


def _framework_rows(
    trainability_rows: Sequence[Mapping[str, Any]],
    *,
    required_scope: str,
) -> list[dict[str, Any]]:
    passed = _passed_rows(trainability_rows, required_scope=required_scope)
    rows = []
    for entry in REPRODUCTION_PLAN:
        framework_rows = [row for row in passed if row.get("framework") == entry.framework_name]
        rows.append(
            {
                "framework": entry.framework_name,
                "family": entry.family,
                "dataset": entry.dataset,
                "trainability_status": "passed" if framework_rows else "missing",
                "passing_devices": sorted({str(row.get("device", "")) for row in framework_rows if row.get("device")}),
                "passing_scopes": sorted({_row_scope(row) for row in framework_rows}),
                "rows": len(framework_rows),
                "public_metric_gate": entry.public_metric_gate,
                "claim_level": entry.claim_level,
            }
        )
    return rows


def _dataset_rows(
    trainability_rows: Sequence[Mapping[str, Any]],
    *,
    required_scope: str,
) -> list[dict[str, Any]]:
    passed = _passed_rows(trainability_rows, required_scope=required_scope)
    rows = []
    for entry in DATASET_PLAN:
        if entry.priority == PRIVATE_GATED:
            continue
        planned = sorted(
            reproduction.framework_name
            for reproduction in REPRODUCTION_PLAN
            if reproduction.dataset == entry.dataset
        )
        dataset_passes = [row for row in passed if row.get("dataset") == entry.dataset]
        passing_frameworks = sorted({str(row.get("framework", "")) for row in dataset_passes if row.get("framework")})
        missing = [framework for framework in planned if framework not in passing_frameworks]
        if planned and not missing:
            status = "passed"
        elif not planned and passing_frameworks:
            status = "base_smoke_passed"
        elif passing_frameworks:
            status = "missing_planned_frameworks"
        else:
            status = "missing"
        rows.append(
            {
                "dataset": entry.dataset,
                "priority": entry.priority,
                "trainability_status": status,
                "planned_frameworks": planned,
                "passing_frameworks": passing_frameworks,
                "missing_planned_frameworks": missing,
                "metric_gate": entry.metric_gate,
            }
        )
    return rows


def _observed_framework_rows(
    trainability_rows: Sequence[Mapping[str, Any]],
    *,
    required_scope: str,
) -> list[dict[str, Any]]:
    passed = _passed_rows(trainability_rows, required_scope=required_scope)
    frameworks = sorted({str(row.get("framework", "")) for row in passed if row.get("framework")})
    rows = []
    for framework in frameworks:
        framework_rows = [row for row in passed if row.get("framework") == framework]
        rows.append(
            {
                "framework": framework,
                "trainability_status": "passed",
                "passing_datasets": sorted(
                    {str(row.get("dataset", "")) for row in framework_rows if row.get("dataset")}
                ),
                "passing_devices": sorted(
                    {str(row.get("device", "")) for row in framework_rows if row.get("device")}
                ),
                "passing_scopes": sorted({_row_scope(row) for row in framework_rows}),
                "rows": len(framework_rows),
            }
        )
    return rows


def _leaderboard_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "statuses": _counts(row.get("status", "unknown") for row in rows),
        "metric_scopes": _counts(row.get("metric_scope", "unknown") for row in rows),
    }


def _passed_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    required_scope: str,
) -> list[Mapping[str, Any]]:
    return [
        row
        for row in rows
        if row.get("status") == "pass"
        and bool(row.get("finite", True))
        and bool(row.get("backward_ok", True))
        and float(row.get("parameter_delta", 1.0) or 0.0) > 0.0
        and _scope_matches(_row_scope(row), required_scope)
    ]


def _row_scope(row: Mapping[str, Any]) -> str:
    manifest_path = str(row.get("manifest_path", ""))
    if not manifest_path:
        return "unknown"
    if manifest_path.startswith("examples/") or "/examples/" in manifest_path:
        return "public_fixture"
    return "real_or_private_scratch"


def _scope_matches(scope: str, required_scope: str) -> bool:
    return required_scope == "any" or scope == required_scope


def _validate_required_scope(required_scope: str) -> None:
    if required_scope not in {"any", "public_fixture", "real_or_private_scratch"}:
        raise ValueError("required_trainability_scope must be one of: any, public_fixture, real_or_private_scratch")


def _overall_status(*, missing_frameworks: Sequence[str], official_ready: int) -> str:
    if missing_frameworks:
        return "trainability_incomplete"
    if official_ready <= 0:
        return "trainability_passed_official_metrics_pending"
    return "trainability_and_some_official_metrics_ready"


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _counts(values: Iterable[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _missing_frameworks(values: object) -> str:
    if not isinstance(values, list) or not values:
        return "- none"
    return "\n".join(f"- `{value}`" for value in values)


def _inline_code_list(values: object) -> str:
    if not isinstance(values, list) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit StarVLA-Drive training/eval coverage artifacts.")
    parser.add_argument("--trainability-artifact", action="append", default=[])
    parser.add_argument("--leaderboard-artifact", action="append", default=[])
    parser.add_argument("--official-gates-artifact")
    parser.add_argument(
        "--required-trainability-scope",
        choices=("any", "public_fixture", "real_or_private_scratch"),
        default="any",
    )
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    report = build_training_eval_coverage(
        trainability_artifacts=args.trainability_artifact,
        leaderboard_artifacts=args.leaderboard_artifact,
        official_gates_artifact=args.official_gates_artifact,
        required_trainability_scope=args.required_trainability_scope,
    )
    write_training_eval_coverage(report, output_json=args.output_json, output_md=args.output_md)
    print(
        json.dumps(
            {
                "overall_status": report["overall_status"],
                "missing_reproduction_frameworks": len(report["summary"]["missing_reproduction_frameworks"]),
                "official_ready": report["summary"]["official_ready"],
                "trainable_reproduction_frameworks": report["summary"]["trainable_reproduction_frameworks"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
