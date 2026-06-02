"""Audit reproduction algorithms against datasets, configs, and metric gates."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

# Keep this metadata audit runnable on local macOS environments where importing
# trainability helpers can transitively load duplicate OpenMP runtimes.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from starVLA.algorithm_execution_plan import ALGORITHM_EXECUTION_QUEUE
from starVLA.dataset_plan import DATASET_PLAN, DatasetPlanEntry
from starVLA.reproduction_plan import REPRODUCTION_PLAN, ReproductionPlanEntry
from starVLA.tools.run_trainability_smoke import all_public_trainability_cases

FORMAT_VERSION = "starvla_algorithm_dataset_traceability_v1"


def build_algorithm_dataset_traceability() -> dict[str, Any]:
    """Return a deterministic traceability audit for every reproduction entry."""

    dataset_by_name = {entry.dataset: entry for entry in DATASET_PLAN}
    step_by_framework = _step_by_framework()
    trainability_case_by_framework = _trainability_case_by_framework()
    rows = [
        _traceability_row(
            entry,
            dataset_by_name=dataset_by_name,
            step_by_framework=step_by_framework,
            trainability_case_by_framework=trainability_case_by_framework,
        )
        for entry in REPRODUCTION_PLAN
    ]
    issue_count = sum(len(row["issues"]) for row in rows)
    return {
        "format": FORMAT_VERSION,
        "status": "pass" if issue_count == 0 else "fail",
        "summary": {
            "algorithms": len(rows),
            "ready": sum(1 for row in rows if row["ready"]),
            "issues": issue_count,
            "datasets": len({row["dataset"] for row in rows}),
            "algorithm_steps": len({row["algorithm_step_id"] for row in rows if row["algorithm_step_id"]}),
        },
        "rows": rows,
    }


def render_markdown_traceability(payload: Mapping[str, Any]) -> str:
    """Render traceability rows as a compact Markdown table."""

    lines = [
        "| Framework | Dataset | Smoke Config | Trainability Case | Algorithm Step | Metric Gate | Status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["rows"]:
        status = "ready" if row["ready"] else "<br>".join(row["issues"])
        lines.append(
            "| "
            f"`{_escape(row['framework_name'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['smoke_config'])}` | "
            f"`{_escape(row['trainability_case_id'] or 'missing')}` | "
            f"`{_escape(row['algorithm_step_id'] or 'missing')}` | "
            f"{_escape(row['metric_gate'])} | "
            f"{_escape(status)} |"
        )
    return "\n".join(lines)


def write_algorithm_dataset_traceability(
    payload: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write traceability payload to JSON and/or Markdown."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_traceability(payload) + "\n", encoding="utf-8")


def _traceability_row(
    entry: ReproductionPlanEntry,
    *,
    dataset_by_name: Mapping[str, DatasetPlanEntry],
    step_by_framework: Mapping[str, str],
    trainability_case_by_framework: Mapping[str, str],
) -> dict[str, Any]:
    dataset = dataset_by_name.get(entry.dataset)
    config = _load_yaml_object(Path(entry.smoke_config))
    issues = _entry_issues(
        entry,
        dataset=dataset,
        config=config,
        step_by_framework=step_by_framework,
        trainability_case_by_framework=trainability_case_by_framework,
    )
    return {
        "framework_name": entry.framework_name,
        "family": entry.family,
        "dataset": entry.dataset,
        "dataset_priority": dataset.priority if dataset is not None else "missing",
        "adapter": entry.adapter,
        "smoke_config": entry.smoke_config,
        "manifest_path": entry.manifest_path,
        "window_root": entry.window_root,
        "claim_level": entry.claim_level,
        "metric_gate": entry.public_metric_gate,
        "algorithm_step_id": step_by_framework.get(entry.framework_name),
        "trainability_case_id": trainability_case_by_framework.get(entry.framework_name),
        "upstream_reference_url": entry.upstream_reference_url,
        "dataset_plan": asdict(dataset) if dataset is not None else None,
        "issues": issues,
        "ready": not issues,
    }


def _entry_issues(
    entry: ReproductionPlanEntry,
    *,
    dataset: DatasetPlanEntry | None,
    config: Mapping[str, Any],
    step_by_framework: Mapping[str, str],
    trainability_case_by_framework: Mapping[str, str],
) -> list[str]:
    issues: list[str] = []
    for label, path in (
        ("smoke_config", entry.smoke_config),
        ("manifest_path", entry.manifest_path),
        ("window_root", entry.window_root),
    ):
        if not Path(path).exists():
            issues.append(f"{label} does not exist: {path}")
    if dataset is None:
        issues.append(f"dataset missing from DATASET_PLAN: {entry.dataset}")
    if entry.framework_name not in step_by_framework:
        issues.append(f"framework missing from algorithm execution queue: {entry.framework_name}")
    if entry.framework_name not in trainability_case_by_framework:
        issues.append(f"framework missing from default trainability cases: {entry.framework_name}")
    framework_cfg = _nested_get(config, "framework", "name")
    if framework_cfg != entry.framework_name:
        issues.append(f"smoke config framework.name mismatch: {framework_cfg!r} != {entry.framework_name!r}")
    manifest_cfg = _nested_get(config, "datasets", "vla_data", "manifest_path")
    if manifest_cfg != entry.manifest_path:
        issues.append(f"smoke config manifest_path mismatch: {manifest_cfg!r} != {entry.manifest_path!r}")
    window_root_cfg = _nested_get(config, "datasets", "vla_data", "window_root")
    if window_root_cfg != entry.window_root:
        issues.append(f"smoke config window_root mismatch: {window_root_cfg!r} != {entry.window_root!r}")
    dataset_py = _nested_get(config, "datasets", "vla_data", "dataset_py")
    if dataset_py != "manifest_dataset":
        issues.append(f"smoke config must use manifest_dataset, got {dataset_py!r}")
    return issues


def _load_yaml_object(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, Mapping) else {}


def _nested_get(payload: Mapping[str, Any], *keys: str) -> Any:
    value: Any = payload
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def _step_by_framework() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for step in ALGORITHM_EXECUTION_QUEUE:
        for framework in step.framework_names:
            mapping[framework] = step.step_id
    return mapping


def _trainability_case_by_framework() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for case in all_public_trainability_cases():
        for framework in case.frameworks:
            mapping[framework] = case.case_id
    return mapping


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit StarVLA algorithm/dataset traceability.")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    payload = build_algorithm_dataset_traceability()
    write_algorithm_dataset_traceability(payload, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0 if payload["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
