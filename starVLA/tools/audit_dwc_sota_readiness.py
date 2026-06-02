"""Build a cross-dataset SOTA readiness audit from DWC evidence.

This report intentionally separates four different claims:

- a framework can run one real finite-loss trainability step;
- a benchmark has an official metric artifact;
- a row can be compared on the unified leaderboard;
- a framework is a faithful SOTA reproduction.

Keeping these states separate prevents a successful DWC smoke run from being
reported as an official SOTA result.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.dataset_plan import DATASET_PLAN, PRIVATE_GATED, DatasetPlanEntry
from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, REPRODUCTION_PLAN, ReproductionPlanEntry
from starVLA.tools.audit_training_eval_coverage import build_training_eval_coverage

FORMAT_VERSION = "starvla_dwc_sota_readiness_v1"
SCHEMA_READY_PENDING_STATUSES = {
    "submission_ready_metric_pending",
    "closed_loop_runtime_ready_metric_pending",
}
DATASET_TO_AUDIT_SLUG = {
    "Argoverse 2": "argoverse2",
    "nuPlan": "nuplan",
    "KITTI-360": "kitti360",
    "PandaSet": "pandaset",
}


def build_dwc_sota_readiness(
    *,
    trainability_artifacts: Sequence[str | Path] = (),
    leaderboard_artifacts: Sequence[str | Path] = (),
    official_gates_artifact: str | Path | None = None,
    dwc_audit_artifact: str | Path | None = None,
    official_blockers_artifact: str | Path | None = None,
    required_trainability_scope: str = "real_or_private_scratch",
) -> dict[str, Any]:
    """Return a single DWC readiness matrix for review and release gating."""

    coverage = build_training_eval_coverage(
        trainability_artifacts=trainability_artifacts,
        leaderboard_artifacts=leaderboard_artifacts,
        official_gates_artifact=official_gates_artifact,
        required_trainability_scope=required_trainability_scope,
    )
    official_by_dataset = _official_gates_by_dataset(coverage["official_metrics"])
    framework_evidence = _framework_evidence(coverage)
    dataset_trainability = _coverage_dataset_evidence(coverage)
    dataset_by_name = {entry.dataset: entry for entry in DATASET_PLAN}
    dwc_audit = _read_optional_json(dwc_audit_artifact)
    official_blockers = _read_optional_json(official_blockers_artifact)
    dataset_blockers = _dataset_blockers(
        dwc_audit=dwc_audit,
        official_blockers=official_blockers,
        official_by_dataset=official_by_dataset,
        dataset_by_name=dataset_by_name,
    )

    framework_rows = [
        _framework_row(
            entry,
            framework_evidence=framework_evidence,
            official_by_dataset=official_by_dataset,
            dataset_blockers=dataset_blockers,
            dataset_by_name=dataset_by_name,
        )
        for entry in REPRODUCTION_PLAN
    ]
    dataset_rows = [
        _dataset_row(
            entry,
            framework_rows=framework_rows,
            official_by_dataset=official_by_dataset,
            dataset_blockers=dataset_blockers,
            dataset_trainability=dataset_trainability,
        )
        for entry in DATASET_PLAN
        if entry.priority != PRIVATE_GATED
    ]
    return {
        "format": FORMAT_VERSION,
        "summary": _summary(
            framework_rows=framework_rows,
            dataset_rows=dataset_rows,
            coverage=coverage,
        ),
        "required_trainability_scope": required_trainability_scope,
        "framework_rows": framework_rows,
        "dataset_rows": dataset_rows,
        "official_metrics": coverage["official_metrics"],
        "claim_boundary": (
            "real_trainable means one finite-loss/backward/update DWC trainability row. "
            "official_metric_comparable means an official benchmark artifact is present. "
            "SOTA claim readiness remains false for smoke_or_compatibility entries until faithful "
            "upstream recipe/checkpoint conversion and official metrics are supplied."
        ),
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render the readiness report as a compact Markdown artifact."""

    summary = report["summary"]
    lines = [
        "# StarVLA-Drive DWC SOTA Readiness",
        "",
        f"- Planned frameworks: {summary['planned_frameworks']}",
        f"- Real trainable frameworks: {summary['real_trainable_frameworks']}",
        f"- Official ready gates: {summary['official_ready_gates']}",
        f"- Official pending gates: {summary['official_pending_gates']}",
        f"- SOTA-claim-ready frameworks: {summary['sota_claim_ready_frameworks']}",
        "",
        "## Framework Matrix",
        "",
        "| Framework | Dataset | Real Training | Comparison | SOTA Claim Status | Blockers |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["framework_rows"]:
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['trainability_status'])}` | "
            f"`{_escape(row['comparison_status'])}` | "
            f"`{_escape(row['sota_claim_status'])}` | "
            f"{_inline_code_list(row['blockers'])} |"
        )
    lines.extend(
        (
            "",
            "## Dataset Matrix",
            "",
            "| Dataset | Planned Frameworks | Real Trainable | Dataset Trainability | "
            "Official Gate | Dataset Blockers |",
            "| --- | --- | --- | --- | --- | --- |",
        )
    )
    for row in report["dataset_rows"]:
        lines.append(
            "| "
            f"{_escape(row['dataset'])} | "
            f"{row['planned_frameworks']} | "
            f"{row['real_trainable_frameworks']} | "
            f"`{_escape(row['dataset_trainability_status'])}` | "
            f"`{_escape(row['official_gate_status'])}` | "
            f"{_inline_code_list(row['blockers'])} |"
        )
    lines.extend(("", "## Claim Boundary", "", str(report["claim_boundary"])))
    return "\n".join(lines)


def write_dwc_sota_readiness(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write readiness JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_report(report) + "\n", encoding="utf-8")


def _framework_row(
    entry: ReproductionPlanEntry,
    *,
    framework_evidence: Mapping[str, Mapping[str, Any]],
    official_by_dataset: Mapping[str, Mapping[str, Any]],
    dataset_blockers: Mapping[str, Sequence[str]],
    dataset_by_name: Mapping[str, DatasetPlanEntry],
) -> dict[str, Any]:
    evidence = framework_evidence.get(entry.framework_name, {})
    real_trainable = evidence.get("trainability_status") == "passed"
    official_gate = official_by_dataset.get(entry.dataset, {})
    official_status = str(official_gate.get("status", "not_applicable"))
    official_ready = bool(official_gate.get("official_claim_ready"))
    trainability_status = "real_trainable" if real_trainable else "missing_real_trainability"
    blockers = _framework_blockers(
        entry=entry,
        real_trainable=real_trainable,
        official_status=official_status,
        official_ready=official_ready,
        dataset_blockers=dataset_blockers.get(entry.dataset, ()),
    )
    dataset = dataset_by_name.get(entry.dataset)
    return {
        "framework": entry.framework_name,
        "family": entry.family,
        "dataset": entry.dataset,
        "dataset_priority": dataset.priority if dataset is not None else "missing",
        "trainability_status": trainability_status,
        "passing_devices": list(evidence.get("passing_devices", ())),
        "passing_scopes": list(evidence.get("passing_scopes", ())),
        "official_gate_status": official_status,
        "official_claim_ready": official_ready,
        "comparison_status": _comparison_status(
            real_trainable=real_trainable,
            official_status=official_status,
            official_ready=official_ready,
        ),
        "sota_claim_status": _sota_claim_status(entry, real_trainable=real_trainable, official_ready=official_ready),
        "claim_level": entry.claim_level,
        "metric_gate": entry.public_metric_gate,
        "upstream_reference_url": entry.upstream_reference_url,
        "next_evidence": list(entry.next_evidence),
        "blockers": blockers,
    }


def _dataset_row(
    entry: DatasetPlanEntry,
    *,
    framework_rows: Sequence[Mapping[str, Any]],
    official_by_dataset: Mapping[str, Mapping[str, Any]],
    dataset_blockers: Mapping[str, Sequence[str]],
    dataset_trainability: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    rows = [row for row in framework_rows if row["dataset"] == entry.dataset]
    trainable = [row for row in rows if row["trainability_status"] == "real_trainable"]
    official_gate = official_by_dataset.get(entry.dataset, {})
    trainability = dataset_trainability.get(entry.dataset, {})
    return {
        "dataset": entry.dataset,
        "priority": entry.priority,
        "planned_frameworks": len(rows),
        "real_trainable_frameworks": len(trainable),
        "dataset_trainability_status": str(trainability.get("trainability_status", "missing")),
        "observed_trainability_frameworks": list(trainability.get("passing_frameworks", ())),
        "public_fixture_manifest": entry.public_fixture_manifest,
        "real_data_gate": entry.real_data_gate,
        "dataset_status": entry.status,
        "official_gate_status": str(official_gate.get("status", "not_applicable")),
        "official_claim_ready": bool(official_gate.get("official_claim_ready")),
        "metric_gate": entry.metric_gate,
        "blockers": list(dataset_blockers.get(entry.dataset, ())),
    }


def _summary(
    *,
    framework_rows: Sequence[Mapping[str, Any]],
    dataset_rows: Sequence[Mapping[str, Any]],
    coverage: Mapping[str, Any],
) -> dict[str, Any]:
    official_summary = coverage["official_metrics"]["summary"]
    return {
        "planned_frameworks": len(framework_rows),
        "real_trainable_frameworks": sum(row["trainability_status"] == "real_trainable" for row in framework_rows),
        "official_metric_comparable_frameworks": sum(
            row["comparison_status"] == "official_metric_comparable" for row in framework_rows
        ),
        "schema_ready_metric_pending_frameworks": sum(
            row["comparison_status"] == "schema_ready_metric_pending" for row in framework_rows
        ),
        "sota_claim_ready_frameworks": sum(row["sota_claim_status"] == "ready" for row in framework_rows),
        "datasets": len(dataset_rows),
        "datasets_with_trainability": sum(
            row["dataset_trainability_status"] in {"passed", "base_smoke_passed", "missing_planned_frameworks"}
            for row in dataset_rows
        ),
        "datasets_with_blockers": sum(bool(row["blockers"]) for row in dataset_rows),
        "official_ready_gates": int(official_summary.get("official_ready", 0) or 0),
        "official_pending_gates": int(official_summary.get("official_pending", 0) or 0),
        "invalid_official_artifacts": int(official_summary.get("invalid_artifacts", 0) or 0),
        "coverage_overall_status": coverage["overall_status"],
    }


def _framework_blockers(
    *,
    entry: ReproductionPlanEntry,
    real_trainable: bool,
    official_status: str,
    official_ready: bool,
    dataset_blockers: Sequence[str],
) -> list[str]:
    blockers = list(dataset_blockers)
    if not real_trainable:
        blockers.append("missing_real_trainability")
    if not official_ready and official_status not in {"not_applicable", "debug_only"}:
        blockers.append(f"official_metric_pending:{official_status}")
    if entry.claim_level != OFFICIAL_REPRODUCTION:
        blockers.append("faithful_reproduction_not_claimed")
    return blockers


def _comparison_status(*, real_trainable: bool, official_status: str, official_ready: bool) -> str:
    if not real_trainable:
        return "not_comparable_trainability_missing"
    if official_ready:
        return "official_metric_comparable"
    if official_status in SCHEMA_READY_PENDING_STATUSES:
        return "schema_ready_metric_pending"
    if official_status == "debug_only":
        return "open_loop_debug_only"
    if official_status == "not_applicable":
        return "trainable_no_official_gate"
    return "trainable_metric_pending"


def _sota_claim_status(
    entry: ReproductionPlanEntry,
    *,
    real_trainable: bool,
    official_ready: bool,
) -> str:
    if not real_trainable:
        return "blocked_missing_trainability"
    if entry.claim_level != OFFICIAL_REPRODUCTION:
        return "not_sota_smoke_or_compatibility"
    if official_ready:
        return "ready"
    return "blocked_official_metric_pending"


def _framework_evidence(coverage: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    evidence: dict[str, Mapping[str, Any]] = {}
    for row in coverage.get("frameworks", ()):
        if isinstance(row, Mapping):
            evidence[str(row.get("framework", ""))] = row
    return evidence


def _official_gates_by_dataset(official_metrics: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    gates: dict[str, Mapping[str, Any]] = {}
    for gate in official_metrics.get("gates", ()):
        if isinstance(gate, Mapping):
            gates[str(gate.get("dataset", ""))] = gate
    return gates


def _coverage_dataset_evidence(coverage: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    evidence: dict[str, Mapping[str, Any]] = {}
    for row in coverage.get("datasets", ()):
        if isinstance(row, Mapping):
            evidence[str(row.get("dataset", ""))] = row
    return evidence


def _dataset_blockers(
    *,
    dwc_audit: Mapping[str, Any] | None,
    official_blockers: Mapping[str, Any] | None,
    official_by_dataset: Mapping[str, Mapping[str, Any]],
    dataset_by_name: Mapping[str, DatasetPlanEntry],
) -> dict[str, list[str]]:
    blockers = {dataset: _dataset_plan_blockers(entry) for dataset, entry in dataset_by_name.items()}
    if isinstance(dwc_audit, Mapping):
        gates = dwc_audit.get("gates")
        if isinstance(gates, Mapping):
            waymo = gates.get("waymo_e2e")
            if isinstance(waymo, Mapping):
                blockers["Waymo E2E/WOD-E2E"].extend(_gate_issues("dwc_audit_issue", waymo))
                if waymo.get("official_sdk_ready") is False:
                    blockers["Waymo E2E/WOD-E2E"].append("waymo_official_sdk_not_ready")

            p2 = gates.get("p2_py123d")
            if isinstance(p2, Mapping):
                missing = {str(value) for value in p2.get("missing_datasets", ()) if value}
                for dataset, slug in DATASET_TO_AUDIT_SLUG.items():
                    if slug in missing:
                        blockers.setdefault(dataset, []).append(f"dwc_audit_missing_dataset:{slug}")

    if isinstance(official_blockers, Mapping):
        for gate in official_blockers.get("gates", ()):
            if not isinstance(gate, Mapping):
                continue
            dataset = str(gate.get("dataset", ""))
            gate_id = str(gate.get("gate_id", "unknown"))
            status = str(gate.get("status", "unknown"))
            if not dataset or status == "ready" or _has_ready_official_gate(dataset, official_by_dataset):
                continue
            blockers.setdefault(dataset, []).append(f"official_blocker_status:{gate_id}:{status}")
            for blocker in gate.get("blockers", ()):
                if blocker:
                    blockers.setdefault(dataset, []).append(f"official_blocker:{gate_id}:{blocker}")
    return {dataset: _dedupe(values) for dataset, values in blockers.items()}


def _dataset_plan_blockers(entry: DatasetPlanEntry) -> list[str]:
    status = entry.status.lower()
    blockers: list[str] = []
    if "pending" in status:
        blockers.append("dataset_plan_pending")
    if "missing a standard" in status:
        blockers.append("standard_root_missing")
    if "not confirmed as standard raw" in status:
        blockers.append("standard_raw_root_unconfirmed")
    if "closed-loop score pending" in status:
        blockers.append("closed_loop_score_pending")
    if "rfs pending" in status:
        blockers.append("waymo_rfs_pending")
    return blockers


def _gate_issues(prefix: str, gate: Mapping[str, Any]) -> list[str]:
    return [f"{prefix}:{issue}" for issue in gate.get("issues", ()) if issue]


def _has_ready_official_gate(dataset: str, official_by_dataset: Mapping[str, Mapping[str, Any]]) -> bool:
    gate = official_by_dataset.get(dataset)
    if not isinstance(gate, Mapping):
        return False
    return bool(gate.get("official_claim_ready")) or str(gate.get("status")) == "official_metric_ready"


def _read_optional_json(path: str | Path | None) -> Mapping[str, Any] | None:
    if path is None:
        return None
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"DWC audit artifact must be a JSON object: {path}")
    return payload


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


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit DWC trainability, evaluation, and SOTA readiness.")
    parser.add_argument("--trainability-artifact", action="append", default=[])
    parser.add_argument("--leaderboard-artifact", action="append", default=[])
    parser.add_argument("--official-gates-artifact")
    parser.add_argument("--dwc-audit-artifact")
    parser.add_argument("--official-blockers-artifact")
    parser.add_argument(
        "--required-trainability-scope",
        choices=("any", "public_fixture", "real_or_private_scratch"),
        default="real_or_private_scratch",
    )
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    report = build_dwc_sota_readiness(
        trainability_artifacts=args.trainability_artifact,
        leaderboard_artifacts=args.leaderboard_artifact,
        official_gates_artifact=args.official_gates_artifact,
        dwc_audit_artifact=args.dwc_audit_artifact,
        official_blockers_artifact=args.official_blockers_artifact,
        required_trainability_scope=args.required_trainability_scope,
    )
    write_dwc_sota_readiness(report, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
