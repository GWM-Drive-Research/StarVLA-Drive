"""Export per-framework promotion conditions for autonomous-driving algorithms."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, REPRODUCTION_PLAN, ReproductionPlanEntry

FORMAT_VERSION = "starvla_algorithm_promotion_plan_v1"


def build_algorithm_promotion_plan(
    sota_readiness: Mapping[str, Any],
    official_remediation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a review-oriented promotion plan for every planned framework."""

    readiness_by_framework = _readiness_by_framework(sota_readiness)
    remediation_by_dataset = _remediation_by_dataset(official_remediation)
    rows = [
        _framework_row(
            entry,
            readiness=readiness_by_framework.get(entry.framework_name, {}),
            remediation_steps=remediation_by_dataset.get(entry.dataset, ()),
        )
        for entry in REPRODUCTION_PLAN
    ]
    return {
        "format": FORMAT_VERSION,
        "summary": {
            "frameworks": len(rows),
            "official_ready": sum(row["promotion_status"] == "official_reproduction_ready" for row in rows),
            "metric_ready_claim_review": sum(
                row["promotion_status"] == "metric_ready_claim_level_pending_review" for row in rows
            ),
            "official_metric_blocked": sum(row["promotion_status"] == "official_metric_blocked" for row in rows),
            "debug_only_transfer_required": sum(
                row["promotion_status"] == "debug_only_transfer_metric_required" for row in rows
            ),
            "missing_trainability": sum(row["promotion_status"] == "blocked_missing_trainability" for row in rows),
        },
        "framework_rows": rows,
        "claim_boundary": (
            "Promotion requires both real trainability and benchmark evidence for the same checkpoint/config. "
            "Compatibility smoke rows stay non-SOTA until claim_level, upstream parity, and official metric "
            "artifacts are reviewed together."
        ),
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render the promotion plan as Markdown."""

    summary = report["summary"]
    lines = [
        "# StarVLA-Drive Algorithm Promotion Plan",
        "",
        f"- Frameworks: {summary['frameworks']}",
        f"- Metric ready, claim review needed: {summary['metric_ready_claim_review']}",
        f"- Official metric blocked: {summary['official_metric_blocked']}",
        f"- Debug transfer required: {summary['debug_only_transfer_required']}",
        "",
        "| Framework | Dataset | Promotion Status | Trainability | Comparison | Remediation |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["framework_rows"]:
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['promotion_status'])}` | "
            f"`{_escape(row['trainability_status'])}` | "
            f"`{_escape(row['comparison_status'])}` | "
            f"{_inline_code_list(row['required_remediation_steps'])} |"
        )
    lines.extend(("", "## Claim Boundary", "", str(report["claim_boundary"])))
    return "\n".join(lines)


def write_algorithm_promotion_plan(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write promotion JSON and/or Markdown artifacts."""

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
    readiness: Mapping[str, Any],
    remediation_steps: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    trainability_status = str(readiness.get("trainability_status", "missing_real_trainability"))
    comparison_status = str(readiness.get("comparison_status", "not_comparable_trainability_missing"))
    official_gate_status = str(readiness.get("official_gate_status", "not_applicable"))
    sota_claim_status = str(readiness.get("sota_claim_status", "blocked_missing_trainability"))
    promotion_status = _promotion_status(
        entry,
        trainability_status=trainability_status,
        comparison_status=comparison_status,
        sota_claim_status=sota_claim_status,
    )
    return {
        "framework": entry.framework_name,
        "family": entry.family,
        "dataset": entry.dataset,
        "claim_level": entry.claim_level,
        "trainability_status": trainability_status,
        "comparison_status": comparison_status,
        "official_gate_status": official_gate_status,
        "sota_claim_status": sota_claim_status,
        "metric_gate": entry.public_metric_gate,
        "upstream_reference_url": entry.upstream_reference_url,
        "promotion_status": promotion_status,
        "required_remediation_steps": [str(step["step_id"]) for step in remediation_steps],
        "required_remediation_phases": _dedupe(str(step["phase"]) for step in remediation_steps),
        "blockers": list(readiness.get("blockers", ())),
        "next_actions": _next_actions(
            entry,
            promotion_status=promotion_status,
            remediation_steps=remediation_steps,
        ),
    }


def _promotion_status(
    entry: ReproductionPlanEntry,
    *,
    trainability_status: str,
    comparison_status: str,
    sota_claim_status: str,
) -> str:
    if trainability_status != "real_trainable":
        return "blocked_missing_trainability"
    if sota_claim_status == "ready" and entry.claim_level == OFFICIAL_REPRODUCTION:
        return "official_reproduction_ready"
    if comparison_status == "official_metric_comparable":
        return "metric_ready_claim_level_pending_review"
    if comparison_status == "schema_ready_metric_pending":
        return "official_metric_blocked"
    if comparison_status == "open_loop_debug_only":
        return "debug_only_transfer_metric_required"
    if comparison_status == "trainable_no_official_gate":
        return "trainable_no_official_gate"
    return "blocked_or_pending"


def _next_actions(
    entry: ReproductionPlanEntry,
    *,
    promotion_status: str,
    remediation_steps: Sequence[Mapping[str, Any]],
) -> list[str]:
    if promotion_status == "blocked_missing_trainability":
        return [
            "run a real/private-scratch finite-loss/backward/update trainability gate "
            f"for {entry.framework_name}",
            *entry.next_evidence,
        ]
    if promotion_status == "metric_ready_claim_level_pending_review":
        return [
            "attach the framework-specific official metric artifact to the exact checkpoint/config",
            "review upstream parity before changing claim_level to official_reproduction",
            *entry.next_evidence,
        ]
    if promotion_status == "official_metric_blocked":
        actions = [
            f"complete remediation step {step['step_id']}: {step.get('title', step['step_id'])}"
            for step in remediation_steps
        ]
        if not actions:
            actions.append(f"produce the official metric artifact for {entry.public_metric_gate}")
        if "Waymo" in entry.dataset:
            actions.append("rebuild Waymo official gates after Waymo RFS is available")
        if "Bench2Drive" in entry.dataset:
            actions.append("rebuild Bench2Drive official gates after closed-loop score is available")
        return actions
    if promotion_status == "debug_only_transfer_metric_required":
        return [
            "transfer this framework to NAVSIM/Waymo/Bench2Drive before any SOTA claim",
            *entry.next_evidence,
        ]
    if promotion_status == "official_reproduction_ready":
        return ["record final public claim notes and freeze the checkpoint/config artifact paths"]
    return list(entry.next_evidence)


def _readiness_by_framework(sota_readiness: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows: dict[str, Mapping[str, Any]] = {}
    for row in sota_readiness.get("framework_rows", ()):
        if isinstance(row, Mapping):
            rows[str(row.get("framework", ""))] = row
    return rows


def _remediation_by_dataset(official_remediation: Mapping[str, Any] | None) -> dict[str, list[Mapping[str, Any]]]:
    if not isinstance(official_remediation, Mapping):
        return {}
    by_dataset: dict[str, list[Mapping[str, Any]]] = {}
    for step in official_remediation.get("steps", ()):
        if not isinstance(step, Mapping):
            continue
        dataset = str(step.get("dataset", ""))
        if not dataset:
            continue
        by_dataset.setdefault(dataset, []).append(step)
    return by_dataset


def _dedupe(values: Sequence[str] | Any) -> list[str]:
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


def _load_json(path: str | Path) -> Mapping[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"artifact must be a JSON object: {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export per-framework algorithm promotion conditions.")
    parser.add_argument("--sota-readiness", required=True)
    parser.add_argument("--official-remediation")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    remediation = _load_json(args.official_remediation) if args.official_remediation else None
    report = build_algorithm_promotion_plan(_load_json(args.sota_readiness), remediation)
    write_algorithm_promotion_plan(report, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
