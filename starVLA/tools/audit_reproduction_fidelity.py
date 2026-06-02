"""Audit faithful reproduction evidence for StarVLA-Drive algorithms.

Trainability and official metrics are necessary but not enough for a SOTA
reproduction claim. This audit keeps the missing reproduction evidence explicit:
upstream revision, recipe/config mapping, checkpoint or training recipe,
official metric artifact for the same config, license note, and human review.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, REPRODUCTION_PLAN, ReproductionPlanEntry

FORMAT_VERSION = "starvla_reproduction_fidelity_audit_v1"
ARTIFACT_REGISTRY_FORMAT = "starvla_reproduction_artifact_registry_v1"
REQUIRED_ARTIFACT_FIELDS = (
    "upstream_revision",
    "recipe_doc",
    "config_mapping",
    "checkpoint_or_training_recipe",
    "official_metric_artifact",
    "license_note",
)
APPROVED_REVIEW_STATUSES = {"approved", "locked"}
VERIFIED_ARTIFACT_STATUSES = {"verified", "approved", "locked"}


def build_reproduction_fidelity_audit(
    *,
    sota_training_matrix: Mapping[str, Any],
    official_gates: Mapping[str, Any],
    artifact_registry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one faithful-reproduction audit row per planned framework."""

    matrix_by_framework = _rows_by_key(sota_training_matrix, "framework_rows", "framework")
    official_by_dataset = _rows_by_key(official_gates, "gates", "dataset")
    artifact_by_framework = _rows_by_key(artifact_registry, "framework_rows", "framework")
    rows = [
        _framework_row(
            entry,
            matrix_row=matrix_by_framework.get(entry.framework_name, {}),
            official_gate=official_by_dataset.get(entry.dataset, {}),
            artifact_row=artifact_by_framework.get(entry.framework_name, {}),
        )
        for entry in REPRODUCTION_PLAN
    ]
    statuses = Counter(row["fidelity_status"] for row in rows)
    return {
        "format": FORMAT_VERSION,
        "artifact_registry_format": ARTIFACT_REGISTRY_FORMAT,
        "summary": {
            "frameworks": len(rows),
            "strict_training_ready": sum(row["strict_training_ready"] for row in rows),
            "official_gate_ready": sum(row["official_gate_ready"] for row in rows),
            "artifact_complete": sum(row["artifact_complete"] for row in rows),
            "claim_review_approved": sum(row["claim_review_approved"] for row in rows),
            "faithful_reproduction_ready": statuses.get("faithful_reproduction_ready", 0),
            "blocked": len(rows) - statuses.get("faithful_reproduction_ready", 0),
        },
        "status_counts": dict(sorted(statuses.items())),
        "required_artifact_fields": list(REQUIRED_ARTIFACT_FIELDS),
        "framework_rows": rows,
        "claim_boundary": (
            "faithful_reproduction_ready requires strict SOTA training readiness, an official "
            "benchmark gate for the dataset, a complete artifact registry row, approved "
            "official_reproduction claim level, and a claim review status in approved/locked. "
            "Compatibility wrappers stay non-SOTA until this audit passes for the same checkpoint/config."
        ),
    }


def render_markdown_audit(report: Mapping[str, Any]) -> str:
    """Render the fidelity audit as Markdown."""

    summary = report["summary"]
    lines = [
        "# StarVLA-Drive Reproduction Fidelity Audit",
        "",
        f"- Frameworks: {summary['frameworks']}",
        f"- Strict training ready: {summary['strict_training_ready']}",
        f"- Official gate ready: {summary['official_gate_ready']}",
        f"- Artifact complete: {summary['artifact_complete']}",
        f"- Claim review approved: {summary['claim_review_approved']}",
        f"- Faithful reproduction ready: {summary['faithful_reproduction_ready']}",
        "",
        "| Framework | Dataset | Fidelity Status | Strict Training | Official Gate | Artifact Complete | Blockers |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report.get("framework_rows", ()):
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['fidelity_status'])}` | "
            f"{'yes' if row['strict_training_ready'] else 'no'} | "
            f"{'yes' if row['official_gate_ready'] else 'no'} | "
            f"{'yes' if row['artifact_complete'] else 'no'} | "
            f"{_inline_code_list(row['blockers'])} |"
        )
    lines.extend(("", "## Claim Boundary", "", str(report["claim_boundary"])))
    return "\n".join(lines)


def write_reproduction_fidelity_audit(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write fidelity audit JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_audit(report) + "\n", encoding="utf-8")


def _framework_row(
    entry: ReproductionPlanEntry,
    *,
    matrix_row: Mapping[str, Any],
    official_gate: Mapping[str, Any],
    artifact_row: Mapping[str, Any],
) -> dict[str, Any]:
    standard_training_status = str(matrix_row.get("standard_sota_training_status", "missing"))
    strict_training_ready = standard_training_status == "sota_training_ready"
    official_gate_ready = bool(official_gate.get("official_claim_ready"))
    missing_artifacts = _missing_artifacts(artifact_row)
    artifact_status = str(artifact_row.get("artifact_status", "missing"))
    artifact_verified = artifact_status in VERIFIED_ARTIFACT_STATUSES
    artifact_complete = not missing_artifacts and artifact_verified
    approved_claim_level = str(artifact_row.get("approved_claim_level", entry.claim_level))
    claim_review_status = str(artifact_row.get("claim_review_status", "missing"))
    claim_level_ready = approved_claim_level == OFFICIAL_REPRODUCTION
    claim_review_approved = claim_review_status in APPROVED_REVIEW_STATUSES
    blockers = _blockers(
        strict_training_ready=strict_training_ready,
        official_gate_ready=official_gate_ready,
        missing_artifacts=missing_artifacts,
        artifact_verified=artifact_verified,
        claim_level_ready=claim_level_ready,
        claim_review_approved=claim_review_approved,
    )
    return {
        "framework": entry.framework_name,
        "family": entry.family,
        "dataset": entry.dataset,
        "current_claim_level": entry.claim_level,
        "approved_claim_level": approved_claim_level,
        "claim_review_status": claim_review_status,
        "artifact_status": artifact_status,
        "standard_sota_training_status": standard_training_status,
        "strict_training_ready": strict_training_ready,
        "trainability_status": str(matrix_row.get("trainability_status", "missing")),
        "comparison_status": str(matrix_row.get("comparison_status", "missing")),
        "official_gate_status": str(official_gate.get("status", "missing")),
        "official_gate_ready": official_gate_ready,
        "official_metric_name": str(official_gate.get("primary_metric_name", "")),
        "official_metric": official_gate.get("primary_metric"),
        "artifact_complete": artifact_complete,
        "claim_level_ready": claim_level_ready,
        "claim_review_approved": claim_review_approved,
        "artifact_fields": _artifact_fields(artifact_row),
        "blockers": blockers,
        "fidelity_status": _fidelity_status(
            strict_training_ready=strict_training_ready,
            official_gate_ready=official_gate_ready,
            artifact_complete=artifact_complete,
            claim_level_ready=claim_level_ready,
            claim_review_approved=claim_review_approved,
        ),
    }


def _fidelity_status(
    *,
    strict_training_ready: bool,
    official_gate_ready: bool,
    artifact_complete: bool,
    claim_level_ready: bool,
    claim_review_approved: bool,
) -> str:
    if not artifact_complete:
        return "blocked_fidelity_artifacts"
    if not official_gate_ready:
        return "blocked_official_metric"
    if not claim_level_ready or not claim_review_approved:
        return "blocked_claim_review"
    if not strict_training_ready:
        return "blocked_strict_training_matrix"
    return "faithful_reproduction_ready"


def _blockers(
    *,
    strict_training_ready: bool,
    official_gate_ready: bool,
    missing_artifacts: Sequence[str],
    artifact_verified: bool,
    claim_level_ready: bool,
    claim_review_approved: bool,
) -> list[str]:
    blockers: list[str] = []
    if not strict_training_ready:
        blockers.append("strict_sota_training_not_ready")
    if not official_gate_ready:
        blockers.append("official_metric_not_ready")
    blockers.extend(f"missing_{field}" for field in missing_artifacts)
    if not missing_artifacts and not artifact_verified:
        blockers.append("artifact_registry_not_verified")
    if not claim_level_ready:
        blockers.append("claim_level_not_official_reproduction")
    if not claim_review_approved:
        blockers.append("claim_review_not_approved")
    return blockers


def _missing_artifacts(row: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(field for field in REQUIRED_ARTIFACT_FIELDS if not str(row.get(field, "")).strip())


def _artifact_fields(row: Mapping[str, Any]) -> dict[str, str]:
    return {field: str(row.get(field, "")) for field in REQUIRED_ARTIFACT_FIELDS}


def _rows_by_key(payload: Mapping[str, Any] | None, field: str, key: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        return {}
    rows = payload.get(field, ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return {}
    return {
        str(row.get(key, "")): row
        for row in rows
        if isinstance(row, Mapping) and str(row.get(key, "")).strip()
    }


def _inline_code_list(values: object) -> str:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _read_json_object(path: str | Path) -> Mapping[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def _read_optional_json_object(path: str | Path | None) -> Mapping[str, Any] | None:
    return _read_json_object(path) if path is not None else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit faithful reproduction evidence for driving algorithms.")
    parser.add_argument("--sota-training-matrix", required=True)
    parser.add_argument("--official-gates", required=True)
    parser.add_argument("--artifact-registry")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    report = build_reproduction_fidelity_audit(
        sota_training_matrix=_read_json_object(args.sota_training_matrix),
        official_gates=_read_json_object(args.official_gates),
        artifact_registry=_read_optional_json_object(args.artifact_registry),
    )
    write_reproduction_fidelity_audit(report, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
