"""Export strict standard-SOTA training status for planned driving algorithms.

This matrix is intentionally stricter than the trainability smoke and the
promotion plan. It keeps four evidence surfaces separate:

- command metadata exists;
- DWC launch/trainability evidence exists;
- official metric evidence exists;
- faithful upstream reproduction/SOTA claim evidence exists.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, REPRODUCTION_PLAN, ReproductionPlanEntry
from starVLA.tools.export_training_launch_matrix import build_training_launch_matrix

FORMAT_VERSION = "starvla_sota_training_matrix_v1"
APPROVED_REVIEW_STATUSES = {"approved", "locked"}
VERIFIED_ARTIFACT_STATUSES = {"verified", "approved", "locked"}


def build_sota_training_matrix(
    *,
    sota_readiness: Mapping[str, Any],
    launch_environment: Mapping[str, Any] | None = None,
    algorithm_promotion: Mapping[str, Any] | None = None,
    artifact_registry: Mapping[str, Any] | None = None,
    output_root: str = "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}",
    device: str = "cuda_if_available",
) -> dict[str, Any]:
    """Return one strict training/SOTA status row per planned framework."""

    launch_matrix = build_training_launch_matrix(output_root=output_root, device=device)
    launch_commands = _rows_by_key(launch_matrix, "algorithm_rows", "framework")
    dwc_launch = _rows_by_key(launch_environment, "algorithm_rows", "framework")
    readiness = _rows_by_key(sota_readiness, "framework_rows", "framework")
    promotion = _rows_by_key(algorithm_promotion, "framework_rows", "framework")
    artifacts = _rows_by_key(artifact_registry, "framework_rows", "framework")
    rows = [
        _framework_row(
            entry,
            launch_command=launch_commands.get(entry.framework_name, {}),
            dwc_launch=dwc_launch.get(entry.framework_name, {}),
            readiness=readiness.get(entry.framework_name, {}),
            promotion=promotion.get(entry.framework_name, {}),
            artifact=artifacts.get(entry.framework_name, {}),
        )
        for entry in REPRODUCTION_PLAN
    ]
    return {
        "format": FORMAT_VERSION,
        "summary": _summary(rows),
        "framework_rows": rows,
        "claim_boundary": (
            "standard_sota_training_status=sota_training_ready requires DWC launch readiness, "
            "real trainability, official metric comparability, a verified artifact registry row, "
            "approved_claim_level=official_reproduction, and approved/locked claim review for the "
            "same framework/checkpoint/config. Compatibility training rows are useful but must not "
            "be presented as SOTA reproduction claims."
        ),
    }


def render_markdown_matrix(matrix: Mapping[str, Any]) -> str:
    """Render the strict training matrix as Markdown."""

    summary = matrix["summary"]
    lines = [
        "# StarVLA-Drive Standard SOTA Training Matrix",
        "",
        f"- Frameworks: {summary['frameworks']}",
        f"- DWC launch ready: {summary['dwc_launch_ready']}",
        f"- Real trainable: {summary['real_trainable']}",
        f"- Official metric comparable: {summary['official_metric_comparable']}",
        f"- Official metric pending: {summary['official_metric_pending']}",
        f"- Claim-level pending review: {summary['claim_level_pending_review']}",
        f"- Standard SOTA training ready: {summary['sota_training_ready']}",
        "",
        "| Framework | Dataset | Launch | Trainability | Comparison | Claim | Strict Status | Blockers |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in matrix.get("framework_rows", ()):
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['dwc_launch_status'])}` | "
            f"`{_escape(row['trainability_status'])}` | "
            f"`{_escape(row['comparison_status'])}` | "
            f"`{_escape(row['claim_level'])}` | "
            f"`{_escape(row['standard_sota_training_status'])}` | "
            f"{_inline_code_list(row['blockers'])} |"
        )
    lines.extend(
        (
            "",
            "## Command Surface",
            "",
            "| Framework | DWC Train | DWC Trainability |",
            "| --- | --- | --- |",
        )
    )
    for row in matrix.get("framework_rows", ()):
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"`{_escape(row['dwc_train_command'])}` | "
            f"`{_escape(row['dwc_trainability_command'])}` |"
        )
    lines.extend(("", "## Claim Boundary", "", str(matrix["claim_boundary"])))
    return "\n".join(lines)


def write_sota_training_matrix(
    matrix: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write the strict matrix to JSON and/or Markdown."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(matrix, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_matrix(matrix) + "\n", encoding="utf-8")


def _framework_row(
    entry: ReproductionPlanEntry,
    *,
    launch_command: Mapping[str, Any],
    dwc_launch: Mapping[str, Any],
    readiness: Mapping[str, Any],
    promotion: Mapping[str, Any],
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    command_status = str(launch_command.get("status", "missing_launch_metadata"))
    dwc_launch_status = str(dwc_launch.get("launch_status", "unverified"))
    trainability_status = str(readiness.get("trainability_status", "missing_real_trainability"))
    comparison_status = str(readiness.get("comparison_status", "not_comparable_trainability_missing"))
    sota_claim_status = str(readiness.get("sota_claim_status", "blocked_missing_trainability"))
    promotion_status = str(promotion.get("promotion_status", "unverified"))
    artifact_status = str(artifact.get("artifact_status", "missing"))
    approved_claim_level = str(artifact.get("approved_claim_level", entry.claim_level))
    claim_review_status = str(artifact.get("claim_review_status", "missing"))
    artifact_verified = artifact_status in VERIFIED_ARTIFACT_STATUSES
    claim_review_approved = claim_review_status in APPROVED_REVIEW_STATUSES
    claim_level_ready = approved_claim_level == OFFICIAL_REPRODUCTION
    blockers = _blockers(
        command_status=command_status,
        dwc_launch_status=dwc_launch_status,
        readiness_blockers=_string_list(readiness.get("blockers", ())),
        promotion_status=promotion_status,
        artifact_status=artifact_status,
        artifact_verified=artifact_verified,
        claim_level_ready=claim_level_ready,
        claim_review_approved=claim_review_approved,
    )
    strict_status = _strict_status(
        command_status=command_status,
        dwc_launch_status=dwc_launch_status,
        trainability_status=trainability_status,
        comparison_status=comparison_status,
        sota_claim_status=sota_claim_status,
        claim_level_ready=claim_level_ready,
        claim_review_approved=claim_review_approved,
        artifact_verified=artifact_verified,
    )
    return {
        "framework": entry.framework_name,
        "family": entry.family,
        "dataset": entry.dataset,
        "adapter": entry.adapter,
        "plan_claim_level": entry.claim_level,
        "claim_level": approved_claim_level,
        "artifact_status": artifact_status,
        "claim_review_status": claim_review_status,
        "upstream_reference_url": entry.upstream_reference_url,
        "metric_gate": entry.public_metric_gate,
        "command_status": command_status,
        "dwc_launch_status": dwc_launch_status,
        "trainability_status": trainability_status,
        "comparison_status": comparison_status,
        "sota_claim_status": sota_claim_status,
        "promotion_status": promotion_status,
        "standard_sota_training_status": strict_status,
        "public_train_config": str(launch_command.get("public_train_config", entry.smoke_config)),
        "public_train_command": str(launch_command.get("public_train_command", "")),
        "public_trainability_command": str(launch_command.get("public_trainability_command", "")),
        "dwc_train_command": str(launch_command.get("dwc_train_command", "")),
        "dwc_trainability_command": str(launch_command.get("dwc_trainability_command", "")),
        "next_actions": _dedupe((*_string_list(promotion.get("next_actions", ())), *entry.next_evidence)),
        "blockers": blockers,
    }


def _strict_status(
    *,
    command_status: str,
    dwc_launch_status: str,
    trainability_status: str,
    comparison_status: str,
    sota_claim_status: str,
    claim_level_ready: bool,
    claim_review_approved: bool,
    artifact_verified: bool,
) -> str:
    if command_status != "ready":
        return "blocked_missing_command_metadata"
    if dwc_launch_status.startswith("blocked"):
        return "blocked_dataset_or_trainability"
    if dwc_launch_status == "unverified":
        return "dwc_launch_unverified"
    if trainability_status != "real_trainable":
        return "blocked_missing_real_trainability"
    if comparison_status == "schema_ready_metric_pending":
        return "official_metric_pending"
    if comparison_status == "open_loop_debug_only":
        return "transfer_to_official_metric_required"
    if comparison_status == "trainable_no_official_gate":
        return "no_official_metric_gate"
    if comparison_status != "official_metric_comparable":
        return "official_metric_or_comparison_unverified"
    if not artifact_verified:
        return "reproduction_artifacts_not_verified"
    if not claim_level_ready or not claim_review_approved:
        return "compatibility_training_ready_claim_review_required"
    if sota_claim_status in {"ready", "not_sota_smoke_or_compatibility", "blocked_missing_trainability"}:
        return "sota_training_ready"
    return "faithful_reproduction_evidence_pending"


def _blockers(
    *,
    command_status: str,
    dwc_launch_status: str,
    readiness_blockers: Sequence[str],
    promotion_status: str,
    artifact_status: str,
    artifact_verified: bool,
    claim_level_ready: bool,
    claim_review_approved: bool,
) -> list[str]:
    blockers = [
        blocker
        for blocker in readiness_blockers
        if blocker != "faithful_reproduction_not_claimed"
        or not (artifact_verified and claim_level_ready and claim_review_approved)
    ]
    if command_status != "ready":
        blockers.append(f"command_status:{command_status}")
    if dwc_launch_status != "ready":
        blockers.append(f"dwc_launch_status:{dwc_launch_status}")
    if promotion_status and promotion_status != "unverified":
        blockers.append(f"promotion_status:{promotion_status}")
    if not artifact_verified:
        blockers.append(f"artifact_status:{artifact_status}")
    if not claim_level_ready:
        blockers.append("claim_level_not_official_reproduction")
    if not claim_review_approved:
        blockers.append("claim_review_not_approved")
    return _dedupe(blockers)


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    statuses = [str(row.get("standard_sota_training_status", "")) for row in rows]
    return {
        "frameworks": len(rows),
        "command_ready": sum(row.get("command_status") == "ready" for row in rows),
        "dwc_launch_ready": sum(row.get("dwc_launch_status") == "ready" for row in rows),
        "real_trainable": sum(row.get("trainability_status") == "real_trainable" for row in rows),
        "official_metric_comparable": sum(
            row.get("comparison_status") == "official_metric_comparable" for row in rows
        ),
        "official_metric_pending": statuses.count("official_metric_pending"),
        "claim_level_pending_review": statuses.count("compatibility_training_ready_claim_review_required"),
        "dwc_launch_unverified": statuses.count("dwc_launch_unverified"),
        "dataset_or_trainability_blocked": statuses.count("blocked_dataset_or_trainability")
        + statuses.count("blocked_missing_real_trainability"),
        "sota_training_ready": statuses.count("sota_training_ready"),
    }


def _rows_by_key(payload: Mapping[str, Any] | None, field: str, key: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        return {}
    rows = payload.get(field, ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return {}
    return {
        str(row.get(key, "")): row
        for row in rows
        if isinstance(row, Mapping) and row.get(key)
    }


def _string_list(values: object) -> list[str]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return []
    return [str(value) for value in values if value]


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def _inline_code_list(values: object) -> str:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _load_optional_json(path: str | Path | None) -> Mapping[str, Any] | None:
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"SOTA training matrix artifact must be a JSON object: {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export strict standard-SOTA training matrix.")
    parser.add_argument("--sota-readiness", required=True)
    parser.add_argument("--launch-environment")
    parser.add_argument("--algorithm-promotion")
    parser.add_argument("--artifact-registry")
    parser.add_argument("--output-root", default="${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}")
    parser.add_argument("--device", default="cuda_if_available")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    matrix = build_sota_training_matrix(
        sota_readiness=_load_optional_json(args.sota_readiness) or {},
        launch_environment=_load_optional_json(args.launch_environment),
        algorithm_promotion=_load_optional_json(args.algorithm_promotion),
        artifact_registry=_load_optional_json(args.artifact_registry),
        output_root=args.output_root,
        device=args.device,
    )
    write_sota_training_matrix(matrix, output_json=args.output_json, output_md=args.output_md)
    if not args.output_json and not args.output_md:
        print(json.dumps(matrix, indent=2, sort_keys=True))
    else:
        print(json.dumps(matrix["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
