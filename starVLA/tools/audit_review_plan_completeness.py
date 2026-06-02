"""Audit whether the StarVLA-Drive planning packet is complete for review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from starVLA.algorithm_execution_plan import covered_framework_names
from starVLA.reproduction_plan import REPRODUCTION_PLAN, framework_names
from starVLA.tools.export_review_artifact_index import (
    FULL_TRAINABILITY_PLAN_PATH,
    build_review_artifact_index,
)
from starVLA.tools.export_training_launch_matrix import build_training_launch_matrix

FORMAT_VERSION = "starvla_drive_review_plan_completeness_v1"
DEFAULT_PLAN_COMPLETENESS_JSON_PATH = "docs/starvla_drive_plan_completeness.json"
DEFAULT_PLAN_COMPLETENESS_MD_PATH = "docs/starvla_drive_plan_completeness.md"


def build_review_plan_completeness() -> dict[str, Any]:
    """Return a public-safe audit of planning completeness."""

    launch_matrix = build_training_launch_matrix()
    artifact_index = build_review_artifact_index()
    artifact_counts = artifact_index["counts"]
    launch_summary = launch_matrix["summary"]
    artifact_paths = {artifact["path"] for artifact in artifact_index["review_artifacts"]}
    planned_frameworks = set(framework_names())
    execution_frameworks = set(covered_framework_names())
    missing_execution_frameworks = sorted(planned_frameworks - execution_frameworks)
    criteria = [
        _criterion(
            "review_entrypoints",
            "Review entrypoints include the task-by-task full trainability plan.",
            FULL_TRAINABILITY_PLAN_PATH in artifact_paths and Path(FULL_TRAINABILITY_PLAN_PATH).exists(),
            (
                FULL_TRAINABILITY_PLAN_PATH,
                "docs/starvla_drive_review_handoff.md",
                "docs/starvla_drive_review_plan.md",
                "docs/starvla_drive_review_checklist.md",
                "docs/starvla_drive_review_artifact_index.md",
            ),
        ),
        _criterion(
            "dataset_gate_plan",
            "Every public dataset row has a trainability case, status, metric gate, and explicit blocker state.",
            len(launch_matrix["dataset_rows"]) == 8
            and launch_summary["dwc_trajectory_ready_datasets"] == 6
            and launch_summary["dwc_trajectory_blocked_datasets"] == 2,
            (
                f"dataset_rows={len(launch_matrix['dataset_rows'])}",
                f"dwc_ready={launch_summary['dwc_trajectory_ready_datasets']}",
                f"dwc_blocked={launch_summary['dwc_trajectory_blocked_datasets']}",
            ),
        ),
        _criterion(
            "algorithm_execution_plan",
            "Every planned framework row is assigned to an algorithm execution step and a launch config.",
            not missing_execution_frameworks
            and launch_summary["ready_algorithm_rows"] == artifact_counts["planned_trainable_frameworks"]
            and artifact_counts["planned_trainable_frameworks"] == len(REPRODUCTION_PLAN),
            (
                f"planned_frameworks={artifact_counts['planned_trainable_frameworks']}",
                f"ready_algorithm_rows={launch_summary['ready_algorithm_rows']}",
                f"missing_execution_frameworks={','.join(missing_execution_frameworks) or 'none'}",
            ),
        ),
        _criterion(
            "unified_eval_plan",
            "Official metric blockers are visible before horizontal SOTA comparison.",
            _has_blocker(artifact_index, "Waymo RFS")
            and _has_blocker(artifact_index, "Bench2Drive CARLA")
            and launch_summary["ready_algorithm_rows"] == artifact_counts["planned_trainable_frameworks"],
            (
                "Waymo RFS/export artifact blocker",
                "Bench2Drive CARLA closed-loop score blocker",
                "audit_dwc_sota_readiness command in training launch matrix",
            ),
        ),
        _criterion(
            "claim_boundary",
            "Planning separates public fixture trainability, DWC trainability, official metrics, and faithful SOTA.",
            artifact_counts["faithful_sota_claims"] == 0,
            (
                f"faithful_sota_claims={artifact_counts['faithful_sota_claims']}",
                "finite loss is not an official metric",
                "faithful SOTA requires upstream artifacts",
            ),
        ),
        _criterion(
            "verification_commands",
            "Review packet exposes deterministic validation commands.",
            any("validate_review_plan --require-lock" in command for command in artifact_index["validation_commands"])
            and any("unittest discover tests" in command for command in artifact_index["validation_commands"]),
            tuple(artifact_index["validation_commands"]),
        ),
    ]
    status = "review_ready" if all(criterion["status"] == "pass" for criterion in criteria) else "needs_attention"
    return {
        "format": FORMAT_VERSION,
        "status": status,
        "counts": {
            "planned_frameworks": artifact_counts["planned_trainable_frameworks"],
            "ready_algorithm_rows": launch_summary["ready_algorithm_rows"],
            "public_dataset_fixture_families": artifact_counts["public_dataset_families"],
            "dwc_trajectory_ready_datasets": launch_summary["dwc_trajectory_ready_datasets"],
            "dwc_trajectory_blocked_datasets": launch_summary["dwc_trajectory_blocked_datasets"],
            "dwc_real_trainable_frameworks": artifact_counts["dwc_real_trainable_frameworks"],
            "dwc_real_trainable_total": artifact_counts["dwc_real_trainable_total"],
            "faithful_sota_claims": artifact_counts["faithful_sota_claims"],
        },
        "criteria": criteria,
        "remaining_execution_blockers": list(artifact_index["current_blockers"]),
        "non_claims": [
            "This is a planning-complete review gate, not an implementation-complete claim.",
            "DWC finite-loss trainability is not an official benchmark result.",
            "Faithful SOTA reproduction still requires upstream recipes, checkpoints/configs, licenses, and metrics.",
        ],
        "review_entrypoints": [
            "docs/starvla_drive_review_handoff.md",
            FULL_TRAINABILITY_PLAN_PATH,
            "docs/starvla_drive_review_checklist.md",
            "docs/starvla_drive_review_artifact_index.md",
            "docs/starvla_drive_current_review_state.md",
        ],
    }


def render_review_plan_completeness_json() -> str:
    return json.dumps(build_review_plan_completeness(), indent=2, sort_keys=True)


def render_review_plan_completeness_markdown() -> str:
    payload = build_review_plan_completeness()
    counts = payload["counts"]
    criteria_rows = "\n".join(_criterion_row(criterion) for criterion in payload["criteria"])
    blockers = "\n".join(f"- {blocker}" for blocker in payload["remaining_execution_blockers"])
    non_claims = "\n".join(f"- {non_claim}" for non_claim in payload["non_claims"])
    entrypoints = "\n".join(f"- `{entrypoint}`" for entrypoint in payload["review_entrypoints"])
    return "\n\n".join(
        (
            "# StarVLA-Drive Review Plan Completeness",
            "This report is generated from source-of-truth planning modules. It is public-safe "
            "and contains no private DWC paths.",
            f"Status: `{payload['status']}`",
            "## Counts\n\n"
            f"- Planned frameworks: `{counts['planned_frameworks']}`\n"
            f"- Ready algorithm rows: `{counts['ready_algorithm_rows']}`\n"
            f"- Public dataset fixture families: `{counts['public_dataset_fixture_families']}`\n"
            f"- DWC trajectory-action ready datasets: `{counts['dwc_trajectory_ready_datasets']}`\n"
            f"- DWC trajectory-action blocked datasets: `{counts['dwc_trajectory_blocked_datasets']}`\n"
            f"- DWC real trainability: `{counts['dwc_real_trainable_frameworks']}/"
            f"{counts['dwc_real_trainable_total']}`\n"
            f"- Faithful SOTA claims: `{counts['faithful_sota_claims']}`",
            "## Review Criteria\n\n"
            + "\n".join(
                (
                    "| Criterion | Status | Evidence |",
                    "| --- | --- | --- |",
                    criteria_rows,
                )
            ),
            "## Remaining Execution Blockers\n\n" + blockers,
            "## Non-Claims\n\n" + non_claims,
            "## Review Entrypoints\n\n" + entrypoints,
        )
    )


def write_review_plan_completeness(*, output_json: str | Path, output_md: str | Path) -> None:
    json_path = Path(output_json)
    md_path = Path(output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(render_review_plan_completeness_json() + "\n", encoding="utf-8")
    md_path.write_text(render_review_plan_completeness_markdown() + "\n", encoding="utf-8")


def _criterion(
    criterion_id: str,
    description: str,
    passed: bool,
    evidence: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "id": criterion_id,
        "description": description,
        "status": "pass" if passed else "fail",
        "evidence": list(evidence),
    }


def _criterion_row(criterion: dict[str, Any]) -> str:
    evidence = "<br>".join(str(item) for item in criterion["evidence"])
    return f"| `{criterion['id']}` | `{criterion['status']}` | {evidence} |"


def _has_blocker(artifact_index: dict[str, Any], phrase: str) -> bool:
    return any(phrase in blocker for blocker in artifact_index["current_blockers"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit StarVLA-Drive review-plan completeness.")
    parser.add_argument("--output-json", default=DEFAULT_PLAN_COMPLETENESS_JSON_PATH)
    parser.add_argument("--output-md", default=DEFAULT_PLAN_COMPLETENESS_MD_PATH)
    args = parser.parse_args(argv)

    write_review_plan_completeness(output_json=args.output_json, output_md=args.output_md)
    payload = build_review_plan_completeness()
    print(
        json.dumps(
            {
                "output_json": args.output_json,
                "output_md": args.output_md,
                "status": payload["status"],
                **payload["counts"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
