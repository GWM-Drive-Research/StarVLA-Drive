"""Export the current StarVLA-Drive review state from source-of-truth plans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from starVLA.latest_public_source_gate_plan import LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS
from starVLA.tools.export_review_artifact_index import build_review_artifact_index
from starVLA.tools.export_training_launch_matrix import build_training_launch_matrix
from starVLA.tools.review_status import build_review_status

FORMAT_VERSION = "starvla_drive_current_review_state_v1"
DEFAULT_CURRENT_REVIEW_STATE_JSON_PATH = "docs/starvla_drive_current_review_state.json"
DEFAULT_CURRENT_REVIEW_STATE_MD_PATH = "docs/starvla_drive_current_review_state.md"


def build_current_review_state() -> dict[str, Any]:
    """Return a public-safe snapshot for review handoff."""

    artifact_index = build_review_artifact_index()
    launch_matrix = build_training_launch_matrix()
    review_status = build_review_status()
    counts = artifact_index["counts"]
    return {
        "format": FORMAT_VERSION,
        "review_status": {
            "review_ready": review_status["review_ready"],
            "implementation_locked": review_status["implementation_locked"],
            "next_action": review_status["next_action"],
            "issues": list(review_status["issues"]),
        },
        "counts": {
            "planned_frameworks": counts["planned_trainable_frameworks"],
            "public_dataset_fixture_families": counts["public_dataset_families"],
            "public_source_rows": counts["public_source_rows"],
            "pending_no_public_code_rows": counts["pending_no_public_code_rows"],
            "dwc_real_trainable_frameworks": counts["dwc_real_trainable_frameworks"],
            "dwc_real_trainable_total": counts["dwc_real_trainable_total"],
            "faithful_sota_claims": counts["faithful_sota_claims"],
            "ready_algorithm_rows": launch_matrix["summary"]["ready_algorithm_rows"],
            "dwc_trajectory_ready_datasets": launch_matrix["summary"]["dwc_trajectory_ready_datasets"],
            "dwc_trajectory_blocked_datasets": launch_matrix["summary"]["dwc_trajectory_blocked_datasets"],
        },
        "latest_public_source_pending_frameworks": list(LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS),
        "dataset_rows": [
            {
                "dataset": row["dataset"],
                "priority": row["priority"],
                "trainability_case_id": row["trainability_case_id"],
                "metric_gate": row["metric_gate"],
                "dwc_trajectory_gate_status": row["dwc_trajectory_gate_status"],
                "dataset_status": row["dataset_status"],
            }
            for row in launch_matrix["dataset_rows"]
        ],
        "source_artifacts": {
            "review_artifact_index": "docs/starvla_drive_review_artifact_index.md",
            "training_launch_matrix": "docs/starvla_drive_training_launch_matrix.md",
            "dwc_validation_runbook": "docs/dwc_ppu_validation.md",
            "third_party_sources": "docs/third_party_vla_sources.md",
            "upstream_reproduction_readiness": "docs/upstream_reproduction_readiness.md",
        },
        "blocking_evidence": artifact_index["current_blockers"],
        "claim_boundary": [
            "Public fixture trainability is not DWC real trainability.",
            "DWC finite-loss trainability is not an official benchmark metric.",
            (
                "Faithful SOTA claims require upstream recipe, checkpoint/config mapping, "
                "license note, and official metrics."
            ),
            "AV2 and KITTI-360 pretraining-only rows do not count as trajectory-action readiness.",
        ],
    }


def render_current_review_state_json() -> str:
    return json.dumps(build_current_review_state(), indent=2, sort_keys=True)


def render_current_review_state_markdown() -> str:
    payload = build_current_review_state()
    status = payload["review_status"]
    counts = payload["counts"]
    pending = "\n".join(f"- `{framework}`" for framework in payload["latest_public_source_pending_frameworks"])
    if not pending:
        pending = "- none"
    datasets = "\n".join(_dataset_row(row) for row in payload["dataset_rows"])
    artifacts = "\n".join(f"- `{path}`" for path in payload["source_artifacts"].values())
    blockers = "\n".join(f"- {item}" for item in payload["blocking_evidence"])
    boundaries = "\n".join(f"- {item}" for item in payload["claim_boundary"])
    return "\n\n".join(
        (
            "# StarVLA-Drive Current Review State",
            "This file is generated from the current StarVLA-Drive source-of-truth plans. "
            "It intentionally contains no private DWC paths.",
            "## Current Verdict\n\n"
            f"- Review ready: `{str(status['review_ready']).lower()}`\n"
            f"- Implementation locked: `{str(status['implementation_locked']).lower()}`\n"
            f"- Next action: `{status['next_action']}`\n"
            f"- Planned frameworks: `{counts['planned_frameworks']}`\n"
            f"- Ready algorithm launch rows: `{counts['ready_algorithm_rows']}/{counts['planned_frameworks']}`\n"
            f"- Public dataset fixture families: `{counts['public_dataset_fixture_families']}`\n"
            f"- Public VLA/WMA source rows: `{counts['public_source_rows']}`\n"
            f"- Pending no-public-code rows: `{counts['pending_no_public_code_rows']}`\n"
            f"- DWC real trainability: `{counts['dwc_real_trainable_frameworks']}/"
            f"{counts['dwc_real_trainable_total']}`\n"
            f"- Faithful SOTA claims: `{counts['faithful_sota_claims']}`\n"
            f"- DWC trajectory-action ready datasets: `{counts['dwc_trajectory_ready_datasets']}`\n"
            f"- DWC trajectory-action blocked datasets: `{counts['dwc_trajectory_blocked_datasets']}`",
            "## Latest DWC Rows Still Required\n\n" + pending,
            "## Dataset Boundary\n\n"
            + "\n".join(
                (
                    "| Dataset | Trainability Case | DWC Trajectory Gate | Metric Gate | Status |",
                    "| --- | --- | --- | --- | --- |",
                    datasets,
                )
            ),
            "## Review Artifacts\n\n" + artifacts,
            "## Blocking Evidence\n\n" + blockers,
            "## Claim Boundary\n\n" + boundaries,
        )
    )


def write_current_review_state(*, output_json: str | Path, output_md: str | Path) -> None:
    json_path = Path(output_json)
    md_path = Path(output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(render_current_review_state_json() + "\n", encoding="utf-8")
    md_path.write_text(render_current_review_state_markdown() + "\n", encoding="utf-8")


def _dataset_row(row: Mapping[str, Any]) -> str:
    return (
        "| "
        f"{_escape(row['dataset'])} | "
        f"`{_escape(row['trainability_case_id'])}` | "
        f"`{_escape(row['dwc_trajectory_gate_status'])}` | "
        f"{_escape(row['metric_gate'])} | "
        f"{_escape(row['dataset_status'])} |"
    )


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA-Drive current review state.")
    parser.add_argument("--output-json", default=DEFAULT_CURRENT_REVIEW_STATE_JSON_PATH)
    parser.add_argument("--output-md", default=DEFAULT_CURRENT_REVIEW_STATE_MD_PATH)
    args = parser.parse_args(argv)

    write_current_review_state(output_json=args.output_json, output_md=args.output_md)
    payload = build_current_review_state()
    print(
        json.dumps(
            {
                "output_json": args.output_json,
                "output_md": args.output_md,
                **payload["counts"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
