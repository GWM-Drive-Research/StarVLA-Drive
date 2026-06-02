"""Export the StarVLA-Drive review acceptance matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

from starVLA.traceability_plan import TRACEABILITY_PLAN, RequirementTraceabilityEntry

DEFAULT_REVIEW_ACCEPTANCE_MATRIX_PATH = "docs/starvla_drive_review_acceptance_matrix.md"


def render_review_acceptance_matrix() -> str:
    rows = [
        "| Requirement | Review Status | Evidence To Inspect | Boundary | Next Action |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in TRACEABILITY_PLAN:
        rows.append(_acceptance_row(entry))
    return "\n\n".join(
        (
            "# StarVLA-Drive Review Acceptance Matrix",
            "This matrix maps the original user objective to review evidence. It is a "
            "planning acceptance surface, not a claim that every DWC/SOTA gate is complete.",
            "\n".join(rows),
            "## Status Legend\n\n"
            "- `ready_for_review`: the plan, public artifacts, and validation commands are present.\n"
            "- `approve_with_blockers_visible`: the architecture is reviewable, but the row has explicit "
            "DWC, official metric, or faithful reproduction blockers.\n"
            "- `after_approval_execution`: work should proceed only after the review lock is accepted.",
            "## Hard Non-Claims\n\n"
            "- `all-trainsets-trainable` is not complete until every planned dataset has real/private "
            "trainability or an explicitly approved fixture-only scope.\n"
            "- `key-vla-algorithms` is not a faithful reproduction claim until upstream recipes, "
            "checkpoints/configs, licenses, and official metrics are reviewed.\n"
            "- `unified-eval-comparison` is not SOTA-ready until NAVSIM, Waymo, Bench2Drive, and "
            "nuScenes official rows are supplied where applicable.",
        )
    )


def _acceptance_row(entry: RequirementTraceabilityEntry) -> str:
    review_status = _review_status(entry.requirement_id)
    evidence = "<br>".join(entry.acceptance_evidence)
    next_action = "<br>".join(entry.next_evidence)
    return (
        "| "
        f"`{entry.requirement_id}`: {entry.user_requirement} | "
        f"`{review_status}` | "
        f"{evidence} | "
        f"{_boundary(entry.requirement_id)} | "
        f"{next_action} |"
    )


def _review_status(requirement_id: str) -> str:
    if requirement_id in {
        "all-trainsets-trainable",
        "key-vla-algorithms",
        "unified-eval-comparison",
        "dwc-ppu-validation",
    }:
        return "approve_with_blockers_visible"
    if requirement_id == "reviewable-planning":
        return "ready_for_review"
    return "ready_for_review"


def _boundary(requirement_id: str) -> str:
    boundaries = {
        "native-autodrive-framework": "Approve native layout and keep wrapper packages out.",
        "all-trainsets-trainable": "Approve gate plan; do not claim full real trainability before blocker rows pass.",
        "key-vla-algorithms": "Approve algorithm coverage; do not claim faithful reproduction before artifact review.",
        "unified-eval-comparison": "Approve unified schema; do not promote smoke rows to official metrics.",
        "reviewable-planning": "Approve or edit locks before broad implementation continues.",
        "dwc-ppu-validation": "Approve DWC/PPU gate design; keep private paths out of committed defaults.",
        "open-source-hygiene": "Approve public hygiene policy and source-only treatment.",
    }
    return boundaries.get(requirement_id, "Review boundary must be stated before approval.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA-Drive review acceptance matrix.")
    parser.add_argument(
        "--output",
        default=DEFAULT_REVIEW_ACCEPTANCE_MATRIX_PATH,
        help="Path to write the rendered acceptance matrix.",
    )
    args = parser.parse_args(argv)

    Path(args.output).write_text(render_review_acceptance_matrix() + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
