"""Export the short StarVLA-Drive reviewer handoff."""

from __future__ import annotations

import argparse
from pathlib import Path

from starVLA.external_vla_sources import OPEN_SOURCE_VLA_SOURCES, PENDING_VLA_SOURCES
from starVLA.latest_public_source_gate_plan import LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.roadmap_plan import recommended_decision_locks

DEFAULT_REVIEW_HANDOFF_PATH = "docs/starvla_drive_review_handoff.md"
REVIEW_ACCEPTANCE_MATRIX_PATH = "docs/starvla_drive_review_acceptance_matrix.md"
REVIEW_ARTIFACT_INDEX_JSON_PATH = "docs/starvla_drive_review_artifact_index.json"
REVIEW_ARTIFACT_INDEX_MD_PATH = "docs/starvla_drive_review_artifact_index.md"
REVIEW_MASTER_PLAN_PATH = "docs/starvla_drive_review_plan.md"
REVIEW_PACKET_PATH = "docs/starvla_drive_review_packet.md"
REVIEW_DECISIONS_PATH = "docs/starvla_drive_review_decisions.md"
REVIEW_RUNBOOK_PATH = "docs/starvla_drive_execution_runbook.md"
FULL_TRAINABILITY_PLAN_PATH = (
    "docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md"
)
TRAINING_LAUNCH_MATRIX_PATH = "docs/starvla_drive_training_launch_matrix.md"
THIRD_PARTY_SOURCES_PATH = "docs/third_party_vla_sources.md"
UPSTREAM_READINESS_PATH = "docs/upstream_reproduction_readiness.md"
DWC_LAUNCH_ENVIRONMENT_JSON_PATH = "outputs/starvla_drive/dwc_launch_environment.json"
DWC_LAUNCH_ENVIRONMENT_SH_PATH = "outputs/starvla_drive/dwc_launch_environment.sh"
NEW_DWC_PENDING_FRAMEWORKS = LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS


def render_review_handoff() -> str:
    planned_frameworks = len(REPRODUCTION_PLAN)
    dwc_real_frameworks = planned_frameworks - len(NEW_DWC_PENDING_FRAMEWORKS)
    open_sources = len(OPEN_SOURCE_VLA_SOURCES)
    pending_sources = len(PENDING_VLA_SOURCES)
    pending_frameworks = ", ".join(f"`{name}`" for name in NEW_DWC_PENDING_FRAMEWORKS) or "none"
    lock_lines = "\n".join(
        f"{entry.key} = {entry.recommended_value}" for entry in recommended_decision_locks()
    )
    return "\n\n".join(
        (
            "# StarVLA-Drive Review Handoff",
            "This is the one-page approval surface. Use it to decide whether the native "
            "autonomous-driving VLA/WMA plan can move from planning into broad DWC/PPU "
            "execution.",
            "## Review Decision\n\n"
            "Approve, edit, or reject these six implementation locks in "
            f"`{REVIEW_DECISIONS_PATH}`:\n\n"
            "```text\n"
            + lock_lines
            + "\n```",
            "## What Approval Means\n\n"
            "- Keep autonomous driving native under `starVLA/`, not under `domains/`.\n"
            "- Treat `CanonicalDrivingWindow + manifest` as the internal training/eval contract.\n"
            "- Use public fixtures for community smoke and DWC/PPU artifacts for real trainability.\n"
            "- Keep NAVSIM, Waymo, Bench2Drive, and nuScenes official metric artifacts separate from loss smokes.\n"
            "- Keep source-only repos source-only until executable upstream code, recipes, and metrics exist.",
            "## Current Scope To Approve\n\n"
            f"- Planned trainable framework rows: `{planned_frameworks}`.\n"
            "- Public autonomous-driving fixture families: `8`.\n"
            f"- Public VLA/WMA source rows: `{open_sources}` cloned or represented, "
            f"`{pending_sources}` pending no-public-code rows.\n"
            f"- Strict DWC real-data proof currently covers `{dwc_real_frameworks}/{planned_frameworks}` "
            "planned frameworks.\n"
            f"- Fresh framework-level DWC/PPU rows still required: {pending_frameworks}.\n"
            "- `OpenTau`, `DriveFine`, and `DriveDreamer-Policy` remain source-only or paper-stub rows.\n"
            "- Waymo RFS, Bench2Drive CARLA score, and faithful SOTA artifacts remain explicit blockers.",
            "## Files To Review In Order\n\n"
            f"1. `{REVIEW_ACCEPTANCE_MATRIX_PATH}`: original-objective acceptance matrix.\n"
            f"2. `{REVIEW_ARTIFACT_INDEX_JSON_PATH}` and `{REVIEW_ARTIFACT_INDEX_MD_PATH}`: "
            "machine-readable and human-readable review artifact index.\n"
            f"3. `{REVIEW_MASTER_PLAN_PATH}`: human review entrypoint and evidence levels.\n"
            f"4. `{FULL_TRAINABILITY_PLAN_PATH}`: task-by-task execution plan for full trainability, "
            "algorithm promotion, and horizontal evaluation.\n"
            f"5. `{REVIEW_PACKET_PATH}`: generated full dataset, algorithm, gate, evidence, and traceability tables.\n"
            f"6. `{REVIEW_DECISIONS_PATH}`: lock values to approve or edit.\n"
            f"7. `{REVIEW_RUNBOOK_PATH}`: execution queue after approval.\n"
            f"8. `{TRAINING_LAUNCH_MATRIX_PATH}`: dataset/framework command matrix.\n"
            f"9. `{THIRD_PARTY_SOURCES_PATH}` and `{UPSTREAM_READINESS_PATH}`: upstream source and "
            "reproduction readiness audits.",
            "## First Execution Queue After Approval\n\n"
            "1. Refresh public fixture trainability and unified smoke leaderboard.\n"
            "2. Run/refresh DWC nuScenes-mini, NAVSIM, Waymo E2E, and Bench2Drive gates.\n"
            "3. Run the latest public-source DWC gate, then generate "
            f"`{DWC_LAUNCH_ENVIRONMENT_JSON_PATH}` and `{DWC_LAUNCH_ENVIRONMENT_SH_PATH}` with "
            "`starVLA.tools.resolve_dwc_launch_environment`.\n"
            "4. Keep AV2 and KITTI-360 blocked until standard trajectory-action roots are available.\n"
            "5. Promote official metrics only through NAVSIM PDMS/EPDMS, Waymo RFS/export, and "
            "Bench2Drive CARLA artifacts.\n"
            "6. Fill reproduction dossiers only when upstream recipe, checkpoint/config mapping, "
            "license note, and official metrics are available.",
            "## Validation Before Approval\n\n"
            "```bash\n"
            "python3 -m starVLA.tools.export_review_package\n"
            "python3 -m starVLA.tools.review_status\n"
            "python3 -m starVLA.tools.resolve_implementation_plan\n"
            "python3 -m starVLA.tools.export_review_artifact_index\n"
            "python3 -m starVLA.tools.validate_review_plan --require-lock\n"
            "```\n\n"
            "Expected status: `review_ready=true`, `implementation_locked=true`, "
            "`next_action=start_locked_implementation`.",
            "## Non-Claims\n\n"
            f"- `{planned_frameworks}/{planned_frameworks}` public fixture trainability is not by itself "
            "DWC real-data evidence.\n"
            "- Cloning a repo into `third_party/` is not faithful reproduction.\n"
            "- A finite training loss is not an official metric or SOTA claim.\n"
            "- P2 AV2/KITTI-360 pretraining rows are not trajectory-action readiness.",
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA-Drive reviewer handoff.")
    parser.add_argument(
        "--output",
        default=DEFAULT_REVIEW_HANDOFF_PATH,
        help="Path to write the rendered handoff.",
    )
    args = parser.parse_args(argv)

    Path(args.output).write_text(render_review_handoff() + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
