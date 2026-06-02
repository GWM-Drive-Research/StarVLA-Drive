"""Export the reviewer-facing StarVLA-Drive master plan."""

from __future__ import annotations

import argparse
from pathlib import Path

from starVLA.dataset_plan import DATASET_PLAN, PRIVATE_GATED
from starVLA.external_vla_sources import OPEN_SOURCE_VLA_SOURCES, PENDING_VLA_SOURCES
from starVLA.formal_training_plan import FORMAL_TRAINING_PLAN
from starVLA.formal_training_plan import markdown_table as formal_training_markdown_table
from starVLA.latest_public_source_gate_plan import LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.roadmap_plan import recommended_decision_locks, review_questions

DEFAULT_REVIEW_MASTER_PLAN_PATH = "docs/starvla_drive_review_plan.md"
REVIEW_PACKAGE_SUMMARY_JSON_PATH = "docs/starvla_drive_review_package_summary.json"
REVIEW_PACKAGE_SUMMARY_MD_PATH = "docs/starvla_drive_review_package_summary.md"
REVIEW_ACCEPTANCE_MATRIX_PATH = "docs/starvla_drive_review_acceptance_matrix.md"
REVIEW_HANDOFF_PATH = "docs/starvla_drive_review_handoff.md"
REVIEW_ARTIFACT_INDEX_JSON_PATH = "docs/starvla_drive_review_artifact_index.json"
REVIEW_ARTIFACT_INDEX_MD_PATH = "docs/starvla_drive_review_artifact_index.md"
REVIEW_BRIEF_PATH = "docs/starvla_drive_review_brief.md"
REVIEW_CHECKLIST_PATH = "docs/starvla_drive_review_checklist.md"
GOAL_READINESS_PATH = "docs/starvla_drive_goal_readiness.md"
REVIEW_PACKET_PATH = "docs/starvla_drive_review_packet.md"
REVIEW_DECISIONS_PATH = "docs/starvla_drive_review_decisions.md"
EXECUTION_RUNBOOK_PATH = "docs/starvla_drive_execution_runbook.md"
LOCKED_EXECUTION_RUNBOOK_PATH = "docs/starvla_drive_locked_execution_runbook.md"
FULL_TRAINABILITY_PLAN_PATH = (
    "docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md"
)
TRAINING_LAUNCH_MATRIX_PATH = "docs/starvla_drive_training_launch_matrix.md"
THIRD_PARTY_SOURCES_PATH = "docs/third_party_vla_sources.md"
UPSTREAM_READINESS_PATH = "docs/upstream_reproduction_readiness.md"
DWC_VALIDATION_PATH = "docs/dwc_ppu_validation.md"
NEW_DWC_PENDING_FRAMEWORKS = LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS


def render_review_master_plan() -> str:
    planned_frameworks = len(REPRODUCTION_PLAN)
    public_dataset_count = sum(1 for entry in DATASET_PLAN if entry.priority != PRIVATE_GATED)
    dwc_real_frameworks = planned_frameworks - len(NEW_DWC_PENDING_FRAMEWORKS)
    open_source_sources = len(OPEN_SOURCE_VLA_SOURCES)
    pending_sources = len(PENDING_VLA_SOURCES)
    question_lines = "\n".join(
        f"{idx}. {question}" for idx, question in enumerate(review_questions(), start=1)
    )
    lock_lines = "\n".join(
        f"{entry.key} = {entry.recommended_value}" for entry in recommended_decision_locks()
    )
    snapshot_table = "\n".join(
        (
            _table_row("Surface", "Current State", "Review Meaning"),
            _table_row("---", "---", "---"),
            _table_row(
                "Native layout",
                (
                    "implemented under `starVLA/canonical`, `starVLA/adapters`, "
                    "`starVLA/eval`, `starVLA/tools`, and "
                    "`starVLA/model/framework/reproductions`"
                ),
                "approve this as the public package layout",
            ),
            _table_row(
                "Public fixtures",
                (
                    f"{public_dataset_count} public autonomous-driving fixture families validate "
                    "and train through `manifest_dataset`"
                ),
                "every dataset has a public, non-DWC smoke path",
            ),
            _table_row(
                "Public algorithm rows",
                f"{planned_frameworks} planned trainable reproduction frameworks in the launch matrix",
                "enough coverage for the first open-source framework review",
            ),
            _table_row(
                "Public source audit",
                (
                    f"{open_source_sources} public VLA/WMA sources cloned or represented, "
                    f"{pending_sources} no-public-code entries tracked as pending"
                ),
                "source coverage is broad, but clone is not reproduction",
            ),
            _table_row(
                "DWC real trainability",
                (
                    f"strict artifacts prove {dwc_real_frameworks}/"
                    f"{planned_frameworks} frameworks on real/private rows"
                ),
                "framework trainability is green; dataset-root and metric gates still bound claims",
            ),
            _table_row(
                "Official metrics",
                "NAVSIM reference scoring path is proven; Waymo RFS and Bench2Drive CARLA score remain pending",
                "do not claim benchmark SOTA until per-algorithm metric artifacts exist",
            ),
            _table_row(
                "Faithful reproduction",
                "0 faithful SOTA claims",
                "recipes/checkpoints/official metrics must be reviewed per algorithm",
            ),
        )
    )
    dataset_table = "\n".join(
        (
            _table_row("Tier", "Datasets", "First Acceptance Gate", "Official/Final Gate", "Review Decision"),
            _table_row("---", "---", "---", "---", "---"),
            _table_row(
                "P0",
                "NAVSIM/OpenScene, nuScenes mini",
                "public fixture plus DWC tiny manifest trainability",
                "NAVSIM PDMS/EPDMS for planning; nuScenes open-loop debug only",
                "approve as first trainability surface",
            ),
            _table_row(
                "P1",
                "Waymo E2E/WOD-E2E, Bench2Drive",
                "DWC shard or route conversion with finite CPU/PPU loss",
                "Waymo RFS/export and Bench2Drive CARLA closed-loop score",
                "approve as main cross-dataset comparison surface",
            ),
            _table_row(
                "P2",
                "PandaSet, nuPlan, Argoverse 2, KITTI-360",
                "public fixture and py123d/native tiny gates where standard roots exist",
                "pretraining/open-loop smoke unless trajectory roots are confirmed",
                "keep P2 visible, but do not count AV2/KITTI-360 as trajectory-action ready yet",
            ),
            _table_row(
                "Gated",
                "Alpamayo/Physical-AI style data",
                "license and access review first",
                "NAVSIM transfer plus explanation audit",
                "keep out of public defaults until licensing is clear",
            ),
        )
    )
    formal_training_table = formal_training_markdown_table(FORMAL_TRAINING_PLAN)
    algorithm_table = "\n".join(
        (
            _table_row("Phase", "Scope", "Frameworks", "First Dataset Gate", "Review Boundary"),
            _table_row("---", "---", "---", "---", "---"),
            _table_row(
                "A0",
                "NAVSIM/PDM and TransFuser-style baselines",
                "`DrivingPDMPlanner`, `DrivingTransFuserPlanner`",
                "`dwc-navsim-official`",
                "first official metric wiring, not SOTA claim by itself",
            ),
            _table_row(
                "A1",
                "Direct VLA",
                (
                    "`QwenDrivingTrajectory`, `OpenDriveVLACompat`, `AutoVLACompat`, "
                    "`EvoDriveVLACompat`, `ImpromptuVLACompat`, `ChainFlowVLACompat`"
                ),
                "`dwc-nuscenes-mini-raw`",
                "Qwen-first heavy path; RL/reasoning variants stay behind supervised gates",
            ),
            _table_row(
                "A2",
                "Diffusion planner",
                "`DiffusionLTFPlanner`",
                "`dwc-waymo-e2e-shard`",
                "Waymo export/RFS must be separate from training loss",
            ),
            _table_row(
                "A3",
                "Closed-loop route/action VLA",
                "`UniDriveVLACompat`, `SimLingoCompat`, `MindDriveCompat`",
                "`dwc-bench2drive-route`",
                "CARLA closed-loop score required before Bench2Drive claims",
            ),
            _table_row(
                "A4",
                "Latent/cognitive reasoning",
                "`LaSTVLACompat`, `OneVLCompat`, `ReCogDriveCompat`",
                "`dwc-navsim-official`",
                "reasoning gains require latent ablation and official planning metrics",
            ),
            _table_row(
                "A5",
                "WMA/world-token family",
                (
                    "`DriveWorldVLACompat`, `UniWorldVLACompat`, `CoWorldVLACompat`, "
                    "`DriveVLAW0Compat`, `VGGDriveCompat`, `VLAWorldCompat`, `LVDriveCompat`"
                ),
                "`dwc-nuscenes-mini-raw` and NAVSIM/Waymo/Bench2Drive follow-ups",
                (
                    "world labels are optional canonical fields; no WMA SOTA claim without "
                    "world-target and official metric artifacts"
                ),
            ),
            _table_row(
                "A6",
                "Alpamayo/reasoning VLA",
                "`AlpamayoReasoningCompat`, `ReasoningVLACompat`",
                "`dwc-navsim-official`",
                "explanation quality and planning quality stay separate",
            ),
            _table_row(
                "A7",
                "Emerging backlog",
                (
                    "`MindVLAU1Compat`, `SAMoEVLACompat`, `AutoMoTCompat`, "
                    "`LatentVLACompat`, `StyleVLACompat`"
                ),
                "review lock",
                "tracked, not first-class, unless review changes scope",
            ),
            _table_row(
                "A8",
                "Latest company/university expansion",
                (
                    "Xiaomi, Li Auto, XPENG-affiliated, WAM, DriveMoE, ColaVLA, CoReVLA, "
                    "OpenREAD, AlphaDrive, ReflectDrive, UniWorldVLA, SimLingo, "
                    "ORION, Senna, WiseAD, Drive-JEPA, DriveDreamer-Policy, and source-only rows"
                ),
                "`dwc-company-university-open-source-expansion`",
                (
                    "compatibility and source audit first; faithful reproduction requires "
                    "upstream recipe/checkpoint/metric review"
                ),
            ),
        )
    )
    evidence_table = "\n".join(
        (
            _table_row("Level", "Meaning", "Allowed Claim"),
            _table_row("---", "---", "---"),
            _table_row(
                "`public_fixture_trainable`",
                "public fixture manifest loads and returns finite loss/update",
                "code path works for community smoke",
            ),
            _table_row(
                "`dwc_real_trainable`",
                "mounted real/private rows train on CPU and PPU/CUDA",
                "selected dataset/framework is trainable on real data",
            ),
            _table_row(
                "`official_metric_comparable`",
                "official benchmark artifact is parsed and normalized",
                "row can appear in the unified comparison board",
            ),
            _table_row(
                "`faithful_reproduction_ready`",
                "upstream recipe/checkpoint/config plus official metric artifact are reviewed",
                "faithful reproduction claim is allowed",
            ),
            _table_row(
                "`sota_claim_ready`",
                "faithful reproduction is metric-backed against the declared benchmark split",
                "SOTA or leaderboard claim is allowed",
            ),
        )
    )
    return "\n\n".join(
        (
            "# StarVLA-Drive Review Master Plan",
            "This is the reviewer-facing entrypoint for the native autonomous-driving\n"
            "upgrade. The generated detail packet is `docs/starvla_drive_review_packet.md`;\n"
            "the concise status brief is `docs/starvla_drive_review_brief.md`; the task-by-task\n"
            f"execution plan is `{FULL_TRAINABILITY_PLAN_PATH}`; approved or edited decisions\n"
            "are recorded in `docs/starvla_drive_review_decisions.md`.",
            "## Review Verdict Needed\n\n"
            "Review the plan on four axes:\n\n"
            "1. Native layout: approve autonomous driving as a first-class StarVLA contract,\n"
            "   with no `domains/` or `starVLA/driving/` wrapper package.\n"
            "2. Trainability gates: approve the dataset order and the DWC/PPU acceptance\n"
            "   criteria for public fixtures, real tiny gates, and official benchmark gates.\n"
            "3. Algorithm scope: approve which VLA/WMA families become first-class now and\n"
            "   which cloned upstream sources remain compatibility or source-audit rows.\n"
            "4. Claim boundary: approve that public fixture trainability, DWC trainability,\n"
            "   official metric comparability, and faithful SOTA reproduction are separate\n"
            "   evidence levels.\n\n"
            "The current recommendation is already copied into the implementation lock, but\n"
            "you can change any lock value before broad implementation continues.",
            "## Current Evidence Snapshot\n\n" + snapshot_table,
            "## Generated Sources\n\n"
            "These files are the structured source of truth for the plan:\n\n"
            "- `starVLA/dataset_plan.py`\n"
            "- `starVLA/dwc_gate_plan.py`\n"
            "- `starVLA/gate_execution_plan.py`\n"
            "- `starVLA/native_layout_plan.py`\n"
            "- `starVLA/reproduction_plan.py`\n"
            "- `starVLA/algorithm_coverage_plan.py`\n"
            "- `starVLA/algorithm_execution_plan.py`\n"
            "- `starVLA/evidence_plan.py`\n"
            "- `starVLA/roadmap_plan.py`\n"
            "- `starVLA/traceability_plan.py`\n\n"
            "Do not hand-edit generated tables in the packet; change the structured source\n"
            "and regenerate when the plan changes.",
            "## Dataset Plan\n\n"
            + dataset_table
            + "\n\n"
            "Dataset completion requires all of the following:\n\n"
            "- Manifest validates with no missing required canonical fields.\n"
            "- One batch loads through `manifest_dataset` and `manifest_collate`.\n"
            "- Selected frameworks return finite loss, backward pass, and parameter update.\n"
            "- Private DWC paths remain in env vars or ignored scratch artifacts.\n"
            "- Benchmark claims use official artifact parsers, not fixture smoke metrics.",
            "## Formal Full-Training Plan\n\n"
            "The smoke/tiny gates stay in the dataset and algorithm matrices. The first real long-run "
            "training rows are tracked separately so they cannot be mistaken for fixture readiness or "
            "paper-level SOTA reproduction.\n\n"
            + formal_training_table
            + "\n\n"
            "These rows use environment variables for full train/val manifests and run roots. Public "
            "configs keep fixture paths as defaults; DWC/PPU launchers override those paths at runtime.",
            "## Algorithm Plan\n\n" + algorithm_table,
            "## Review Questions\n\n" + question_lines,
            "## Recommended Lock\n\n```text\n" + lock_lines + "\n```\n\n"
            "Changing these values is allowed, but it changes the execution runbook and the\n"
            "meaning of readiness checks.",
            "## Evidence Levels\n\n"
            + evidence_table
            + "\n\n"
            "The plan intentionally keeps these levels separate. A green loss curve does not\n"
            "promote a row to official benchmark comparability or faithful SOTA reproduction.",
            "## Review Artifacts\n\n"
            f"- `{REVIEW_PACKAGE_SUMMARY_JSON_PATH}`: machine-readable one-command review package summary.\n"
            f"- `{REVIEW_PACKAGE_SUMMARY_MD_PATH}`: human-readable one-command review package summary.\n"
            f"- `{REVIEW_ACCEPTANCE_MATRIX_PATH}`: original-objective acceptance matrix.\n"
            f"- `{REVIEW_HANDOFF_PATH}`: one-page reviewer approval surface.\n"
            f"- `{REVIEW_ARTIFACT_INDEX_JSON_PATH}`: machine-readable review artifact index.\n"
            f"- `{REVIEW_ARTIFACT_INDEX_MD_PATH}`: human-readable review artifact index.\n"
            f"- `{REVIEW_BRIEF_PATH}`: concise status and what is or is not claimed.\n"
            f"- `{REVIEW_CHECKLIST_PATH}`: human review checklist for approval items and non-claims.\n"
            f"- `{GOAL_READINESS_PATH}`: active-goal readiness verdict with current blockers.\n"
            f"- `{REVIEW_PACKET_PATH}`: full generated tables and matrices.\n"
            f"- `{REVIEW_DECISIONS_PATH}`: review lock values and notes.\n"
            f"- `{FULL_TRAINABILITY_PLAN_PATH}`: task-by-task full trainability and algorithm plan.\n"
            f"- `{EXECUTION_RUNBOOK_PATH}`: generated recommended execution preview.\n"
            f"- `{LOCKED_EXECUTION_RUNBOOK_PATH}`: post-lock runbook snapshot.\n"
            f"- `{TRAINING_LAUNCH_MATRIX_PATH}`: dataset/framework launch matrix.\n"
            f"- `{THIRD_PARTY_SOURCES_PATH}`: public upstream source audit.\n"
            f"- `{UPSTREAM_READINESS_PATH}`: faithful-reproduction candidate audit.\n"
            f"- `{DWC_VALIDATION_PATH}`: DWC/PPU evidence and blocker runbook.",
            "## Validation\n\n"
            "Run these before treating the plan as review-ready:\n\n"
            "```bash\n"
            "python3 -m starVLA.tools.export_review_package\n"
            "python3 -m starVLA.tools.review_status\n"
            "python3 -m starVLA.tools.resolve_implementation_plan\n"
            "python3 -m starVLA.tools.export_review_artifact_index\n"
            "python3 -m starVLA.tools.audit_drive_goal_readiness\n"
            "python3 -m starVLA.tools.audit_drive_goal_readiness \\\n"
            "  --review-state outputs/review_evidence/review_state.json \\\n"
            "  --sota-training-matrix outputs/review_evidence/sota_training_matrix.json \\\n"
            "  --implementation-ledger outputs/review_evidence/implementation_evidence_ledger.json \\\n"
            "  --p2-pretraining-trainability \"$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY\"\n"
            "python3 -m starVLA.tools.validate_review_plan --require-lock\n"
            "```\n\n"
            "For code/test verification after plan changes:\n\n"
            "```bash\n"
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest discover tests\n"
            "python3 -m ruff check starVLA/adapters starVLA/canonical starVLA/eval starVLA/tools \\\n"
            "  starVLA/model/framework/base_framework.py starVLA/model/framework/reproductions \\\n"
            "  starVLA/algorithm_coverage_plan.py starVLA/algorithm_execution_plan.py \\\n"
            "  starVLA/external_vla_sources.py starVLA/reproduction_plan.py starVLA/traceability_plan.py \\\n"
            "  tests/model tests/tools tests/adapters tests/canonical tests/dataloader tests/eval\n"
            "```\n\n"
            "Full-repo ruff is intentionally not the review gate yet because legacy robot\n"
            "training modules still contain pre-existing style and import issues unrelated\n"
            "to the native driving plan.",
            "## Approval Checklist\n\n"
            "- [ ] Native folder layout is accepted.\n"
            "- [ ] Dataset gate order is accepted.\n"
            "- [ ] Official metric order is accepted.\n"
            "- [ ] Algorithm execution queue is accepted.\n"
            "- [ ] P2 py123d scope is accepted.\n"
            "- [ ] Claim boundaries are accepted.\n"
            "- [ ] Source-only upstream rows remain source-only until code is released.\n"
            "- [ ] DWC/PPU private paths stay out of committed defaults.",
        )
    )


def _table_row(*columns: object) -> str:
    return "| " + " | ".join(str(column) for column in columns) + " |"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA-Drive review master plan.")
    parser.add_argument(
        "--output",
        default=DEFAULT_REVIEW_MASTER_PLAN_PATH,
        help="Path to write the rendered master plan.",
    )
    args = parser.parse_args(argv)

    Path(args.output).write_text(render_review_master_plan() + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
