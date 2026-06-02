"""Export a machine-readable index for the StarVLA-Drive review packet."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from starVLA.dataset_plan import DATASET_PLAN, PRIVATE_GATED
from starVLA.external_vla_sources import OPEN_SOURCE_VLA_SOURCES, PENDING_VLA_SOURCES
from starVLA.latest_public_source_gate_plan import LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.roadmap_plan import REVIEW_DECISION_TEMPLATE_PATH, decision_lock_keys, review_decision_impacts
from starVLA.tools.export_latest_source_discovery import (
    DEFAULT_LATEST_SOURCE_DISCOVERY_JSON_PATH,
    DEFAULT_LATEST_SOURCE_DISCOVERY_MD_PATH,
)

FORMAT_VERSION = "starvla_drive_review_artifact_index_v1"
DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH = "docs/starvla_drive_review_artifact_index.json"
DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH = "docs/starvla_drive_review_artifact_index.md"

REVIEW_MASTER_PLAN_PATH = "docs/starvla_drive_review_plan.md"
REVIEW_PACKAGE_SUMMARY_JSON_PATH = "docs/starvla_drive_review_package_summary.json"
REVIEW_PACKAGE_SUMMARY_MD_PATH = "docs/starvla_drive_review_package_summary.md"
REVIEW_ACCEPTANCE_MATRIX_PATH = "docs/starvla_drive_review_acceptance_matrix.md"
REVIEW_HANDOFF_PATH = "docs/starvla_drive_review_handoff.md"
REVIEW_BRIEF_PATH = "docs/starvla_drive_review_brief.md"
REVIEW_CHECKLIST_JSON_PATH = "docs/starvla_drive_review_checklist.json"
REVIEW_CHECKLIST_MD_PATH = "docs/starvla_drive_review_checklist.md"
CURRENT_REVIEW_STATE_JSON_PATH = "docs/starvla_drive_current_review_state.json"
CURRENT_REVIEW_STATE_MD_PATH = "docs/starvla_drive_current_review_state.md"
PLAN_COMPLETENESS_JSON_PATH = "docs/starvla_drive_plan_completeness.json"
PLAN_COMPLETENESS_MD_PATH = "docs/starvla_drive_plan_completeness.md"
GOAL_READINESS_JSON_PATH = "docs/starvla_drive_goal_readiness.json"
GOAL_READINESS_MD_PATH = "docs/starvla_drive_goal_readiness.md"
REVIEW_PACKET_PATH = "docs/starvla_drive_review_packet.md"
REVIEW_DECISIONS_PATH = REVIEW_DECISION_TEMPLATE_PATH
FULL_TRAINABILITY_PLAN_PATH = (
    "docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md"
)
EXECUTION_RUNBOOK_PATH = "docs/starvla_drive_execution_runbook.md"
LOCKED_EXECUTION_RUNBOOK_PATH = "docs/starvla_drive_locked_execution_runbook.md"
TRAINING_LAUNCH_MATRIX_PATH = "docs/starvla_drive_training_launch_matrix.md"
THIRD_PARTY_SOURCES_PATH = "docs/third_party_vla_sources.md"
THIRD_PARTY_SOURCE_FRESHNESS_JSON_PATH = "docs/third_party_vla_source_freshness.json"
THIRD_PARTY_SOURCE_FRESHNESS_MD_PATH = "docs/third_party_vla_source_freshness.md"
LATEST_SOURCE_DISCOVERY_JSON_PATH = DEFAULT_LATEST_SOURCE_DISCOVERY_JSON_PATH
LATEST_SOURCE_DISCOVERY_MD_PATH = DEFAULT_LATEST_SOURCE_DISCOVERY_MD_PATH
UPSTREAM_READINESS_PATH = "docs/upstream_reproduction_readiness.md"
DWC_VALIDATION_PATH = "docs/dwc_ppu_validation.md"
DWC_KNOWN_CANDIDATE_PROBE_JSON_PATH = "docs/dwc_known_candidate_structure_probe.json"
DWC_KNOWN_CANDIDATE_PROBE_MD_PATH = "docs/dwc_known_candidate_structure_probe.md"
P2_DATASET_REMEDIATION_JSON_PATH = "docs/p2_dataset_remediation_plan.json"
P2_DATASET_REMEDIATION_MD_PATH = "docs/p2_dataset_remediation_plan.md"
LATEST_PUBLIC_SOURCE_DWC_GATE_PATH = "outputs/starvla_drive/trainability/latest_public_source_dwc_gate.json"
DWC_LAUNCH_ENVIRONMENT_JSON_PATH = "outputs/starvla_drive/dwc_launch_environment.json"
DWC_LAUNCH_ENVIRONMENT_SH_PATH = "outputs/starvla_drive/dwc_launch_environment.sh"

NEW_DWC_PENDING_FRAMEWORKS = LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS
SOURCE_ONLY_ROWS = ("OpenTau", "DriveFine", "DriveDreamer-Policy")
UNFILLED_LOCK_VALUES = {"", "tbd", "todo", "none", "null"}


@dataclass(frozen=True)
class ReviewArtifact:
    path: str
    role: str
    generator: str
    required_for_review: bool


REVIEW_ARTIFACTS: tuple[ReviewArtifact, ...] = (
    ReviewArtifact(
        DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH,
        "machine-readable index for CI, PR handoff, and release audits",
        "python3 -m starVLA.tools.export_review_artifact_index",
        True,
    ),
    ReviewArtifact(
        DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH,
        "human-readable index for reviewers",
        "python3 -m starVLA.tools.export_review_artifact_index",
        True,
    ),
    ReviewArtifact(
        REVIEW_PACKAGE_SUMMARY_JSON_PATH,
        "machine-readable one-command review package summary",
        "python3 -m starVLA.tools.export_review_package",
        True,
    ),
    ReviewArtifact(
        REVIEW_PACKAGE_SUMMARY_MD_PATH,
        "human-readable one-command review package summary",
        "python3 -m starVLA.tools.export_review_package",
        True,
    ),
    ReviewArtifact(
        REVIEW_ACCEPTANCE_MATRIX_PATH,
        "objective-level acceptance matrix",
        f"python3 -m starVLA.tools.export_review_acceptance_matrix --output {REVIEW_ACCEPTANCE_MATRIX_PATH}",
        True,
    ),
    ReviewArtifact(
        REVIEW_HANDOFF_PATH,
        "one-page approval handoff",
        f"python3 -m starVLA.tools.export_review_handoff --output {REVIEW_HANDOFF_PATH}",
        True,
    ),
    ReviewArtifact(
        REVIEW_MASTER_PLAN_PATH,
        "reviewer-facing master plan",
        f"python3 -m starVLA.tools.export_review_master_plan --output {REVIEW_MASTER_PLAN_PATH}",
        True,
    ),
    ReviewArtifact(
        REVIEW_BRIEF_PATH,
        "concise current evidence state",
        f"python3 -m starVLA.tools.export_review_brief --output {REVIEW_BRIEF_PATH}",
        True,
    ),
    ReviewArtifact(
        REVIEW_CHECKLIST_JSON_PATH,
        "machine-readable human review checklist",
        (
            "python3 -m starVLA.tools.export_review_checklist "
            f"--output-json {REVIEW_CHECKLIST_JSON_PATH} --output-md {REVIEW_CHECKLIST_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        REVIEW_CHECKLIST_MD_PATH,
        "human review checklist with approval items and non-claim boundaries",
        (
            "python3 -m starVLA.tools.export_review_checklist "
            f"--output-json {REVIEW_CHECKLIST_JSON_PATH} --output-md {REVIEW_CHECKLIST_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        CURRENT_REVIEW_STATE_JSON_PATH,
        "machine-readable current review state generated from plan sources",
        (
            "python3 -m starVLA.tools.export_current_review_state "
            f"--output-json {CURRENT_REVIEW_STATE_JSON_PATH} --output-md {CURRENT_REVIEW_STATE_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        CURRENT_REVIEW_STATE_MD_PATH,
        "human-readable current review state and stale-count guard",
        (
            "python3 -m starVLA.tools.export_current_review_state "
            f"--output-json {CURRENT_REVIEW_STATE_JSON_PATH} --output-md {CURRENT_REVIEW_STATE_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        PLAN_COMPLETENESS_JSON_PATH,
        "machine-readable planning completeness gate",
        (
            "python3 -m starVLA.tools.audit_review_plan_completeness "
            f"--output-json {PLAN_COMPLETENESS_JSON_PATH} --output-md {PLAN_COMPLETENESS_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        PLAN_COMPLETENESS_MD_PATH,
        "human-readable planning completeness gate",
        (
            "python3 -m starVLA.tools.audit_review_plan_completeness "
            f"--output-json {PLAN_COMPLETENESS_JSON_PATH} --output-md {PLAN_COMPLETENESS_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        GOAL_READINESS_JSON_PATH,
        "machine-readable active-goal readiness audit",
        (
            "python3 -m starVLA.tools.audit_drive_goal_readiness "
            f"--review-state {CURRENT_REVIEW_STATE_JSON_PATH} --output {GOAL_READINESS_JSON_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        GOAL_READINESS_MD_PATH,
        "human-readable active-goal readiness audit",
        "python3 -m starVLA.tools.export_review_package",
        True,
    ),
    ReviewArtifact(
        REVIEW_PACKET_PATH,
        "full generated dataset, algorithm, gate, evidence, and traceability packet",
        f"python3 -m starVLA.tools.export_review_plan --format markdown --output {REVIEW_PACKET_PATH}",
        True,
    ),
    ReviewArtifact(
        REVIEW_DECISIONS_PATH,
        "review lock values and reviewer notes",
        "edited by reviewer, then checked by python3 -m starVLA.tools.validate_review_plan --require-lock",
        True,
    ),
    ReviewArtifact(
        FULL_TRAINABILITY_PLAN_PATH,
        "task-by-task full trainability, algorithm promotion, and horizontal evaluation plan",
        "maintained as the human-review execution plan before broad DWC/PPU implementation continues",
        True,
    ),
    ReviewArtifact(
        EXECUTION_RUNBOOK_PATH,
        "recommended execution preview",
        (
            "python3 -m starVLA.tools.export_execution_runbook --recommended-preview "
            f"--output {EXECUTION_RUNBOOK_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        LOCKED_EXECUTION_RUNBOOK_PATH,
        "post-lock execution snapshot",
        (
            "python3 -m starVLA.tools.export_execution_runbook "
            f"--decisions {REVIEW_DECISIONS_PATH} --output {LOCKED_EXECUTION_RUNBOOK_PATH}"
        ),
        False,
    ),
    ReviewArtifact(
        TRAINING_LAUNCH_MATRIX_PATH,
        "dataset/framework launch matrix",
        f"python3 -m starVLA.tools.export_training_launch_matrix --output {TRAINING_LAUNCH_MATRIX_PATH}",
        True,
    ),
    ReviewArtifact(
        THIRD_PARTY_SOURCES_PATH,
        "upstream public source audit",
        (
            "python3 -m starVLA.tools.audit_external_vla_sources --require-clones "
            f"--output-json docs/third_party_vla_sources.json --output-md {THIRD_PARTY_SOURCES_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        THIRD_PARTY_SOURCE_FRESHNESS_JSON_PATH,
        "optional network-backed remote HEAD freshness audit for third_party clones",
        (
            "python3 -m starVLA.tools.audit_external_vla_sources --require-clones --check-remote "
            "--remote-timeout 5 "
            f"--output-json {THIRD_PARTY_SOURCE_FRESHNESS_JSON_PATH} "
            f"--output-md {THIRD_PARTY_SOURCE_FRESHNESS_MD_PATH}"
        ),
        False,
    ),
    ReviewArtifact(
        THIRD_PARTY_SOURCE_FRESHNESS_MD_PATH,
        "human-readable remote freshness status for latest public-source sweeps",
        (
            "python3 -m starVLA.tools.audit_external_vla_sources --require-clones --check-remote "
            "--remote-timeout 5 "
            f"--output-json {THIRD_PARTY_SOURCE_FRESHNESS_JSON_PATH} "
            f"--output-md {THIRD_PARTY_SOURCE_FRESHNESS_MD_PATH}"
        ),
        False,
    ),
    ReviewArtifact(
        LATEST_SOURCE_DISCOVERY_JSON_PATH,
        "machine-readable latest company/university source discovery audit",
        (
            "python3 -m starVLA.tools.export_latest_source_discovery "
            f"--output-json {LATEST_SOURCE_DISCOVERY_JSON_PATH} --output-md {LATEST_SOURCE_DISCOVERY_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        LATEST_SOURCE_DISCOVERY_MD_PATH,
        "human-readable latest company/university source discovery audit",
        (
            "python3 -m starVLA.tools.export_latest_source_discovery "
            f"--output-json {LATEST_SOURCE_DISCOVERY_JSON_PATH} --output-md {LATEST_SOURCE_DISCOVERY_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        UPSTREAM_READINESS_PATH,
        "faithful-reproduction readiness audit",
        (
            "python3 -m starVLA.tools.audit_upstream_reproduction_readiness "
            f"--output-json docs/upstream_reproduction_readiness.json --output-md {UPSTREAM_READINESS_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        DWC_VALIDATION_PATH,
        "DWC/PPU evidence and blocker runbook",
        "maintained from DWC/PPU validation artifacts; no private paths in committed defaults",
        True,
    ),
    ReviewArtifact(
        DWC_KNOWN_CANDIDATE_PROBE_JSON_PATH,
        "public-safe structure probe for known AV2/KITTI-360 DWC candidate roots",
        (
            "python3 -m starVLA.tools.probe_dwc_known_candidate_roots --public-safe "
            "--av2-root \"$DWC_AV2_ROOT\" --av2-root \"$DWC_AV2_SEARCH_ROOT\" "
            "--kitti360-root \"$DWC_KITTI360_ROOT\" --kitti360-root \"$DWC_KITTI360_SEARCH_ROOT\" "
            f"--output-json {DWC_KNOWN_CANDIDATE_PROBE_JSON_PATH} "
            f"--output-md {DWC_KNOWN_CANDIDATE_PROBE_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        DWC_KNOWN_CANDIDATE_PROBE_MD_PATH,
        "human-readable confirmation that known DWC candidates are not standard raw layouts",
        (
            "python3 -m starVLA.tools.probe_dwc_known_candidate_roots --public-safe "
            "--av2-root \"$DWC_AV2_ROOT\" --av2-root \"$DWC_AV2_SEARCH_ROOT\" "
            "--kitti360-root \"$DWC_KITTI360_ROOT\" --kitti360-root \"$DWC_KITTI360_SEARCH_ROOT\" "
            f"--output-json {DWC_KNOWN_CANDIDATE_PROBE_JSON_PATH} "
            f"--output-md {DWC_KNOWN_CANDIDATE_PROBE_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        P2_DATASET_REMEDIATION_JSON_PATH,
        "public-safe AV2/KITTI-360 raw-root remediation evidence from the latest DWC audit",
        (
            "python3 -m starVLA.tools.export_p2_dataset_remediation_plan "
            "--dwc-audit \"$STARVLA_DWC_WORKDIR/audits/dwc_gate_inputs_p2_latest.json\" "
            "--public-safe "
            f"--output-json {P2_DATASET_REMEDIATION_JSON_PATH} "
            f"--output-md {P2_DATASET_REMEDIATION_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        P2_DATASET_REMEDIATION_MD_PATH,
        "human-readable P2 raw-root blocker and next-step plan",
        (
            "python3 -m starVLA.tools.export_p2_dataset_remediation_plan "
            "--dwc-audit \"$STARVLA_DWC_WORKDIR/audits/dwc_gate_inputs_p2_latest.json\" "
            "--public-safe "
            f"--output-json {P2_DATASET_REMEDIATION_JSON_PATH} "
            f"--output-md {P2_DATASET_REMEDIATION_MD_PATH}"
        ),
        True,
    ),
    ReviewArtifact(
        LATEST_PUBLIC_SOURCE_DWC_GATE_PATH,
        "strict DWC/PPU trainability artifact for the newest public-source framework rows",
        (
            "python3 -m starVLA.tools.run_latest_public_source_dwc_gate "
            "--device auto --output outputs/starvla_drive/trainability/latest_public_source_dwc_gate.json "
            "--navsim-manifest \"$STARVLA_DWC_NAVSIM_MANIFEST\" "
            "--navsim-root \"$STARVLA_DWC_NAVSIM_ROOT\" "
            "--nuscenes-manifest \"$STARVLA_DWC_NUSCENES_MANIFEST\" "
            "--nuscenes-root \"$STARVLA_DWC_NUSCENES_ROOT\" "
            "--bench2drive-manifest \"$STARVLA_DWC_BENCH2DRIVE_MANIFEST\" "
            "--bench2drive-root \"$STARVLA_DWC_BENCH2DRIVE_ROOT\" "
            "--nuplan-manifest \"$STARVLA_DWC_NUPLAN_MANIFEST\" "
            "--nuplan-root \"$STARVLA_DWC_NUPLAN_ROOT\" "
            "--kitti360-manifest \"$STARVLA_DWC_KITTI360_MANIFEST\" "
            "--kitti360-root \"$STARVLA_DWC_KITTI360_ROOT\""
        ),
        False,
    ),
    ReviewArtifact(
        DWC_LAUNCH_ENVIRONMENT_JSON_PATH,
        "resolved DWC launch environment JSON after real trainability artifacts exist",
        (
            "python3 -m starVLA.tools.resolve_dwc_launch_environment "
            "--trainability-artifact \"$STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE\" "
            f"--output-json {DWC_LAUNCH_ENVIRONMENT_JSON_PATH} "
            f"--output-sh {DWC_LAUNCH_ENVIRONMENT_SH_PATH}"
        ),
        False,
    ),
    ReviewArtifact(
        DWC_LAUNCH_ENVIRONMENT_SH_PATH,
        "copyable DWC launch exports and trainability commands",
        (
            "python3 -m starVLA.tools.resolve_dwc_launch_environment "
            "--trainability-artifact \"$STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE\" "
            f"--output-json {DWC_LAUNCH_ENVIRONMENT_JSON_PATH} "
            f"--output-sh {DWC_LAUNCH_ENVIRONMENT_SH_PATH}"
        ),
        False,
    ),
)


def build_review_artifact_index(decision_path: str | Path = REVIEW_DECISIONS_PATH) -> dict[str, Any]:
    """Return the review artifact index payload."""

    planned_frameworks = len(REPRODUCTION_PLAN)
    dwc_real_frameworks = planned_frameworks - len(NEW_DWC_PENDING_FRAMEWORKS)
    public_dataset_count = sum(1 for entry in DATASET_PLAN if entry.priority != PRIVATE_GATED)
    lock_status = _build_lock_status(Path(decision_path))
    review_ready = True
    return {
        "format": FORMAT_VERSION,
        "review_status": {
            "review_ready": review_ready,
            "implementation_locked": lock_status["implementation_locked"],
            "next_action": _next_action(
                review_ready=review_ready,
                implementation_locked=lock_status["implementation_locked"],
            ),
            "lock_values": lock_status["lock_values"],
            "missing_lock_keys": lock_status["missing_lock_keys"],
            "unfilled_lock_keys": lock_status["unfilled_lock_keys"],
            "invalid_lock_values": lock_status["invalid_lock_values"],
        },
        "counts": {
            "planned_trainable_frameworks": planned_frameworks,
            "public_dataset_families": public_dataset_count,
            "public_source_rows": len(OPEN_SOURCE_VLA_SOURCES),
            "pending_no_public_code_rows": len(PENDING_VLA_SOURCES),
            "dwc_real_trainable_frameworks": dwc_real_frameworks,
            "dwc_real_trainable_total": planned_frameworks,
            "faithful_sota_claims": 0,
        },
        "current_blockers": (
            [f"{framework} needs a fresh DWC/PPU real-data trainability row" for framework in NEW_DWC_PENDING_FRAMEWORKS]
            + [
                "Waymo RFS/export artifact is required before Waymo benchmark comparability",
                "Bench2Drive CARLA closed-loop score is required before Bench2Drive benchmark comparability",
                (
                    "Faithful SOTA claims require upstream recipe, checkpoint/config mapping, license note, "
                    "and official metrics"
                ),
            ]
        ),
        "source_only_rows": list(SOURCE_ONLY_ROWS),
        "non_claims": [
            (
                f"{planned_frameworks}/{planned_frameworks} public fixture trainability is not by itself "
                "DWC real-data evidence"
            ),
            "Cloning a repo into third_party is not faithful reproduction",
            "A finite training loss is not an official metric or SOTA claim",
            "P2 AV2/KITTI-360 pretraining rows are not trajectory-action readiness",
        ],
        "review_artifacts": [asdict(artifact) for artifact in REVIEW_ARTIFACTS],
        "validation_commands": [
            "python3 -m starVLA.tools.export_review_package",
            "python3 -m starVLA.tools.review_status",
            "python3 -m starVLA.tools.resolve_implementation_plan",
            "python3 -m starVLA.tools.audit_drive_goal_readiness",
            (
                "KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_latest_public_source_dwc_gate "
                "--allow-public-fixtures --device cpu "
                "--output outputs/review_evidence/latest_public_source_fixture_gate.json"
            ),
            "python3 -m starVLA.tools.validate_review_plan --require-lock",
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest discover tests",
        ],
        "source_modules": [
            "starVLA/dataset_plan.py",
            "starVLA/dwc_gate_plan.py",
            "starVLA/gate_execution_plan.py",
            "starVLA/native_layout_plan.py",
            "starVLA/reproduction_plan.py",
            "starVLA/algorithm_coverage_plan.py",
            "starVLA/algorithm_execution_plan.py",
            "starVLA/evidence_plan.py",
            "starVLA/external_vla_sources.py",
            "starVLA/latest_source_discovery_plan.py",
            "starVLA/roadmap_plan.py",
            "starVLA/traceability_plan.py",
            "starVLA/tools/export_latest_source_discovery.py",
            "starVLA/tools/export_review_package.py",
            "starVLA/tools/run_latest_public_source_dwc_gate.py",
        ],
    }


def render_review_artifact_index_json(decision_path: str | Path = REVIEW_DECISIONS_PATH) -> str:
    return json.dumps(build_review_artifact_index(decision_path), indent=2, sort_keys=True)


def render_review_artifact_index_markdown(decision_path: str | Path = REVIEW_DECISIONS_PATH) -> str:
    payload = build_review_artifact_index(decision_path)
    status = payload["review_status"]
    counts = payload["counts"]
    artifact_rows = "\n".join(
        _table_row(
            artifact["path"],
            artifact["role"],
            artifact["generator"],
            "yes" if artifact["required_for_review"] else "no",
        )
        for artifact in payload["review_artifacts"]
    )
    blockers = "\n".join(f"- {item}" for item in payload["current_blockers"])
    non_claims = "\n".join(f"- {item}" for item in payload["non_claims"])
    validation_commands = "\n".join(str(command) for command in payload["validation_commands"])
    source_modules = "\n".join(f"- `{path}`" for path in payload["source_modules"])
    return "\n\n".join(
        (
            "# StarVLA-Drive Review Artifact Index",
            "This index is the CI/PR handoff surface for the native autonomous-driving review packet.",
            "## Review Status\n\n"
            f"- `review_ready`: `{str(status['review_ready']).lower()}`\n"
            f"- `implementation_locked`: `{str(status['implementation_locked']).lower()}`\n"
            f"- `next_action`: `{status['next_action']}`",
            "## Counts\n\n"
            f"- Planned trainable frameworks: `{counts['planned_trainable_frameworks']}`\n"
            f"- Public dataset fixture families: `{counts['public_dataset_families']}`\n"
            f"- Public VLA/WMA source rows: `{counts['public_source_rows']}`\n"
            f"- Pending no-public-code rows: `{counts['pending_no_public_code_rows']}`\n"
            f"- DWC real trainability: `{counts['dwc_real_trainable_frameworks']}/"
            f"{counts['dwc_real_trainable_total']}`\n"
            f"- Faithful SOTA claims: `{counts['faithful_sota_claims']}`",
            "## Review Artifacts\n\n"
            + "\n".join(
                (
                    _table_row("Path", "Role", "Generator", "Required"),
                    _table_row("---", "---", "---", "---"),
                    artifact_rows,
                )
            ),
            "## Current Blockers\n\n" + blockers,
            "## Source-Only Rows\n\n" + ", ".join(f"`{row}`" for row in payload["source_only_rows"]),
            "## Non-Claims\n\n" + non_claims,
            "## Validation Commands\n\n```bash\n" + validation_commands + "\n```",
            "## Source Modules\n\n" + source_modules,
        )
    )


def _build_lock_status(decision_path: Path) -> dict[str, Any]:
    lock_values = _parse_lock_values(decision_path)
    allowed_values = _allowed_lock_values()
    missing_lock_keys = [key for key in decision_lock_keys() if key not in lock_values]
    unfilled_lock_keys = [
        key
        for key in decision_lock_keys()
        if key in lock_values and lock_values[key].strip().lower() in UNFILLED_LOCK_VALUES
    ]
    invalid_lock_values = {
        key: value
        for key, value in lock_values.items()
        if key in allowed_values
        and value.strip().lower() not in UNFILLED_LOCK_VALUES
        and value not in allowed_values[key]
    }
    return {
        "implementation_locked": not missing_lock_keys and not unfilled_lock_keys and not invalid_lock_values,
        "lock_values": lock_values,
        "missing_lock_keys": missing_lock_keys,
        "unfilled_lock_keys": unfilled_lock_keys,
        "invalid_lock_values": invalid_lock_values,
    }


def _parse_lock_values(decision_path: Path) -> dict[str, str]:
    if not decision_path.exists():
        return {}
    valid_keys = set(decision_lock_keys())
    lock_values: dict[str, str] = {}
    for raw_line in decision_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if "=" not in line:
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        if key in valid_keys:
            lock_values[key] = value
    return lock_values


def _allowed_lock_values() -> dict[str, tuple[str, ...]]:
    return {
        impact.key: (impact.recommended_value, *impact.alternatives)
        for impact in review_decision_impacts()
    }


def _next_action(*, review_ready: bool, implementation_locked: bool) -> str:
    if not review_ready:
        return "fix_review_packet"
    if not implementation_locked:
        return "fill_implementation_lock"
    return "start_locked_implementation"


def _table_row(*columns: object) -> str:
    return "| " + " | ".join(str(column) for column in columns) + " |"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA-Drive review artifact index.")
    parser.add_argument("--decisions", default=REVIEW_DECISIONS_PATH, help="Path to the review decision file.")
    parser.add_argument(
        "--output-json",
        default=DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH,
        help="Path to write the JSON artifact index.",
    )
    parser.add_argument(
        "--output-md",
        default=DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH,
        help="Path to write the Markdown artifact index.",
    )
    args = parser.parse_args(argv)

    json_path = Path(args.output_json)
    md_path = Path(args.output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(render_review_artifact_index_json(args.decisions) + "\n", encoding="utf-8")
    md_path.write_text(render_review_artifact_index_markdown(args.decisions) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
