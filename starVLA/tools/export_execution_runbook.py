"""Export a StarVLA-Drive implementation execution runbook."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from starVLA.tools.resolve_implementation_plan import (
    DEFAULT_BRIEF_PATH,
    DEFAULT_DECISION_PATH,
    DEFAULT_MASTER_PLAN_PATH,
    DEFAULT_PACKET_PATH,
    DEFAULT_README_PATH,
    build_default_locked_implementation_plan,
    build_implementation_plan,
)

DEFAULT_EXECUTION_RUNBOOK_PATH = "docs/starvla_drive_execution_runbook.md"


def render_execution_runbook(
    *,
    use_recommended_preview: bool = False,
    packet_path: Path | str = DEFAULT_PACKET_PATH,
    decision_path: Path | str = DEFAULT_DECISION_PATH,
    master_plan_path: Path | str = DEFAULT_MASTER_PLAN_PATH,
    brief_path: Path | str = DEFAULT_BRIEF_PATH,
    readme_path: Path | str = DEFAULT_README_PATH,
) -> str:
    plan = (
        build_default_locked_implementation_plan()
        if use_recommended_preview
        else build_implementation_plan(
            packet_path=packet_path,
            decision_path=decision_path,
            master_plan_path=master_plan_path,
            brief_path=brief_path,
            readme_path=readme_path,
        )
    )
    if not plan["implementation_locked"]:
        return "\n\n".join(
            (
                "# StarVLA-Drive Execution Runbook",
                "Status: not implementation-locked",
                "The review packet is ready, but execution is intentionally blocked until "
                "`docs/starvla_drive_review_decisions.md` has approved `Implementation Lock` values.",
                f"Next action: `{plan['next_action']}`",
            )
        )

    status_line = (
        "Status: recommended preview"
        if use_recommended_preview
        else "Status: implementation-locked"
    )
    preview_note = (
        "This runbook does not fill `docs/starvla_drive_review_decisions.md`."
        if use_recommended_preview
        else "This runbook is generated from the current locked review decisions."
    )
    return "\n\n".join(
        (
            "# StarVLA-Drive Execution Runbook",
            status_line,
            preview_note,
            "## Queue Summary\n\n" + _queue_summary(plan),
            "## Decision Notes\n\n" + _bullet_lines(plan["decision_notes"]),
            "## Active Dataset Gates\n\n" + _step_section(plan["active_gate_steps"]),
            "## Active Algorithm Steps\n\n" + _step_section(plan["active_algorithm_steps"]),
            "## Completed Algorithm Steps\n\n" + _step_section(plan.get("completed_algorithm_steps", [])),
            "## Active Evidence Contracts\n\n" + _evidence_section(plan["active_evidence_contracts"]),
            "## Completed Evidence Contracts\n\n" + _evidence_section(plan.get("completed_evidence_contracts", [])),
            "## Implementation Evidence Ledger\n\n" + _ledger_section(),
            "## Backlog\n\n"
            + "Dataset gates:\n"
            + _step_id_lines(plan["backlog_gate_steps"])
            + "\n\nAlgorithm steps:\n"
            + _step_id_lines(plan["backlog_algorithm_steps"])
            + "\n\nEvidence contracts:\n"
            + _evidence_id_lines(plan["backlog_evidence_contracts"]),
        )
    )


def _ledger_section() -> str:
    return "\n".join(
        (
            "For local public review evidence, run the one-command bundle first:",
            "",
            "```bash",
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.build_review_evidence_bundle \\",
            "  --output-dir outputs/review_evidence",
            "```",
            "",
            "To refresh only the algorithm-to-dataset traceability table, run:",
            "",
            "```bash",
            "python3 -m starVLA.tools.audit_algorithm_dataset_traceability \\",
            "  --output-json outputs/review_evidence/algorithm_dataset_traceability.json \\",
            "  --output-md outputs/review_evidence/algorithm_dataset_traceability.md",
            "```",
            "",
            "To refresh the runnable dataset/framework launch matrix, run:",
            "",
            "```bash",
            "python3 -m starVLA.tools.export_training_launch_matrix \\",
            "  --output-json outputs/review_evidence/training_launch_matrix.json \\",
            "  --output-md outputs/review_evidence/training_launch_matrix.md",
            "```",
            "",
            "Before interpreting the newest public-source rows as real-data trainable, run their "
            "strict DWC/PPU gate. This command covers the current 27-row latest-source slice "
            "across NAVSIM/OpenScene, nuScenes mini, Bench2Drive, nuPlan, and KITTI-360:",
            "",
            "```bash",
            "python3 -m starVLA.tools.run_latest_public_source_dwc_gate \\",
            "  --device auto \\",
            "  --navsim-manifest \"$STARVLA_DWC_NAVSIM_MANIFEST\" \\",
            "  --navsim-root \"$STARVLA_DWC_NAVSIM_ROOT\" \\",
            "  --nuscenes-manifest \"$STARVLA_DWC_NUSCENES_MANIFEST\" \\",
            "  --nuscenes-root \"$STARVLA_DWC_NUSCENES_ROOT\" \\",
            "  --bench2drive-manifest \"$STARVLA_DWC_BENCH2DRIVE_MANIFEST\" \\",
            "  --bench2drive-root \"$STARVLA_DWC_BENCH2DRIVE_ROOT\" \\",
            "  --nuplan-manifest \"$STARVLA_DWC_NUPLAN_MANIFEST\" \\",
            "  --nuplan-root \"$STARVLA_DWC_NUPLAN_ROOT\" \\",
            "  --kitti360-manifest \"$STARVLA_DWC_KITTI360_MANIFEST\" \\",
            "  --kitti360-root \"$STARVLA_DWC_KITTI360_ROOT\" \\",
            "  --output \"$STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE\"",
            "```",
            "",
            "For local review only, the same gate can be run on public fixtures. That artifact must "
            "not be counted as DWC real trainability:",
            "",
            "```bash",
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_latest_public_source_dwc_gate \\",
            "  --allow-public-fixtures \\",
            "  --device cpu \\",
            "  --output outputs/review_evidence/latest_public_source_fixture_gate.json",
            "```",
            "",
            "After DWC trainability artifacts exist, resolve their manifest paths into launch-matrix env exports:",
            "",
            "```bash",
            "python3 -m starVLA.tools.resolve_dwc_launch_environment \\",
            "  --trainability-artifact \"$STARVLA_TRAINABILITY_ARTIFACT\" \\",
            "  --readiness-artifact \"$STARVLA_DWC_SOTA_READINESS_JSON\" \\",
            "  --dwc-audit-artifact \"$STARVLA_DWC_AUDIT_ARTIFACT\" \\",
            "  --output-json outputs/review_evidence/dwc_launch_environment.json \\",
            "  --output-sh outputs/review_evidence/dwc_launch_environment.sh",
            "```",
            "",
            "Run this after each DWC/PPU gate or official benchmark artifact is produced:",
            "",
            "```bash",
            "python3 -m starVLA.tools.implementation_evidence_ledger \\",
            "  --trainability-artifact \"$STARVLA_TRAINABILITY_ARTIFACT\" \\",
            "  --leaderboard-artifact \"$STARVLA_LEADERBOARD_ARTIFACT\" \\",
            "  --official-gates-artifact \"$STARVLA_OFFICIAL_GATES_ARTIFACT\" \\",
            "  --required-trainability-scope real_or_private_scratch \\",
            "  --output-json \"$STARVLA_IMPLEMENTATION_LEDGER_JSON\" \\",
            "  --output-md \"$STARVLA_IMPLEMENTATION_LEDGER_MD\"",
            "```",
            "",
            "Normalize official Waymo RFS scorer JSON before passing it to gates:",
            "",
            "```bash",
            "python3 -m starVLA.eval.waymo_rfs_artifact \"$WAYMO_RFS_RAW_JSON\" \\",
            "  --split \"${WAYMO_E2E_SPLIT:-unknown}\" \\",
            "  --claim-scope official \\",
            "  --output \"$WAYMO_RFS_ARTIFACT\"",
            "```",
            "",
            "Before interpreting missing SOTA rows, refresh the external official-blocker preflight:",
            "",
            "```bash",
            "python3 -m starVLA.tools.audit_official_blockers \\",
            "  --navsim-metrics \"$NAVSIM_METRICS_ARTIFACT\" \\",
            "  --waymo-rfs \"$WAYMO_RFS_ARTIFACT\" \\",
            "  --waymo-submission \"$WAYMO_SUBMISSION_ARTIFACT\" \\",
            "  --bench2drive-score \"$BENCH2DRIVE_SCORE_ARTIFACT\" \\",
            "  --bench2drive-control-export \"$BENCH2DRIVE_CONTROL_EXPORT\" \\",
            "  --output-json \"$STARVLA_OFFICIAL_BLOCKERS_JSON\" \\",
            "  --output-md \"$STARVLA_OFFICIAL_BLOCKERS_MD\"",
            "```",
            "",
            "Turn those blocker rows into an ordered remediation queue:",
            "",
            "```bash",
            "python3 -m starVLA.tools.export_official_remediation_plan \\",
            "  --official-blockers \"$STARVLA_OFFICIAL_BLOCKERS_JSON\" \\",
            "  --output-json \"$STARVLA_OFFICIAL_REMEDIATION_JSON\" \\",
            "  --output-md \"$STARVLA_OFFICIAL_REMEDIATION_MD\"",
            "```",
            "",
            "For AV2/KITTI-360 specifically, export the P2 raw-root remediation plan:",
            "",
            "```bash",
            "python3 -m starVLA.tools.export_p2_dataset_remediation_plan \\",
            "  --dwc-audit \"$STARVLA_DWC_AUDIT_ARTIFACT\" \\",
            "  --output-json \"$STARVLA_P2_REMEDIATION_JSON\" \\",
            "  --output-md \"$STARVLA_P2_REMEDIATION_MD\"",
            "```",
            "",
            "If the real-data proof spans multiple dataset or third-party expansion artifacts, group them "
            "into one trainability index before running the readiness audits:",
            "",
            "```bash",
            "python3 -m starVLA.tools.build_trainability_artifact_index \\",
            "  --trainability-artifact \"$STARVLA_REAL_P0_P1_TRAINABILITY\" \\",
            "  --trainability-artifact \"$STARVLA_REAL_NAVSIM_TRAINABILITY\" \\",
            "  --trainability-artifact \"$STARVLA_REAL_NUPLAN_TRAINABILITY\" \\",
            "  --trainability-artifact \"$STARVLA_REAL_PANDASET_TRAINABILITY\" \\",
            "  --trainability-artifact \"$STARVLA_THIRD_PARTY_NAVSIM_CPU_TRAINABILITY\" \\",
            "  --trainability-artifact \"$STARVLA_THIRD_PARTY_NAVSIM_CUDA_TRAINABILITY\" \\",
            "  --trainability-artifact \"$STARVLA_THIRD_PARTY_NUSCENES_CPU_TRAINABILITY\" \\",
            "  --trainability-artifact \"$STARVLA_THIRD_PARTY_NUSCENES_CUDA_TRAINABILITY\" \\",
            "  --trainability-artifact \"$STARVLA_THIRD_PARTY_BENCH2DRIVE_CPU_TRAINABILITY\" \\",
            "  --trainability-artifact \"$STARVLA_THIRD_PARTY_BENCH2DRIVE_CUDA_TRAINABILITY\" \\",
            "  --trainability-artifact \"$STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE\" \\",
            "  --require-exists \\",
            "  --description \"strict DWC real-manifest plus third-party VLA expansion artifacts\" \\",
            "  --output \"$STARVLA_TRAINABILITY_ARTIFACT\"",
            "```",
            "",
            "Then build the dataset x algorithm x metric SOTA-readiness matrix:",
            "",
            "```bash",
            "python3 -m starVLA.tools.audit_dwc_sota_readiness \\",
            "  --trainability-artifact \"$STARVLA_TRAINABILITY_ARTIFACT\" \\",
            "  --leaderboard-artifact \"$STARVLA_LEADERBOARD_ARTIFACT\" \\",
            "  --official-gates-artifact \"$STARVLA_OFFICIAL_GATES_ARTIFACT\" \\",
            "  --dwc-audit-artifact \"$STARVLA_DWC_AUDIT_ARTIFACT\" \\",
            "  --official-blockers-artifact \"$STARVLA_OFFICIAL_BLOCKERS_JSON\" \\",
            "  --required-trainability-scope real_or_private_scratch \\",
            "  --output-json \"$STARVLA_DWC_SOTA_READINESS_JSON\" \\",
            "  --output-md \"$STARVLA_DWC_SOTA_READINESS_MD\"",
            "```",
            "",
            "Finally bind the readiness/remediation evidence back to each algorithm entry:",
            "",
            "```bash",
            "python3 -m starVLA.tools.export_algorithm_promotion_plan \\",
            "  --sota-readiness \"$STARVLA_DWC_SOTA_READINESS_JSON\" \\",
            "  --official-remediation \"$STARVLA_OFFICIAL_REMEDIATION_JSON\" \\",
            "  --output-json \"$STARVLA_ALGORITHM_PROMOTION_JSON\" \\",
            "  --output-md \"$STARVLA_ALGORITHM_PROMOTION_MD\"",
            "```",
            "",
            "Export per-framework reproduction review dossiers before filling any artifact overrides. "
            "The generated template is conservative and must remain planned/pending until a reviewer "
            "has verified the upstream recipe, metric artifact, license note, and claim level:",
            "",
            "```bash",
            "python3 -m starVLA.tools.export_reproduction_review_dossier \\",
            "  --output-dir \"${STARVLA_REPRODUCTION_DOSSIER_DIR:-docs/reproductions}\" \\",
            "  --output-json "
            "\"${STARVLA_REPRODUCTION_DOSSIER_JSON:-docs/reproductions/reproduction_review_dossier.json}\"",
            "```",
            "",
            "After one framework has a reviewed upstream revision, recipe doc, official metric artifact, "
            "and license note, build a single-row verified candidate bundle. This writes the verified "
            "recipe, override, validation, registry, strict matrix, fidelity audit, and optional DWC "
            "confirmation without promoting unrelated algorithms:",
            "",
            "```bash",
            "python3 -m starVLA.tools.build_reproduction_candidate_bundle \\",
            "  --framework \"$STARVLA_REPRODUCTION_FRAMEWORK\" \\",
            "  --output-dir \"$STARVLA_REPRODUCTION_CANDIDATE_DIR\" \\",
            "  --repo-root \"$STARVLA_REPO\" \\",
            "  --upstream-revision \"$STARVLA_UPSTREAM_REVISION\" \\",
            "  --recipe-doc \"$STARVLA_REPRODUCTION_RECIPE_DOC\" \\",
            "  --official-metric-artifact \"$STARVLA_OFFICIAL_METRIC_ARTIFACT\" \\",
            "  --license-note \"$STARVLA_LICENSE_NOTE\" \\",
            "  --config-mapping \"$STARVLA_REPRODUCTION_CONFIG\" \\",
            "  --sota-readiness \"$STARVLA_DWC_SOTA_READINESS_JSON\" \\",
            "  --launch-environment \"$STARVLA_DWC_LAUNCH_ENV_JSON\" \\",
            "  --algorithm-promotion \"$STARVLA_ALGORITHM_PROMOTION_JSON\" \\",
            "  --official-gates \"$STARVLA_OFFICIAL_GATES_ARTIFACT\" \\",
            "  --leaderboard \"$STARVLA_LEADERBOARD_ARTIFACT\" \\",
            "  --goal-readiness \"$STARVLA_GOAL_READINESS_JSON\" \\",
            "  --p2-pretraining-trainability \"$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY\"",
            "```",
            "",
            "Validate reproduction artifact overrides before feeding them into the registry. "
            "Use `--require-ready` only when every row in the supplied overrides must be fully "
            "verified for a release claim:",
            "",
            "```bash",
            "python3 -m starVLA.tools.validate_reproduction_artifact_overrides \\",
            "  --overrides \"$STARVLA_REPRODUCTION_ARTIFACT_OVERRIDES_JSON\" \\",
            "  --output-json \"$STARVLA_REPRODUCTION_ARTIFACT_OVERRIDES_VALIDATION_JSON\" \\",
            "  --output-md \"$STARVLA_REPRODUCTION_ARTIFACT_OVERRIDES_VALIDATION_MD\"",
            "```",
            "",
            "Export the reproduction artifact registry. The default registry is planned/pending only; "
            "use overrides only for framework rows whose upstream revision, recipe, checkpoint/metric "
            "artifact, license note, and claim review are actually verified:",
            "",
            "```bash",
            "python3 -m starVLA.tools.export_reproduction_artifact_registry \\",
            "  --overrides \"$STARVLA_REPRODUCTION_ARTIFACT_OVERRIDES_JSON\" \\",
            "  --output-json \"$STARVLA_REPRODUCTION_ARTIFACT_REGISTRY_JSON\" \\",
            "  --output-md \"$STARVLA_REPRODUCTION_ARTIFACT_REGISTRY_MD\"",
            "```",
            "",
            "Then export the strict standard-SOTA training matrix. This is the surface to inspect before "
            "claiming that a trainable compatibility row is a faithful SOTA reproduction:",
            "",
            "```bash",
            "python3 -m starVLA.tools.export_sota_training_matrix \\",
            "  --sota-readiness \"$STARVLA_DWC_SOTA_READINESS_JSON\" \\",
            "  --launch-environment \"$STARVLA_DWC_LAUNCH_ENV_JSON\" \\",
            "  --algorithm-promotion \"$STARVLA_ALGORITHM_PROMOTION_JSON\" \\",
            "  --artifact-registry \"$STARVLA_REPRODUCTION_ARTIFACT_REGISTRY_JSON\" \\",
            "  --output-json \"$STARVLA_SOTA_TRAINING_MATRIX_JSON\" \\",
            "  --output-md \"$STARVLA_SOTA_TRAINING_MATRIX_MD\"",
            "```",
            "",
            "Audit faithful reproduction evidence before changing any compatibility row into a SOTA claim:",
            "",
            "```bash",
            "python3 -m starVLA.tools.audit_reproduction_fidelity \\",
            "  --sota-training-matrix \"$STARVLA_SOTA_TRAINING_MATRIX_JSON\" \\",
            "  --official-gates \"$STARVLA_OFFICIAL_GATES_ARTIFACT\" \\",
            "  --artifact-registry \"$STARVLA_REPRODUCTION_ARTIFACT_REGISTRY_JSON\" \\",
            "  --output-json \"$STARVLA_REPRODUCTION_FIDELITY_JSON\" \\",
            "  --output-md \"$STARVLA_REPRODUCTION_FIDELITY_MD\"",
            "```",
            "",
            "Use the ledger, SOTA-readiness matrix, and strict SOTA training matrix as the cross-dataset "
            "readiness surfaces. They keep finite-loss trainability, algorithm traceability, official "
            "metric readiness, horizontal comparison status, and pending SOTA claim boundaries separate.",
            "",
            "Refresh the objective-level audit with all current review evidence before asking for final review:",
            "",
            "```bash",
            "python3 -m starVLA.tools.audit_drive_goal_readiness \\",
            "  --review-state \"$STARVLA_REVIEW_STATE_JSON\" \\",
            "  --sota-training-matrix \"$STARVLA_SOTA_TRAINING_MATRIX_JSON\" \\",
            "  --implementation-ledger \"$STARVLA_IMPLEMENTATION_LEDGER_JSON\" \\",
            "  --p2-pretraining-trainability \"$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY\" \\",
            "  --output \"$STARVLA_GOAL_READINESS_JSON\"",
            "```",
            "",
            "Run the final DWC confirmation gate before any public claim that every standard SOTA row "
            "is trainable and horizontally comparable:",
            "",
            "```bash",
            "python3 -m starVLA.tools.confirm_dwc_sota_suite \\",
            "  --sota-training-matrix \"$STARVLA_SOTA_TRAINING_MATRIX_JSON\" \\",
            "  --leaderboard \"$STARVLA_LEADERBOARD_ARTIFACT\" \\",
            "  --official-gates \"$STARVLA_OFFICIAL_GATES_ARTIFACT\" \\",
            "  --reproduction-fidelity \"$STARVLA_REPRODUCTION_FIDELITY_JSON\" \\",
            "  --goal-readiness \"$STARVLA_GOAL_READINESS_JSON\" \\",
            "  --p2-pretraining-trainability \"$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY\" \\",
            "  --output-json \"$STARVLA_DWC_SOTA_SUITE_CONFIRMATION_JSON\" \\",
            "  --output-md \"$STARVLA_DWC_SOTA_SUITE_CONFIRMATION_MD\"",
            "```",
        )
    )


def _queue_summary(plan: dict[str, Any]) -> str:
    return "\n".join(
        (
            f"- Active dataset gates: {len(plan['active_gate_steps'])}",
            f"- Active algorithm steps: {len(plan['active_algorithm_steps'])}",
            f"- Completed algorithm steps outside active/backlog: {len(plan.get('completed_algorithm_steps', []))}",
            f"- Active evidence contracts: {len(plan['active_evidence_contracts'])}",
            "- Completed evidence contracts outside active/backlog: "
            f"{len(plan.get('completed_evidence_contracts', []))}",
            f"- Backlog dataset gates: {len(plan['backlog_gate_steps'])}",
            f"- Backlog algorithm steps: {len(plan['backlog_algorithm_steps'])}",
            f"- Backlog evidence contracts: {len(plan['backlog_evidence_contracts'])}",
        )
    )


def _step_section(steps: object) -> str:
    if not isinstance(steps, list) or not steps:
        return "- none"
    blocks = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        step_id = step.get("step_id", "unknown")
        title = step.get("purpose") or step.get("algorithm_scope") or step.get("gate_id", "")
        commands = _bullet_lines(step.get("command_template", []))
        artifacts = _bullet_lines(step.get("expected_artifacts", []))
        done = _bullet_lines(step.get("done_check", []))
        blocks.append(
            f"### `{step_id}`\n\n"
            f"{title}\n\n"
            f"Commands:\n{commands}\n\n"
            f"Expected artifacts:\n{artifacts}\n\n"
            f"Done check:\n{done}"
        )
    return "\n\n".join(blocks) if blocks else "- none"


def _evidence_section(contracts: object) -> str:
    if not isinstance(contracts, list) or not contracts:
        return "- none"
    blocks = []
    for contract in contracts:
        if not isinstance(contract, dict):
            continue
        evidence_id = contract.get("evidence_id", "unknown")
        source_step_id = contract.get("source_step_id", "unknown")
        blocks.append(
            f"### `{evidence_id}`\n\n"
            f"Source step: `{source_step_id}`\n\n"
            f"Required artifacts:\n{_bullet_lines(contract.get('required_artifacts', []))}\n\n"
            f"Validation commands:\n{_bullet_lines(contract.get('validation_commands', []))}\n\n"
            f"Success criteria:\n{_bullet_lines(contract.get('success_criteria', []))}\n\n"
            f"Claim unlocked:\n{_bullet_lines(contract.get('claim_unlocked', []))}\n\n"
            f"Storage policy: {contract.get('storage_policy', '')}"
        )
    return "\n\n".join(blocks) if blocks else "- none"


def _step_id_lines(steps: object) -> str:
    if not isinstance(steps, list) or not steps:
        return "- none"
    return _bullet_lines([step.get("step_id", "unknown") for step in steps if isinstance(step, dict)])


def _evidence_id_lines(contracts: object) -> str:
    if not isinstance(contracts, list) or not contracts:
        return "- none"
    return _bullet_lines(
        [contract.get("evidence_id", "unknown") for contract in contracts if isinstance(contract, dict)]
    )


def _bullet_lines(values: object) -> str:
    if not isinstance(values, (list, tuple)) or not values:
        return "- none"
    return "\n".join(f"- {value}" for value in values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a StarVLA-Drive execution runbook.")
    parser.add_argument(
        "--recommended-preview",
        action="store_true",
        help="Render the recommended default plan without filling the implementation lock.",
    )
    parser.add_argument("--packet", default=str(DEFAULT_PACKET_PATH), help="Path to the static review packet.")
    parser.add_argument("--decisions", default=str(DEFAULT_DECISION_PATH), help="Path to the review decision template.")
    parser.add_argument("--master-plan", default=str(DEFAULT_MASTER_PLAN_PATH), help="Path to the review master plan.")
    parser.add_argument("--brief", default=str(DEFAULT_BRIEF_PATH), help="Path to the concise review brief.")
    parser.add_argument("--readme", default=str(DEFAULT_README_PATH), help="Path to the repository README.")
    parser.add_argument("--output", help="Optional Markdown output path.")
    args = parser.parse_args(argv)

    rendered = render_execution_runbook(
        use_recommended_preview=args.recommended_preview,
        packet_path=args.packet,
        decision_path=args.decisions,
        master_plan_path=args.master_plan,
        brief_path=args.brief,
        readme_path=args.readme,
    )
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
