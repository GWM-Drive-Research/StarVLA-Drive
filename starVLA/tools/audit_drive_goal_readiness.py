"""Audit StarVLA-Drive readiness against the user-facing objective."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from starVLA.algorithm_coverage_plan import ALGORITHM_COVERAGE_PLAN
from starVLA.dataset_plan import DATASET_PLAN, P0, P1, PRIVATE_GATED
from starVLA.dwc_gate_plan import DWC_GATE_PLAN
from starVLA.evidence_plan import build_evidence_contracts
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.review_status import build_review_status
from starVLA.traceability_plan import TRACEABILITY_PLAN

FORBIDDEN_NATIVE_WRAPPER_DIRS = (
    Path("starVLA/domains"),
    Path("starVLA/driving"),
    Path("examples/Driving"),
)


def build_drive_goal_readiness(
    *,
    review_state: Mapping[str, Any] | None = None,
    sota_training_matrix: Mapping[str, Any] | None = None,
    p2_pretraining_trainability: Mapping[str, Any] | None = None,
    implementation_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    review_status = build_review_status()
    counts = _counts(
        review_state=review_state,
        sota_training_matrix=sota_training_matrix,
        p2_pretraining_trainability=p2_pretraining_trainability,
        implementation_ledger=implementation_ledger,
    )
    requirements = _requirement_entries(
        review_status=review_status,
        counts=counts,
        review_state=review_state,
        sota_training_matrix=sota_training_matrix,
        p2_pretraining_trainability=p2_pretraining_trainability,
        implementation_ledger=implementation_ledger,
    )
    blocking_items = _blocking_items(
        review_status,
        review_state=review_state,
        sota_training_matrix=sota_training_matrix,
    )
    audit = {
        "objective": (
            "native autonomous-driving VLA/WMA framework; all planned trainsets trainable; "
            "current key autonomous-driving VLA algorithms planned for implementation; user review before lock"
        ),
        "overall_status": _overall_status(review_status, review_state=review_state),
        "review_ready": review_status["review_ready"],
        "implementation_locked": review_status["implementation_locked"],
        "next_action": review_status["next_action"],
        "blocking_items": blocking_items,
        "counts": counts,
        "requirements": requirements,
    }
    if review_state is not None:
        audit["review_state"] = {
            "format": str(review_state.get("format", "unknown")),
            "summary": dict(review_state.get("summary", {})) if isinstance(review_state.get("summary"), Mapping) else {},
            "remaining_blockers": (
                dict(review_state.get("remaining_blockers", {}))
                if isinstance(review_state.get("remaining_blockers"), Mapping)
                else {}
            ),
        }
    if sota_training_matrix is not None:
        audit["sota_training_matrix"] = {
            "format": str(sota_training_matrix.get("format", "unknown")),
            "summary": _sota_training_summary(sota_training_matrix),
        }
    if p2_pretraining_trainability is not None:
        audit["p2_pretraining_trainability"] = {
            "format": str(p2_pretraining_trainability.get("format", "unknown")),
            "summary": _p2_pretraining_summary(p2_pretraining_trainability),
        }
    if implementation_ledger is not None:
        audit["implementation_ledger"] = {
            "format": str(implementation_ledger.get("format", "unknown")),
            "summary": _implementation_ledger_summary(implementation_ledger),
        }
    return audit


def build_current_drive_goal_readiness() -> dict[str, Any]:
    """Return the goal-readiness audit backed by the generated current review state."""

    from starVLA.tools.export_current_review_state import build_current_review_state

    return build_drive_goal_readiness(review_state=build_current_review_state())


def render_drive_goal_readiness_json(audit: Mapping[str, Any] | None = None) -> str:
    """Render a goal-readiness audit as JSON."""

    payload = audit or build_current_drive_goal_readiness()
    return json.dumps(payload, indent=2, sort_keys=True)


def render_drive_goal_readiness_markdown(audit: Mapping[str, Any] | None = None) -> str:
    """Render a goal-readiness audit as reviewer-facing Markdown."""

    payload = audit or build_current_drive_goal_readiness()
    counts = payload["counts"]
    blocking_items = _markdown_bullets(payload.get("blocking_items", ()))
    requirements = "\n".join(_requirement_row(row) for row in payload["requirements"])
    return "\n\n".join(
        (
            "# StarVLA-Drive Goal Readiness",
            "This report maps the active user objective to current review evidence. It is a "
            "review verdict, not a benchmark or SOTA claim.",
            "## Verdict\n\n"
            f"- Overall status: `{payload['overall_status']}`\n"
            f"- Review ready: `{str(payload['review_ready']).lower()}`\n"
            f"- Implementation locked: `{str(payload['implementation_locked']).lower()}`\n"
            f"- Next action: `{payload['next_action']}`",
            "## Counts\n\n"
            f"- Public datasets: `{counts['public_datasets']}`\n"
            f"- Public train configs: `{counts['public_train_configs']}`\n"
            f"- DWC gates passed/probed: `{counts['dwc_gates_passed_or_probed']}/"
            f"{counts['dwc_gates_total']}`\n"
            f"- Reproduction frameworks: `{counts['reproduction_frameworks_total']}`\n"
            f"- Algorithm coverage rows: `{counts['algorithm_coverage_total']}`\n"
            f"- Evidence contracts: `{counts['evidence_contracts_total']}`\n"
            f"- Current review real-trainable frameworks: `"
            f"{counts.get('review_state_real_trainable_frameworks', 0)}/"
            f"{counts['reproduction_frameworks_total']}`\n"
            f"- Current review dataset blockers: `{counts.get('review_state_dataset_launch_blocked', 0)}`\n"
            f"- Current review SOTA-claim-ready frameworks: `"
            f"{counts.get('review_state_sota_claim_ready_frameworks', 0)}`",
            "## Blocking Items\n\n" + blocking_items,
            "## Requirements\n\n"
            + "\n".join(
                (
                    "| Requirement | Status | Evidence | Next Action |",
                    "| --- | --- | --- | --- |",
                    requirements,
                )
            ),
            "## Claim Boundary\n\n"
            "- `review_ready` means the planning and evidence package is synchronized for user review.\n"
            "- `implementation_locked` means the review lock values are filled; it does not mean every "
            "dataset, official metric, or faithful reproduction claim is complete.\n"
            "- `evidence_blocked_missing_real_data` is the correct current status while AV2/KITTI-360, "
            "R3DPA, Waymo RFS, Bench2Drive CARLA, and faithful reproduction artifacts remain open.",
        )
    )


def write_drive_goal_readiness(
    audit: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write goal-readiness JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_drive_goal_readiness_json(audit) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_drive_goal_readiness_markdown(audit) + "\n", encoding="utf-8")


def _counts(
    *,
    review_state: Mapping[str, Any] | None = None,
    sota_training_matrix: Mapping[str, Any] | None = None,
    p2_pretraining_trainability: Mapping[str, Any] | None = None,
    implementation_ledger: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    public_train_configs = [
        entry.public_train_config
        for entry in DATASET_PLAN
        if entry.priority != PRIVATE_GATED and entry.public_train_config and Path(entry.public_train_config).exists()
    ]
    public_datasets = [entry for entry in DATASET_PLAN if entry.priority != PRIVATE_GATED]
    counts = {
        "datasets_total": len(DATASET_PLAN),
        "p0_p1_datasets": sum(1 for entry in DATASET_PLAN if entry.priority in {P0, P1}),
        "public_datasets": len(public_datasets),
        "public_train_configs": len(public_train_configs),
        "dwc_gates_total": len(DWC_GATE_PLAN),
        "dwc_gates_passed_or_probed": sum(
            1
            for entry in DWC_GATE_PLAN
            if (
                entry.status.startswith("passed")
                or "probe_passed" in entry.status
                or entry.status == "roots_detected_py123d_pending"
            )
        ),
        "reproduction_frameworks_total": len(REPRODUCTION_PLAN),
        "registered_smoke_frameworks": len({entry.framework_name for entry in REPRODUCTION_PLAN}),
        "algorithm_coverage_total": len(ALGORITHM_COVERAGE_PLAN),
        "evidence_contracts_total": len(build_evidence_contracts()),
        "native_wrapper_dirs_present": len(_existing_native_wrapper_dirs()),
    }
    summary = _review_state_summary(review_state)
    if summary:
        counts.update(
            {
                "review_state_dataset_launch_ready": int(summary.get("dataset_launch_ready", 0) or 0),
                "review_state_dataset_launch_blocked": int(summary.get("dataset_launch_blocked", 0) or 0),
                "review_state_real_trainable_frameworks": int(summary.get("real_trainable_frameworks", 0) or 0),
                "review_state_sota_claim_ready_frameworks": int(summary.get("sota_claim_ready_frameworks", 0) or 0),
            }
        )
    sota_summary = _sota_training_summary(sota_training_matrix)
    if sota_summary:
        counts.update(
            {
                "sota_training_frameworks": int(sota_summary.get("frameworks", 0) or 0),
                "sota_training_real_trainable": int(sota_summary.get("real_trainable", 0) or 0),
                "sota_training_ready": int(sota_summary.get("sota_training_ready", 0) or 0),
                "sota_training_official_metric_pending": int(
                    sota_summary.get("official_metric_pending", 0) or 0
                ),
                "sota_training_claim_level_pending_review": int(
                    sota_summary.get("claim_level_pending_review", 0) or 0
                ),
            }
        )
    p2_summary = _p2_pretraining_summary(p2_pretraining_trainability)
    if p2_summary:
        counts.update(
            {
                "p2_pretraining_cases": int(p2_summary.get("cases", 0) or 0),
                "p2_pretraining_framework_device_rows": int(
                    p2_summary.get("framework_device_rows", 0) or 0
                ),
                "p2_pretraining_passed": int(p2_summary.get("passed", 0) or 0),
                "p2_pretraining_failed": int(p2_summary.get("failed", 0) or 0),
            }
        )
    ledger_summary = _implementation_ledger_summary(implementation_ledger)
    if ledger_summary:
        counts.update(
            {
                "implementation_active_dataset_gates": int(
                    ledger_summary.get("active_dataset_gates", 0) or 0
                ),
                "implementation_active_dataset_gates_ready": int(
                    ledger_summary.get("active_dataset_gates_ready", 0) or 0
                ),
                "implementation_active_algorithm_steps": int(
                    ledger_summary.get("active_algorithm_steps", 0) or 0
                ),
                "implementation_active_algorithm_steps_ready": int(
                    ledger_summary.get("active_algorithm_steps_ready", 0) or 0
                ),
                "implementation_completed_algorithm_steps": int(
                    ledger_summary.get("completed_algorithm_steps", 0) or 0
                ),
                "implementation_completed_algorithm_steps_ready": int(
                    ledger_summary.get("completed_algorithm_steps_ready", 0) or 0
                ),
            }
        )
    return counts


def _requirement_entries(
    *,
    review_status: dict[str, Any],
    counts: dict[str, int],
    review_state: Mapping[str, Any] | None,
    sota_training_matrix: Mapping[str, Any] | None,
    p2_pretraining_trainability: Mapping[str, Any] | None,
    implementation_ledger: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    review_summary = _review_state_summary(review_state)
    remaining_blockers = _review_state_blockers(review_state)
    sota_summary = _sota_training_summary(sota_training_matrix)
    p2_summary = _p2_pretraining_summary(p2_pretraining_trainability)
    ledger_summary = _implementation_ledger_summary(implementation_ledger)
    dwc_status = (
        "partially_verified_locked_execution_started"
        if review_status["implementation_locked"]
        else "partially_verified_pending_lock"
    )
    native_status = "ready_for_review" if counts["native_wrapper_dirs_present"] == 0 else "needs_native_layout_cleanup"
    status_by_requirement = {
        "native-autodrive-framework": native_status,
        "all-trainsets-trainable": "public_and_real_tiny_gates_trainable_official_metrics_pending",
        "key-vla-algorithms": "registry_smoke_real_trainability_ready",
        "unified-eval-comparison": "unified_leaderboard_ready_official_rows_partial",
        "reviewable-planning": "ready_for_review" if review_status["review_ready"] else "needs_sync",
        "dwc-ppu-validation": dwc_status,
        "open-source-hygiene": "ready_for_review",
    }
    if review_summary:
        status_by_requirement.update(
            {
                "all-trainsets-trainable": str(
                    review_summary.get("all_trainsets_trainable_status", "unverified")
                ),
                "key-vla-algorithms": _algorithm_status_from_review_state(review_summary),
                "unified-eval-comparison": str(
                    review_summary.get("horizontal_comparison_status", "unverified")
                ),
                "dwc-ppu-validation": str(review_summary.get("review_state_status", dwc_status)),
            }
        )
    evidence_by_requirement = {
        "native-autodrive-framework": (
            "canonical/adapters/eval/tools native layout planned",
            f"{counts['native_wrapper_dirs_present']} wrapper package directories present",
            "wrapper package grep is part of the verification command set",
        ),
        "all-trainsets-trainable": (
            f"{counts['public_train_configs']} public non-private train configs exist",
            f"{counts['dwc_gates_passed_or_probed']}/{counts['dwc_gates_total']} DWC gates have passed/probe evidence",
            "public fixture trainability and strict real/private trainability are reported as separate evidence",
        ),
        "key-vla-algorithms": (
            f"{counts['registered_smoke_frameworks']} registered smoke/compatibility frameworks are planned",
            "latest trainability coverage reports every planned reproduction framework trainable",
            f"{counts['algorithm_coverage_total']} current algorithm families are tracked",
        ),
        "unified-eval-comparison": (
            "UnifiedEvalRecord normalizes NAVSIM, nuScenes, Waymo E2E, and Bench2Drive smoke rows",
            "latest DWC reference leaderboard has official NAVSIM ready plus Waymo/Bench2Drive pending rows",
        ),
        "reviewable-planning": (
            "review packet validates with no issues" if review_status["review_ready"] else "review packet has issues",
            f"implementation lock next action: {review_status['next_action']}",
            f"{counts['evidence_contracts_total']} evidence contracts bind execution steps to artifacts",
        ),
        "dwc-ppu-validation": (
            f"{counts['dwc_gates_passed_or_probed']} DWC gates have passed or probe evidence",
            "full implementation waits for official metric/export artifacts"
            if review_status["implementation_locked"]
            else "full implementation waits for review lock and official metric/export artifacts",
        ),
        "open-source-hygiene": (
            "DWC paths stay in env-based runbooks and validator negative tests",
            "public fixtures/configs are independent of private roots",
        ),
    }
    if review_summary:
        evidence_by_requirement["all-trainsets-trainable"] = (
            *evidence_by_requirement["all-trainsets-trainable"],
            f"dataset_launch_ready={review_summary.get('dataset_launch_ready', 0)}",
            f"dataset_launch_blocked={review_summary.get('dataset_launch_blocked', 0)}",
            *_prefixed_blockers("data_root_blocker", remaining_blockers.get("data_root_blockers", ())),
        )
        evidence_by_requirement["key-vla-algorithms"] = (
            *evidence_by_requirement["key-vla-algorithms"],
            "real_trainable_frameworks="
            f"{review_summary.get('real_trainable_frameworks', 0)}/{review_summary.get('planned_frameworks', 0)}",
            f"sota_claim_ready_frameworks={review_summary.get('sota_claim_ready_frameworks', 0)}",
            *_prefixed_blockers(
                "reproduction_claim_blocker",
                remaining_blockers.get("reproduction_claim_blockers", ()),
                limit=5,
            ),
        )
        evidence_by_requirement["unified-eval-comparison"] = (
            *evidence_by_requirement["unified-eval-comparison"],
            f"horizontal_comparison_status={review_summary.get('horizontal_comparison_status', 'unverified')}",
            f"official_metric_comparable_frameworks={review_summary.get('official_metric_comparable_frameworks', 0)}",
            f"schema_ready_metric_pending_frameworks={review_summary.get('schema_ready_metric_pending_frameworks', 0)}",
            *_prefixed_blockers(
                "official_metric_blocker",
                remaining_blockers.get("official_metric_blockers", ()),
                limit=5,
            ),
        )
        evidence_by_requirement["dwc-ppu-validation"] = (
            *evidence_by_requirement["dwc-ppu-validation"],
            f"review_state_status={review_summary.get('review_state_status', 'unverified')}",
        )
    if p2_summary:
        evidence_by_requirement["all-trainsets-trainable"] = (
            *evidence_by_requirement["all-trainsets-trainable"],
            f"p2_pretraining_scope={p2_summary.get('scope', 'unknown')}",
            f"p2_pretraining_passed={p2_summary.get('passed', 0)}/"
            f"{p2_summary.get('framework_device_rows', 0)}",
            "p2_pretraining_does_not_count_as_trajectory_action_trainability",
        )
        evidence_by_requirement["dwc-ppu-validation"] = (
            *evidence_by_requirement["dwc-ppu-validation"],
            f"p2_pretraining_status={p2_summary.get('status', 'unknown')}",
            f"p2_pretraining_cases={p2_summary.get('cases', 0)}",
        )
    if sota_summary:
        evidence_by_requirement["key-vla-algorithms"] = (
            *evidence_by_requirement["key-vla-algorithms"],
            f"standard_sota_training_ready={sota_summary.get('sota_training_ready', 0)}",
            f"standard_sota_real_trainable={sota_summary.get('real_trainable', 0)}/"
            f"{sota_summary.get('frameworks', 0)}",
            f"standard_sota_official_metric_pending={sota_summary.get('official_metric_pending', 0)}",
        )
        evidence_by_requirement["unified-eval-comparison"] = (
            *evidence_by_requirement["unified-eval-comparison"],
            f"strict_matrix_official_metric_comparable={sota_summary.get('official_metric_comparable', 0)}",
            f"strict_matrix_official_metric_pending={sota_summary.get('official_metric_pending', 0)}",
        )
        evidence_by_requirement["dwc-ppu-validation"] = (
            *evidence_by_requirement["dwc-ppu-validation"],
            f"strict_matrix_dwc_launch_ready={sota_summary.get('dwc_launch_ready', 0)}",
            f"strict_matrix_dwc_launch_unverified={sota_summary.get('dwc_launch_unverified', 0)}",
        )
    if ledger_summary:
        evidence_by_requirement["key-vla-algorithms"] = (
            *evidence_by_requirement["key-vla-algorithms"],
            "implementation_completed_algorithm_steps_ready="
            f"{ledger_summary.get('completed_algorithm_steps_ready', 0)}/"
            f"{ledger_summary.get('completed_algorithm_steps', 0)}",
            "implementation_active_algorithm_steps_ready="
            f"{ledger_summary.get('active_algorithm_steps_ready', 0)}/"
            f"{ledger_summary.get('active_algorithm_steps', 0)}",
        )
        evidence_by_requirement["dwc-ppu-validation"] = (
            *evidence_by_requirement["dwc-ppu-validation"],
            "implementation_active_dataset_gates_ready="
            f"{ledger_summary.get('active_dataset_gates_ready', 0)}/"
            f"{ledger_summary.get('active_dataset_gates', 0)}",
        )
        evidence_by_requirement["reviewable-planning"] = (
            *evidence_by_requirement["reviewable-planning"],
            "implementation_ledger_completed_algorithm_steps="
            f"{ledger_summary.get('completed_algorithm_steps', 0)}",
        )
    next_action_by_requirement = {
        "native-autodrive-framework": "keep no-wrapper and import smoke checks green",
        "all-trainsets-trainable": (
            "scale tiny DWC manifests and add AV2/KITTI-360 only after standard roots are available"
            if review_status["implementation_locked"]
            else "run G0-G4 after review lock; keep P2 scope controlled by review"
        ),
        "key-vla-algorithms": (
            "convert smoke/compatibility entries into faithful upstream recipes when benchmark artifacts exist"
        ),
        "unified-eval-comparison": (
            "append official NAVSIM, Waymo, and Bench2Drive metric rows after each external evaluator passes"
        ),
        "reviewable-planning": review_status["next_action"],
        "dwc-ppu-validation": (
            "continue locked DWC/PPU gate queue"
            if review_status["implementation_locked"]
            else "execute locked DWC/PPU gate queue after review"
        ),
        "open-source-hygiene": "run private-path and generated-artifact checks before commit",
    }
    if review_summary:
        next_action_by_requirement["all-trainsets-trainable"] = _trainset_next_action(review_summary)
        next_action_by_requirement["key-vla-algorithms"] = _algorithm_next_action(review_summary)
        next_action_by_requirement["unified-eval-comparison"] = _comparison_next_action(review_summary)
        next_action_by_requirement["dwc-ppu-validation"] = "continue DWC evidence gates from review_state blockers"
    entries = []
    for requirement in TRACEABILITY_PLAN:
        entries.append(
            {
                "requirement_id": requirement.requirement_id,
                "user_requirement": requirement.user_requirement,
                "status": status_by_requirement[requirement.requirement_id],
                "evidence": list(evidence_by_requirement[requirement.requirement_id]),
                "next_action": next_action_by_requirement[requirement.requirement_id],
            }
        )
    return entries


def _overall_status(review_status: dict[str, Any], *, review_state: Mapping[str, Any] | None = None) -> str:
    if not review_status["review_ready"]:
        return "needs_review_packet_sync"
    if not review_status["implementation_locked"]:
        return "review_ready_pending_lock"
    review_summary = _review_state_summary(review_state)
    if review_summary:
        if review_summary.get("all_trainsets_trainable_status") != "ready":
            return "evidence_blocked_missing_real_data"
        if int(review_summary.get("sota_claim_ready_frameworks", 0) or 0) == 0:
            return "evidence_ready_for_review_sota_claims_pending"
        if review_summary.get("horizontal_comparison_status") != "official_ready":
            return "evidence_ready_for_review_metric_pending"
        return "evidence_ready_for_final_review"
    return "locked_ready_for_implementation"


def _blocking_items(
    review_status: dict[str, Any],
    *,
    review_state: Mapping[str, Any] | None = None,
    sota_training_matrix: Mapping[str, Any] | None = None,
) -> list[str]:
    items: list[str] = []
    if _existing_native_wrapper_dirs():
        items.append("native_wrapper_dirs_present")
    if review_status["issues"]:
        items.append("review_packet_issues")
    if review_status["unfilled_lock_keys"]:
        items.append("implementation_lock_unfilled")
    if review_status["invalid_lock_values"]:
        items.append("implementation_lock_invalid_values")
    review_summary = _review_state_summary(review_state)
    if review_summary:
        all_trainsets = str(review_summary.get("all_trainsets_trainable_status", "unverified"))
        horizontal = str(review_summary.get("horizontal_comparison_status", "unverified"))
        if all_trainsets != "ready":
            items.append(f"review_state_all_trainsets:{all_trainsets}")
        if horizontal != "official_ready":
            items.append(f"review_state_horizontal_comparison:{horizontal}")
        if int(review_summary.get("sota_claim_ready_frameworks", 0) or 0) == 0:
            items.append("review_state_sota_claims_not_ready")
    sota_summary = _sota_training_summary(sota_training_matrix)
    if sota_summary and int(sota_summary.get("sota_training_ready", 0) or 0) == 0:
        items.append("strict_matrix_sota_training_not_ready")
    return items


def _existing_native_wrapper_dirs() -> tuple[Path, ...]:
    return tuple(path for path in FORBIDDEN_NATIVE_WRAPPER_DIRS if path.exists())


def _review_state_summary(review_state: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(review_state, Mapping):
        return {}
    summary = review_state.get("summary")
    if isinstance(summary, Mapping):
        return dict(summary)
    if review_state.get("format") != "starvla_drive_current_review_state_v1":
        return {}
    counts = review_state.get("counts")
    if not isinstance(counts, Mapping):
        return {}
    dataset_blocked = int(counts.get("dwc_trajectory_blocked_datasets", 0) or 0)
    dataset_ready = int(counts.get("dwc_trajectory_ready_datasets", 0) or 0)
    faithful_ready = int(counts.get("faithful_sota_claims", 0) or 0)
    blockers = _current_review_state_blocking_items(review_state)
    official_blockers = [
        blocker for blocker in blockers
        if _is_official_metric_blocker(blocker)
    ]
    return {
        "review_state_status": (
            "review_ready_with_dataset_blockers"
            if dataset_blocked
            else "review_ready_with_metric_or_claim_blockers"
        ),
        "all_trainsets_trainable_status": (
            "blocked_missing_real_data" if dataset_blocked else "ready"
        ),
        "dataset_launch_ready": dataset_ready,
        "dataset_launch_blocked": dataset_blocked,
        "datasets": int(counts.get("public_dataset_fixture_families", 0) or 0),
        "horizontal_comparison_status": "metric_pending" if official_blockers else "unverified",
        "official_metric_comparable_frameworks": 0,
        "schema_ready_metric_pending_frameworks": len(official_blockers),
        "planned_frameworks": int(counts.get("planned_frameworks", 0) or 0),
        "real_trainable_frameworks": int(counts.get("dwc_real_trainable_frameworks", 0) or 0),
        "sota_claim_ready_frameworks": faithful_ready,
    }


def _review_state_blockers(review_state: Mapping[str, Any] | None) -> dict[str, tuple[str, ...]]:
    if not isinstance(review_state, Mapping):
        return {}
    blockers = review_state.get("remaining_blockers")
    if not isinstance(blockers, Mapping):
        if review_state.get("format") == "starvla_drive_current_review_state_v1":
            return _current_review_state_blockers(review_state)
        return {}
    return {
        str(key): tuple(str(value) for value in values if value)
        for key, values in blockers.items()
        if isinstance(values, list | tuple)
    }


def _current_review_state_blockers(review_state: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    data_root_blockers: list[str] = []
    official_metric_blockers: list[str] = []
    reproduction_claim_blockers: list[str] = []
    for blocker in _current_review_state_blocking_items(review_state):
        lowered = blocker.lower()
        if any(token in lowered for token in ("standard", "root", "r3dpa", "kitti", "argoverse", "av2")):
            data_root_blockers.append(blocker)
        elif _is_official_metric_blocker(blocker):
            official_metric_blockers.append(blocker)
        elif "faithful" in lowered or "sota" in lowered or "recipe" in lowered:
            reproduction_claim_blockers.append(blocker)
    return {
        "data_root_blockers": tuple(_dedupe(data_root_blockers)),
        "official_metric_blockers": tuple(_dedupe(official_metric_blockers)),
        "reproduction_claim_blockers": tuple(_dedupe(reproduction_claim_blockers)),
    }


def _current_review_state_blocking_items(review_state: Mapping[str, Any]) -> tuple[str, ...]:
    raw_items = review_state.get("blocking_evidence", ())
    if not isinstance(raw_items, list | tuple):
        return ()
    return tuple(str(item) for item in raw_items if item)


def _is_official_metric_blocker(blocker: str) -> bool:
    lowered = blocker.lower()
    markers = (
        "official_blocker",
        "official_metric_pending",
        "waymo",
        "rfs",
        "bench2drive",
        "carla",
        "closed_loop",
        "missing_bench2drive",
        "missing_waymo",
    )
    return any(marker in lowered for marker in markers)


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def _sota_training_summary(sota_training_matrix: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(sota_training_matrix, Mapping):
        return {}
    summary = sota_training_matrix.get("summary")
    return dict(summary) if isinstance(summary, Mapping) else {}


def _p2_pretraining_summary(p2_pretraining_trainability: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(p2_pretraining_trainability, Mapping):
        return {}
    raw_summary = p2_pretraining_trainability.get("summary", {})
    summary = dict(raw_summary) if isinstance(raw_summary, Mapping) else {}
    rows = p2_pretraining_trainability.get("rows", ())
    if isinstance(rows, list | tuple):
        row_scopes = {
            str(row.get("trainability_scope", "unknown"))
            for row in rows
            if isinstance(row, Mapping)
        }
        if "cases" not in summary:
            summary["cases"] = len({str(row.get("case_id", "")) for row in rows if isinstance(row, Mapping)})
        if "framework_device_rows" not in summary:
            summary["framework_device_rows"] = len(rows)
        if "passed" not in summary:
            summary["passed"] = sum(
                1
                for row in rows
                if isinstance(row, Mapping) and str(row.get("status", "")) == "pass"
            )
        if "failed" not in summary:
            summary["failed"] = int(summary.get("framework_device_rows", 0) or 0) - int(
                summary.get("passed", 0) or 0
            )
    else:
        row_scopes = set()
    summary["status"] = str(p2_pretraining_trainability.get("status", "unknown"))
    summary["scope"] = "pretraining_only" if row_scopes == {"pretraining_only"} else ",".join(sorted(row_scopes))
    return summary


def _implementation_ledger_summary(implementation_ledger: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(implementation_ledger, Mapping):
        return {}
    summary = implementation_ledger.get("summary")
    return dict(summary) if isinstance(summary, Mapping) else {}


def _algorithm_status_from_review_state(summary: Mapping[str, Any]) -> str:
    planned = int(summary.get("planned_frameworks", 0) or 0)
    trainable = int(summary.get("real_trainable_frameworks", 0) or 0)
    sota_ready = int(summary.get("sota_claim_ready_frameworks", 0) or 0)
    if planned and trainable < planned:
        return "real_trainability_incomplete"
    if sota_ready == 0:
        return "real_trainability_ready_sota_claims_pending"
    if sota_ready < planned:
        return "real_trainability_ready_sota_claims_partial"
    return "sota_claims_ready"


def _trainset_next_action(summary: Mapping[str, Any]) -> str:
    if summary.get("all_trainsets_trainable_status") != "ready":
        return "resolve blocked dataset roots or keep those datasets out of trainable-release claims"
    return "scale ready manifests beyond tiny gates"


def _algorithm_next_action(summary: Mapping[str, Any]) -> str:
    if int(summary.get("sota_claim_ready_frameworks", 0) or 0) == 0:
        return "convert compatibility entries into faithful recipes and attach official metric artifacts"
    return "promote only frameworks with official metric evidence"


def _comparison_next_action(summary: Mapping[str, Any]) -> str:
    if summary.get("horizontal_comparison_status") != "official_ready":
        return "produce Waymo RFS and Bench2Drive closed-loop artifacts before horizontal SOTA claims"
    return "refresh the unified leaderboard after every promoted benchmark run"


def _prefixed_blockers(prefix: str, blockers: object, *, limit: int = 3) -> tuple[str, ...]:
    if not isinstance(blockers, tuple):
        return ()
    return tuple(f"{prefix}:{blocker}" for blocker in blockers[:limit])


def _requirement_row(row: Mapping[str, Any]) -> str:
    evidence = "<br>".join(str(item).replace("|", "\\|") for item in row["evidence"])
    return (
        "| "
        f"`{row['requirement_id']}` | "
        f"`{row['status']}` | "
        f"{evidence} | "
        f"{str(row['next_action']).replace('|', '\\|')} |"
    )


def _markdown_bullets(values: object) -> str:
    if not isinstance(values, list | tuple) or not values:
        return "- none"
    return "\n".join(f"- `{value}`" for value in values)


def _read_optional_json(path: str | Path | None) -> Mapping[str, Any] | None:
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"goal-readiness artifact must be a JSON object: {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit StarVLA-Drive readiness against the active goal.")
    parser.add_argument("--review-state", help="Optional review_state.json artifact to make the audit evidence-aware.")
    parser.add_argument("--sota-training-matrix", help="Optional strict SOTA training matrix artifact.")
    parser.add_argument("--p2-pretraining-trainability", help="Optional P2 pretraining-only trainability artifact.")
    parser.add_argument("--implementation-ledger", help="Optional implementation evidence ledger artifact.")
    parser.add_argument("--output", help="Optional JSON output path.")
    args = parser.parse_args(argv)

    audit = build_drive_goal_readiness(
        review_state=_read_optional_json(args.review_state),
        sota_training_matrix=_read_optional_json(args.sota_training_matrix),
        p2_pretraining_trainability=_read_optional_json(args.p2_pretraining_trainability),
        implementation_ledger=_read_optional_json(args.implementation_ledger),
    )
    if args.output:
        Path(args.output).write_text(render_drive_goal_readiness_json(audit) + "\n", encoding="utf-8")
    else:
        print(render_drive_goal_readiness_json(audit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
