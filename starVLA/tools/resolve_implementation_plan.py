"""Resolve a locked StarVLA-Drive review into implementation queues."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from starVLA.algorithm_execution_plan import ALGORITHM_EXECUTION_QUEUE, AlgorithmExecutionStep
from starVLA.evidence_plan import EvidenceContract, build_evidence_contracts
from starVLA.gate_execution_plan import GATE_EXECUTION_QUEUE, GateExecutionStep
from starVLA.roadmap_plan import recommended_decision_locks, review_decision_impacts
from starVLA.tools.review_status import build_review_status
from starVLA.tools.validate_review_plan import (
    DEFAULT_BRIEF_PATH,
    DEFAULT_DECISION_PATH,
    DEFAULT_MASTER_PLAN_PATH,
    DEFAULT_PACKET_PATH,
    DEFAULT_README_PATH,
)


def build_implementation_plan(
    *,
    packet_path: Path | str = DEFAULT_PACKET_PATH,
    decision_path: Path | str = DEFAULT_DECISION_PATH,
    master_plan_path: Path | str = DEFAULT_MASTER_PLAN_PATH,
    brief_path: Path | str = DEFAULT_BRIEF_PATH,
    readme_path: Path | str = DEFAULT_README_PATH,
) -> dict[str, Any]:
    status = build_review_status(
        packet_path=packet_path,
        decision_path=decision_path,
        master_plan_path=master_plan_path,
        brief_path=brief_path,
        readme_path=readme_path,
    )
    return _implementation_plan_from_status(status)


def build_default_locked_implementation_plan() -> dict[str, Any]:
    """Preview the execution plan implied by recommended review defaults."""
    lock_values = {
        recommendation.key: recommendation.recommended_value
        for recommendation in recommended_decision_locks()
    }
    status = {
        "review_ready": True,
        "implementation_locked": True,
        "issues": [],
        "lock_values": lock_values,
        "missing_lock_keys": [],
        "unfilled_lock_keys": [],
        "invalid_lock_values": {},
        "allowed_lock_values": _allowed_decision_lock_values(),
        "next_action": "start_locked_implementation",
        "preview_source": "recommended_decision_locks",
    }
    return _implementation_plan_from_status(status)


def _implementation_plan_from_status(status: dict[str, Any]) -> dict[str, Any]:
    if not status["implementation_locked"]:
        return {
            **status,
            "active_gate_steps": [],
            "backlog_gate_steps": [],
            "active_algorithm_steps": [],
            "backlog_algorithm_steps": [],
            "completed_gate_steps": [],
            "completed_algorithm_steps": [],
            "active_evidence_contracts": [],
            "backlog_evidence_contracts": [],
            "completed_evidence_contracts": [],
            "decision_notes": [],
        }

    lock_values = status["lock_values"]
    active_gate_steps, backlog_gate_steps = _resolve_gate_steps(lock_values)
    active_algorithm_steps, backlog_algorithm_steps = _resolve_algorithm_steps(lock_values)
    completed_gate_steps, completed_algorithm_steps = _resolve_completed_steps(
        active_gate_steps=active_gate_steps,
        backlog_gate_steps=backlog_gate_steps,
        active_algorithm_steps=active_algorithm_steps,
        backlog_algorithm_steps=backlog_algorithm_steps,
    )
    active_evidence_contracts, backlog_evidence_contracts = _resolve_evidence_contracts(
        active_gate_steps=active_gate_steps,
        backlog_gate_steps=backlog_gate_steps,
        active_algorithm_steps=active_algorithm_steps,
        backlog_algorithm_steps=backlog_algorithm_steps,
    )
    completed_evidence_contracts = _resolve_completed_evidence_contracts(
        completed_gate_steps=completed_gate_steps,
        completed_algorithm_steps=completed_algorithm_steps,
    )
    return {
        **status,
        "active_gate_steps": [_serialize_gate_step(step) for step in active_gate_steps],
        "backlog_gate_steps": [_serialize_gate_step(step) for step in backlog_gate_steps],
        "active_algorithm_steps": [_serialize_algorithm_step(step) for step in active_algorithm_steps],
        "backlog_algorithm_steps": [_serialize_algorithm_step(step) for step in backlog_algorithm_steps],
        "completed_gate_steps": [_serialize_gate_step(step) for step in completed_gate_steps],
        "completed_algorithm_steps": [
            _serialize_algorithm_step(step) for step in completed_algorithm_steps
        ],
        "active_evidence_contracts": [_serialize_evidence_contract(contract) for contract in active_evidence_contracts],
        "backlog_evidence_contracts": [
            _serialize_evidence_contract(contract) for contract in backlog_evidence_contracts
        ],
        "completed_evidence_contracts": [
            _serialize_evidence_contract(contract) for contract in completed_evidence_contracts
        ],
        "decision_notes": _decision_notes(lock_values),
    }


def _resolve_gate_steps(
    lock_values: dict[str, str],
) -> tuple[tuple[GateExecutionStep, ...], tuple[GateExecutionStep, ...]]:
    steps = {step.step_id: step for step in GATE_EXECUTION_QUEUE}
    active_ids = ["G0-public-fixture-trainability", "G1-nuscenes-mini-raw-ppu"]
    official_first = {
        "navsim_first": "G2-navsim-official-metric",
        "waymo_first": "G3-waymo-e2e-shard-conversion",
        "bench2drive_first": "G4-bench2drive-route-conversion",
    }[lock_values["official_metric_order"]]
    p1_order = {
        "waymo_first": ("G3-waymo-e2e-shard-conversion", "G4-bench2drive-route-conversion"),
        "bench2drive_first": ("G4-bench2drive-route-conversion", "G3-waymo-e2e-shard-conversion"),
        "parallel_if_capacity_allows": ("G3-waymo-e2e-shard-conversion", "G4-bench2drive-route-conversion"),
    }[lock_values["post_nuscenes_dwc_gate_order"]]

    for step_id in (official_first, "G2-navsim-official-metric", *p1_order):
        if step_id not in active_ids:
            active_ids.append(step_id)

    p2_ids = ("G5-pandaset-py123d-one-scene", "G6-py123d-p2-batch-fixtures")
    if lock_values["p2_py123d_scope"] == "fixture_only":
        backlog_ids = list(p2_ids)
    else:
        active_ids.extend(step_id for step_id in p2_ids if step_id not in active_ids)
        backlog_ids = []

    return tuple(steps[step_id] for step_id in active_ids), tuple(steps[step_id] for step_id in backlog_ids)


def _resolve_algorithm_steps(
    lock_values: dict[str, str],
) -> tuple[tuple[AlgorithmExecutionStep, ...], tuple[AlgorithmExecutionStep, ...]]:
    steps = {step.step_id: step for step in ALGORITHM_EXECUTION_QUEUE}
    active_ids = [
        "A0-navsim-baselines",
        "A1-direct-vla-opendrive-autovla",
        "A2-waymo-diffusion-open-x-av",
        "A3-bench2drive-unidrive",
        "A4-last-vla-latent-reasoning",
        "A5-wma-world-token-family",
        "A6-reasoning-vla-alpamayo",
    ]
    backlog_ids = ["A7-emerging-2026-review-backlog"]
    if lock_values["emerging_2026_algorithm_scope"] != "tracked_backlog":
        active_ids.append("A7-emerging-2026-review-backlog")
        backlog_ids = []
    return tuple(steps[step_id] for step_id in active_ids), tuple(steps[step_id] for step_id in backlog_ids)


def _decision_notes(lock_values: dict[str, str]) -> tuple[str, ...]:
    notes = [
        f"official_metric_order={lock_values['official_metric_order']}",
        f"first_heavy_direct_vla_backbone={lock_values['first_heavy_direct_vla_backbone']}",
        f"opendrivevla_autovla_scope={lock_values['opendrivevla_autovla_scope']}",
        f"post_nuscenes_dwc_gate_order={lock_values['post_nuscenes_dwc_gate_order']}",
        f"emerging_2026_algorithm_scope={lock_values['emerging_2026_algorithm_scope']}",
        f"p2_py123d_scope={lock_values['p2_py123d_scope']}",
    ]
    if lock_values["post_nuscenes_dwc_gate_order"] == "parallel_if_capacity_allows":
        notes.append("Waymo and Bench2Drive gates may run in parallel only if PPU/storage pressure allows.")
    if lock_values["opendrivevla_autovla_scope"] == "both_backlog":
        notes.append("A1 remains Qwen/direct-VLA first; OpenDriveVLA and AutoVLA stay backlog.")
    return tuple(notes)


def _resolve_evidence_contracts(
    *,
    active_gate_steps: tuple[GateExecutionStep, ...],
    backlog_gate_steps: tuple[GateExecutionStep, ...],
    active_algorithm_steps: tuple[AlgorithmExecutionStep, ...],
    backlog_algorithm_steps: tuple[AlgorithmExecutionStep, ...],
) -> tuple[tuple[EvidenceContract, ...], tuple[EvidenceContract, ...]]:
    contracts = {contract.source_step_id: contract for contract in build_evidence_contracts()}
    active_step_ids = [step.step_id for step in (*active_gate_steps, *active_algorithm_steps)]
    backlog_step_ids = [step.step_id for step in (*backlog_gate_steps, *backlog_algorithm_steps)]
    return (
        tuple(contracts[step_id] for step_id in active_step_ids),
        tuple(contracts[step_id] for step_id in backlog_step_ids),
    )


def _resolve_completed_steps(
    *,
    active_gate_steps: tuple[GateExecutionStep, ...],
    backlog_gate_steps: tuple[GateExecutionStep, ...],
    active_algorithm_steps: tuple[AlgorithmExecutionStep, ...],
    backlog_algorithm_steps: tuple[AlgorithmExecutionStep, ...],
) -> tuple[tuple[GateExecutionStep, ...], tuple[AlgorithmExecutionStep, ...]]:
    selected_gate_ids = {step.step_id for step in (*active_gate_steps, *backlog_gate_steps)}
    selected_algorithm_ids = {
        step.step_id for step in (*active_algorithm_steps, *backlog_algorithm_steps)
    }
    completed_gate_steps = tuple(
        step
        for step in GATE_EXECUTION_QUEUE
        if step.step_id not in selected_gate_ids and _is_completed_status(step.status)
    )
    completed_algorithm_steps = tuple(
        step
        for step in ALGORITHM_EXECUTION_QUEUE
        if step.step_id not in selected_algorithm_ids and _is_completed_status(step.status)
    )
    return completed_gate_steps, completed_algorithm_steps


def _resolve_completed_evidence_contracts(
    *,
    completed_gate_steps: tuple[GateExecutionStep, ...],
    completed_algorithm_steps: tuple[AlgorithmExecutionStep, ...],
) -> tuple[EvidenceContract, ...]:
    contracts = {contract.source_step_id: contract for contract in build_evidence_contracts()}
    completed_step_ids = [step.step_id for step in (*completed_gate_steps, *completed_algorithm_steps)]
    return tuple(contracts[step_id] for step_id in completed_step_ids)


def _is_completed_status(status: str) -> bool:
    if "pending" in status or "backlog" in status or "blocked" in status:
        return False
    completed_markers = ("passed", "implemented", "ready", "validated")
    return any(marker in status for marker in completed_markers)


def _allowed_decision_lock_values() -> dict[str, tuple[str, ...]]:
    return {
        impact.key: (impact.recommended_value, *impact.alternatives)
        for impact in review_decision_impacts()
    }


def _serialize_gate_step(step: GateExecutionStep) -> dict[str, Any]:
    return asdict(step)


def _serialize_algorithm_step(step: AlgorithmExecutionStep) -> dict[str, Any]:
    return asdict(step)


def _serialize_evidence_contract(contract: EvidenceContract) -> dict[str, Any]:
    return asdict(contract)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve a locked StarVLA-Drive review into implementation queues.")
    parser.add_argument("--packet", default=str(DEFAULT_PACKET_PATH), help="Path to the static review packet.")
    parser.add_argument("--decisions", default=str(DEFAULT_DECISION_PATH), help="Path to the review decision template.")
    parser.add_argument("--master-plan", default=str(DEFAULT_MASTER_PLAN_PATH), help="Path to the review master plan.")
    parser.add_argument("--brief", default=str(DEFAULT_BRIEF_PATH), help="Path to the concise review brief.")
    parser.add_argument("--readme", default=str(DEFAULT_README_PATH), help="Path to the repository README.")
    parser.add_argument("--output", help="Optional JSON output path.")
    args = parser.parse_args(argv)

    plan = build_implementation_plan(
        packet_path=args.packet,
        decision_path=args.decisions,
        master_plan_path=args.master_plan,
        brief_path=args.brief,
        readme_path=args.readme,
    )
    rendered = json.dumps(plan, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
