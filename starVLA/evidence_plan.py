"""Evidence contracts for StarVLA-Drive implementation gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from starVLA.algorithm_execution_plan import ALGORITHM_EXECUTION_QUEUE, AlgorithmExecutionStep
from starVLA.gate_execution_plan import GATE_EXECUTION_QUEUE, GateExecutionStep


@dataclass(frozen=True)
class EvidenceContract:
    evidence_id: str
    source_step_id: str
    source_kind: str
    required_artifacts: tuple[str, ...]
    validation_commands: tuple[str, ...]
    success_criteria: tuple[str, ...]
    claim_unlocked: tuple[str, ...]
    storage_policy: str


def build_evidence_contracts(
    gate_steps: Iterable[GateExecutionStep] = GATE_EXECUTION_QUEUE,
    algorithm_steps: Iterable[AlgorithmExecutionStep] = ALGORITHM_EXECUTION_QUEUE,
) -> tuple[EvidenceContract, ...]:
    contracts = [
        _gate_contract(step)
        for step in gate_steps
    ]
    contracts.extend(_algorithm_contract(step) for step in algorithm_steps)
    return tuple(contracts)


def evidence_ids(contracts: Iterable[EvidenceContract] | None = None) -> tuple[str, ...]:
    entries = build_evidence_contracts() if contracts is None else tuple(contracts)
    return tuple(entry.evidence_id for entry in entries)


def markdown_table(contracts: Iterable[EvidenceContract] | None = None) -> str:
    entries = build_evidence_contracts() if contracts is None else tuple(contracts)
    rows = [
        "| Evidence | Source | Kind | Required Artifacts | Validation Commands | "
        "Success Criteria | Claim Unlocked | Storage Policy |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        rows.append(
            "| "
            f"`{entry.evidence_id}` | "
            f"`{entry.source_step_id}` | "
            f"{entry.source_kind} | "
            f"{_join(entry.required_artifacts)} | "
            f"{_join(entry.validation_commands)} | "
            f"{_join(entry.success_criteria)} | "
            f"{_join(entry.claim_unlocked)} | "
            f"{entry.storage_policy} |"
        )
    return "\n".join(rows)


def _gate_contract(step: GateExecutionStep) -> EvidenceContract:
    return EvidenceContract(
        evidence_id=f"evidence:{step.step_id}",
        source_step_id=step.step_id,
        source_kind="dataset_gate",
        required_artifacts=step.expected_artifacts,
        validation_commands=step.command_template,
        success_criteria=step.done_check,
        claim_unlocked=step.unblock_next,
        storage_policy=_gate_storage_policy(step),
    )


def _algorithm_contract(step: AlgorithmExecutionStep) -> EvidenceContract:
    return EvidenceContract(
        evidence_id=f"evidence:{step.step_id}",
        source_step_id=step.step_id,
        source_kind="algorithm_step",
        required_artifacts=step.expected_artifacts,
        validation_commands=step.command_template,
        success_criteria=step.done_check,
        claim_unlocked=(step.claim_boundary,),
        storage_policy=_algorithm_storage_policy(step),
    )


def _gate_storage_policy(step: GateExecutionStep) -> str:
    if step.step_id.startswith("G0"):
        return "Public fixture validation logs may be committed when small; generated artifacts stay reproducible."
    return (
        "DWC/PPU outputs stay under STARVLA_DWC_WORKDIR or private scratch; "
        "commit only commands, summaries, and public-safe fixtures."
    )


def _algorithm_storage_policy(step: AlgorithmExecutionStep) -> str:
    if step.priority == "P2":
        return "Backlog evidence stays in review notes until the method is promoted by implementation lock."
    return (
        "Public configs and field-mapping notes may be committed; checkpoints, "
        "private manifests, and metric outputs stay referenced by artifact path."
    )


def _join(values: tuple[str, ...]) -> str:
    return "<br>".join(values)
