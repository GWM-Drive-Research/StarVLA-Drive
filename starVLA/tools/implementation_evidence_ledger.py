"""Build a StarVLA-Drive implementation evidence ledger.

The ledger is the post-review execution companion: it ties the locked dataset
gates, algorithm steps, evidence contracts, trainability artifacts, and official
benchmark gates into one public-safe JSON/Markdown report.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.algorithm_execution_plan import ALGORITHM_EXECUTION_QUEUE, AlgorithmExecutionStep
from starVLA.dwc_gate_plan import DWC_GATE_PLAN, DwcGateEntry
from starVLA.evidence_plan import EvidenceContract, build_evidence_contracts
from starVLA.gate_execution_plan import GATE_EXECUTION_QUEUE, GateExecutionStep
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.audit_training_eval_coverage import build_training_eval_coverage
from starVLA.tools.resolve_implementation_plan import (
    build_default_locked_implementation_plan,
    build_implementation_plan,
)

FORMAT_VERSION = "starvla_drive_implementation_evidence_ledger_v1"


def build_implementation_evidence_ledger(
    *,
    trainability_artifacts: Sequence[str | Path] = (),
    leaderboard_artifacts: Sequence[str | Path] = (),
    official_gates_artifact: str | Path | None = None,
    required_trainability_scope: str = "any",
    recommended_preview: bool = False,
) -> dict[str, Any]:
    """Return a review-lock-aware evidence ledger for implementation runs."""

    implementation_plan = (
        build_default_locked_implementation_plan()
        if recommended_preview
        else build_implementation_plan()
    )
    coverage = build_training_eval_coverage(
        trainability_artifacts=trainability_artifacts,
        leaderboard_artifacts=leaderboard_artifacts,
        official_gates_artifact=official_gates_artifact,
        required_trainability_scope=required_trainability_scope,
    )
    contracts = {contract.source_step_id: contract for contract in build_evidence_contracts()}
    active_ids = _step_ids(implementation_plan.get("active_gate_steps", ())) | _step_ids(
        implementation_plan.get("active_algorithm_steps", ())
    )
    backlog_ids = _step_ids(implementation_plan.get("backlog_gate_steps", ())) | _step_ids(
        implementation_plan.get("backlog_algorithm_steps", ())
    )
    completed_ids = _step_ids(implementation_plan.get("completed_gate_steps", ())) | _step_ids(
        implementation_plan.get("completed_algorithm_steps", ())
    )
    framework_evidence = _framework_evidence(coverage)
    official_status = _official_statuses(coverage)

    dataset_gates = [
        _dataset_gate_row(
            step=step,
            dwc_gate=_dwc_gate(step.gate_id),
            contract=contracts[step.step_id],
            active_ids=active_ids,
            backlog_ids=backlog_ids,
            completed_ids=completed_ids,
            framework_evidence=framework_evidence,
            official_status=official_status,
        )
        for step in GATE_EXECUTION_QUEUE
    ]
    algorithm_steps = [
        _algorithm_step_row(
            step=step,
            contract=contracts[step.step_id],
            active_ids=active_ids,
            backlog_ids=backlog_ids,
            completed_ids=completed_ids,
            framework_evidence=framework_evidence,
            official_status=official_status,
        )
        for step in ALGORITHM_EXECUTION_QUEUE
    ]
    return {
        "format": FORMAT_VERSION,
        "implementation_locked": bool(implementation_plan.get("implementation_locked")),
        "recommended_preview": recommended_preview,
        "next_action": implementation_plan.get("next_action", "unknown"),
        "required_trainability_scope": required_trainability_scope,
        "summary": _summary(
            coverage=coverage,
            dataset_gates=dataset_gates,
            algorithm_steps=algorithm_steps,
        ),
        "coverage_summary": coverage["summary"],
        "dataset_gates": dataset_gates,
        "algorithm_steps": algorithm_steps,
        "official_metrics": coverage["official_metrics"],
        "claim_boundary": (
            "A row is execution-ready only when its evidence_status is backed by the listed artifacts. "
            "Official/SOTA claims still require benchmark-specific official artifacts, not just finite loss."
        ),
    }


def render_markdown_ledger(ledger: Mapping[str, Any]) -> str:
    """Render an implementation evidence ledger as compact Markdown."""

    summary = ledger["summary"]
    lines = [
        "# StarVLA-Drive Implementation Evidence Ledger",
        "",
        f"- Implementation locked: `{ledger['implementation_locked']}`",
        f"- Recommended preview: `{ledger['recommended_preview']}`",
        f"- Next action: `{ledger['next_action']}`",
        f"- Required trainability scope: `{ledger['required_trainability_scope']}`",
        f"- Active dataset gates ready: {summary['active_dataset_gates_ready']}/{summary['active_dataset_gates']}",
        f"- Active algorithm steps ready: {summary['active_algorithm_steps_ready']}/{summary['active_algorithm_steps']}",
        "- Completed algorithm steps ready: "
        f"{summary['completed_algorithm_steps_ready']}/{summary['completed_algorithm_steps']}",
        f"- Official ready gates: {summary['official_ready']}",
        f"- Official pending gates: {summary['official_pending']}",
        "",
        "## Dataset Gates",
        "",
        "| Step | Gate | Lock Scope | Evidence Status | Required Frameworks | Official Gate |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in ledger["dataset_gates"]:
        lines.append(
            "| "
            f"`{_escape(row['step_id'])}` | "
            f"`{_escape(row['gate_id'])}` | "
            f"`{_escape(row['lock_scope'])}` | "
            f"`{_escape(row['evidence_status'])}` | "
            f"{_inline_code_list(row['required_frameworks'])} | "
            f"`{_escape(row['official_gate_status'])}` |"
        )
    lines.extend(
        (
            "",
            "## Algorithm Steps",
            "",
            "| Step | Lock Scope | Evidence Status | Passed Frameworks | Missing Frameworks | Official Gate |",
            "| --- | --- | --- | --- | --- | --- |",
        )
    )
    for row in ledger["algorithm_steps"]:
        lines.append(
            "| "
            f"`{_escape(row['step_id'])}` | "
            f"`{_escape(row['lock_scope'])}` | "
            f"`{_escape(row['evidence_status'])}` | "
            f"{_inline_code_list(row['passed_frameworks'])} | "
            f"{_inline_code_list(row['missing_frameworks'])} | "
            f"`{_escape(row['official_gate_status'])}` |"
        )
    lines.extend(("", "## Claim Boundary", "", str(ledger["claim_boundary"])))
    return "\n".join(lines)


def write_implementation_evidence_ledger(
    ledger: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write the ledger to JSON and/or Markdown."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_ledger(ledger) + "\n", encoding="utf-8")


def _dataset_gate_row(
    *,
    step: GateExecutionStep,
    dwc_gate: DwcGateEntry | None,
    contract: EvidenceContract,
    active_ids: set[str],
    backlog_ids: set[str],
    completed_ids: set[str],
    framework_evidence: Mapping[str, Mapping[str, Any]],
    official_status: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    required_frameworks = _gate_required_frameworks(step=step, dwc_gate=dwc_gate)
    required_scope = _gate_required_scope(step=step, dwc_gate=dwc_gate)
    passed = tuple(
        framework
        for framework in required_frameworks
        if _framework_has_scope(framework, framework_evidence, required_scope=required_scope)
    )
    missing = tuple(framework for framework in required_frameworks if framework not in passed)
    official_gate_status = _official_gate_status(step.gate_id, official_status)
    return {
        "step_id": step.step_id,
        "gate_id": step.gate_id,
        "priority": step.priority,
        "lock_scope": _lock_scope(
            step.step_id,
            active_ids=active_ids,
            backlog_ids=backlog_ids,
            completed_ids=completed_ids,
        ),
        "plan_status": step.status,
        "evidence_id": contract.evidence_id,
        "evidence_status": _gate_evidence_status(
            step=step,
            required_frameworks=required_frameworks,
            missing_frameworks=missing,
            official_gate_status=official_gate_status,
        ),
        "required_frameworks": list(required_frameworks),
        "passed_frameworks": list(passed),
        "missing_frameworks": list(missing),
        "official_gate_status": official_gate_status,
        "required_artifacts": list(contract.required_artifacts),
        "claim_unlocked": list(contract.claim_unlocked),
    }


def _algorithm_step_row(
    *,
    step: AlgorithmExecutionStep,
    contract: EvidenceContract,
    active_ids: set[str],
    backlog_ids: set[str],
    completed_ids: set[str],
    framework_evidence: Mapping[str, Mapping[str, Any]],
    official_status: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    passed = tuple(
        framework
        for framework in step.framework_names
        if _framework_has_scope(framework, framework_evidence, required_scope=None)
    )
    missing = tuple(framework for framework in step.framework_names if framework not in passed)
    official_gate_status = _official_gate_status(step.first_dataset_gate, official_status)
    return {
        "step_id": step.step_id,
        "priority": step.priority,
        "lock_scope": _lock_scope(
            step.step_id,
            active_ids=active_ids,
            backlog_ids=backlog_ids,
            completed_ids=completed_ids,
        ),
        "plan_status": step.status,
        "evidence_id": contract.evidence_id,
        "evidence_status": _algorithm_evidence_status(
            step=step,
            passed_frameworks=passed,
            missing_frameworks=missing,
            official_gate_status=official_gate_status,
        ),
        "frameworks": list(step.framework_names),
        "passed_frameworks": list(passed),
        "missing_frameworks": list(missing),
        "official_gate_status": official_gate_status,
        "required_artifacts": list(contract.required_artifacts),
        "claim_boundary": step.claim_boundary,
    }


def _gate_evidence_status(
    *,
    step: GateExecutionStep,
    required_frameworks: Sequence[str],
    missing_frameworks: Sequence[str],
    official_gate_status: str,
) -> str:
    if step.gate_id == "dwc-navsim-official" and official_gate_status == "official_ready":
        return "official_metric_ready"
    if required_frameworks and not missing_frameworks:
        return "trainability_ready"
    if step.status.startswith("passed"):
        return "plan_status_passed_artifact_required"
    if required_frameworks and missing_frameworks:
        return "trainability_partial_or_missing"
    return "contract_defined"


def _algorithm_evidence_status(
    *,
    step: AlgorithmExecutionStep,
    passed_frameworks: Sequence[str],
    missing_frameworks: Sequence[str],
    official_gate_status: str,
) -> str:
    reference_metric_steps = {"A0-navsim-baselines", "A4-last-vla-latent-reasoning"}
    if step.step_id in reference_metric_steps and official_gate_status == "official_ready":
        if missing_frameworks:
            return "official_metric_ready_trainability_partial"
        return "trainability_and_reference_official_metric_ready"
    if step.framework_names and not missing_frameworks:
        return "trainability_ready"
    if passed_frameworks:
        return "trainability_partial"
    return "contract_defined"


def _summary(
    *,
    coverage: Mapping[str, Any],
    dataset_gates: Sequence[Mapping[str, Any]],
    algorithm_steps: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    active_dataset_gates = [row for row in dataset_gates if row["lock_scope"] == "active"]
    active_algorithm_steps = [row for row in algorithm_steps if row["lock_scope"] == "active"]
    completed_dataset_gates = [row for row in dataset_gates if row["lock_scope"] == "completed"]
    completed_algorithm_steps = [row for row in algorithm_steps if row["lock_scope"] == "completed"]
    official_summary = coverage["official_metrics"]["summary"]
    return {
        "active_dataset_gates": len(active_dataset_gates),
        "active_dataset_gates_ready": sum(_row_ready(row) for row in active_dataset_gates),
        "active_algorithm_steps": len(active_algorithm_steps),
        "active_algorithm_steps_ready": sum(_row_ready(row) for row in active_algorithm_steps),
        "completed_dataset_gates": len(completed_dataset_gates),
        "completed_dataset_gates_ready": sum(_row_ready(row) for row in completed_dataset_gates),
        "completed_algorithm_steps": len(completed_algorithm_steps),
        "completed_algorithm_steps_ready": sum(_row_ready(row) for row in completed_algorithm_steps),
        "planned_reproduction_frameworks": coverage["summary"]["planned_reproduction_frameworks"],
        "trainable_reproduction_frameworks": coverage["summary"]["trainable_reproduction_frameworks"],
        "missing_reproduction_frameworks": list(coverage["summary"]["missing_reproduction_frameworks"]),
        "official_ready": int(official_summary.get("official_ready", 0) or 0),
        "official_pending": int(official_summary.get("official_pending", 0) or 0),
        "invalid_official_artifacts": int(official_summary.get("invalid_artifacts", 0) or 0),
    }


def _row_ready(row: Mapping[str, Any]) -> bool:
    return str(row.get("evidence_status", "")).endswith("_ready")


def _framework_evidence(coverage: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    evidence: dict[str, Mapping[str, Any]] = {}
    for row in coverage.get("observed_trainability_frameworks", ()):
        if isinstance(row, Mapping):
            evidence[str(row.get("framework", ""))] = row
    for row in coverage.get("frameworks", ()):
        if isinstance(row, Mapping) and str(row.get("framework", "")) not in evidence:
            evidence[str(row.get("framework", ""))] = row
    return evidence


def _framework_has_scope(
    framework: str,
    framework_evidence: Mapping[str, Mapping[str, Any]],
    *,
    required_scope: str | None,
) -> bool:
    row = framework_evidence.get(framework)
    if row is None or row.get("trainability_status") != "passed":
        return False
    if required_scope is None:
        return True
    scopes = row.get("passing_scopes", ())
    return isinstance(scopes, list) and required_scope in scopes


def _gate_required_frameworks(*, step: GateExecutionStep, dwc_gate: DwcGateEntry | None) -> tuple[str, ...]:
    if step.gate_id == "public-fixture-trainability":
        return tuple(entry.framework_name for entry in REPRODUCTION_PLAN)
    return tuple(dwc_gate.train_smoke_frameworks) if dwc_gate is not None else ()


def _gate_required_scope(*, step: GateExecutionStep, dwc_gate: DwcGateEntry | None) -> str | None:
    if step.gate_id == "public-fixture-trainability":
        return "public_fixture"
    if dwc_gate is not None:
        return "real_or_private_scratch"
    return None


def _official_statuses(coverage: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    statuses = {}
    for gate in coverage["official_metrics"].get("gates", ()):
        if isinstance(gate, Mapping):
            statuses[str(gate.get("benchmark", ""))] = gate
    return statuses


def _official_gate_status(gate_id: str, official_status: Mapping[str, Mapping[str, Any]]) -> str:
    benchmark = {
        "dwc-navsim-official": "navsim",
        "dwc-waymo-e2e-shard": "waymo_e2e",
        "dwc-bench2drive-route": "bench2drive",
    }.get(gate_id)
    if benchmark is None:
        return "not_applicable"
    gate = official_status.get(benchmark)
    if gate is None:
        return "artifact_missing"
    if bool(gate.get("official_claim_ready")):
        return "official_ready"
    return str(gate.get("status", "pending"))


def _dwc_gate(gate_id: str) -> DwcGateEntry | None:
    return next((entry for entry in DWC_GATE_PLAN if entry.gate_id == gate_id), None)


def _step_ids(rows: object) -> set[str]:
    if not isinstance(rows, Sequence):
        return set()
    return {str(row.get("step_id")) for row in rows if isinstance(row, Mapping) and row.get("step_id")}


def _lock_scope(
    step_id: str,
    *,
    active_ids: set[str],
    backlog_ids: set[str],
    completed_ids: set[str],
) -> str:
    if step_id in active_ids:
        return "active"
    if step_id in backlog_ids:
        return "backlog"
    if step_id in completed_ids:
        return "completed"
    return "not_in_locked_plan"


def _inline_code_list(values: object) -> str:
    if not isinstance(values, list) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a StarVLA-Drive implementation evidence ledger.")
    parser.add_argument("--trainability-artifact", action="append", default=[])
    parser.add_argument("--leaderboard-artifact", action="append", default=[])
    parser.add_argument("--official-gates-artifact")
    parser.add_argument(
        "--required-trainability-scope",
        choices=("any", "public_fixture", "real_or_private_scratch"),
        default="any",
    )
    parser.add_argument("--recommended-preview", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    ledger = build_implementation_evidence_ledger(
        trainability_artifacts=args.trainability_artifact,
        leaderboard_artifacts=args.leaderboard_artifact,
        official_gates_artifact=args.official_gates_artifact,
        required_trainability_scope=args.required_trainability_scope,
        recommended_preview=args.recommended_preview,
    )
    write_implementation_evidence_ledger(
        ledger,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    print(json.dumps(ledger["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
