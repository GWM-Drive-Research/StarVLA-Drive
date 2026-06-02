"""Export a unified StarVLA-Drive review packet."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from starVLA.algorithm_coverage_plan import ALGORITHM_COVERAGE_PLAN
from starVLA.algorithm_coverage_plan import markdown_table as algorithm_coverage_markdown_table
from starVLA.algorithm_execution_plan import ALGORITHM_EXECUTION_QUEUE
from starVLA.algorithm_execution_plan import markdown_table as algorithm_execution_markdown_table
from starVLA.dataset_plan import DATASET_PLAN
from starVLA.dataset_plan import markdown_table as dataset_markdown_table
from starVLA.dwc_gate_plan import DWC_GATE_PLAN
from starVLA.dwc_gate_plan import markdown_table as dwc_gate_markdown_table
from starVLA.eval.official_benchmark_gates import build_official_benchmark_gates
from starVLA.eval.official_benchmark_gates import render_markdown_gates as official_gate_markdown_table
from starVLA.evidence_plan import build_evidence_contracts
from starVLA.evidence_plan import markdown_table as evidence_markdown_table
from starVLA.external_vla_sources import all_vla_sources
from starVLA.external_vla_sources import markdown_table as external_vla_source_markdown_table
from starVLA.gate_execution_plan import GATE_EXECUTION_QUEUE
from starVLA.gate_execution_plan import markdown_table as gate_execution_markdown_table
from starVLA.native_layout_plan import (
    NATIVE_LAYOUT_PLAN,
    layout_tree,
)
from starVLA.native_layout_plan import (
    markdown_table as native_layout_markdown_table,
)
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.reproduction_plan import markdown_table as reproduction_markdown_table
from starVLA.roadmap_plan import (
    REVIEW_DECISION_TEMPLATE_PATH,
    ROADMAP_PLAN,
    done_definition,
    recommended_decision_locks,
    review_decision_impacts,
    review_questions,
    review_scope_checklist,
)
from starVLA.roadmap_plan import (
    markdown_table as roadmap_markdown_table,
)
from starVLA.traceability_plan import TRACEABILITY_PLAN
from starVLA.traceability_plan import markdown_table as traceability_markdown_table


def _json_payload() -> dict[str, object]:
    return {
        "native_layout": [asdict(entry) for entry in NATIVE_LAYOUT_PLAN],
        "datasets": [asdict(entry) for entry in DATASET_PLAN],
        "dwc_gates": [asdict(entry) for entry in DWC_GATE_PLAN],
        "gate_execution_queue": [asdict(entry) for entry in GATE_EXECUTION_QUEUE],
        "algorithms": [asdict(entry) for entry in REPRODUCTION_PLAN],
        "algorithm_coverage": [asdict(entry) for entry in ALGORITHM_COVERAGE_PLAN],
        "algorithm_execution_queue": [asdict(entry) for entry in ALGORITHM_EXECUTION_QUEUE],
        "evidence_contracts": [asdict(entry) for entry in build_evidence_contracts()],
        "official_benchmark_gates": [entry.to_dict() for entry in build_official_benchmark_gates()],
        "external_vla_sources": [asdict(entry) for entry in all_vla_sources()],
        "roadmap": [asdict(entry) for entry in ROADMAP_PLAN],
        "traceability": [asdict(entry) for entry in TRACEABILITY_PLAN],
        "decision_template_path": REVIEW_DECISION_TEMPLATE_PATH,
        "review_questions": list(review_questions()),
        "review_scope_checklist": [asdict(entry) for entry in review_scope_checklist()],
        "recommended_decision_locks": [asdict(entry) for entry in recommended_decision_locks()],
        "review_decision_impacts": [asdict(entry) for entry in review_decision_impacts()],
        "review_evidence_bundle_artifacts": list(_review_evidence_bundle_artifacts()),
        "recommended_implementation_queue_preview": _recommended_queue_preview_payload(),
        "done_definition": list(done_definition()),
    }


def _markdown_packet() -> str:
    question_lines = "\n".join(f"{idx}. {question}" for idx, question in enumerate(review_questions(), start=1))
    done_lines = "\n".join(f"- {item}" for item in done_definition())
    recommendation_rows = ["| Key | Recommended Value | Rationale |", "| --- | --- | --- |"]
    for recommendation in recommended_decision_locks():
        recommendation_rows.append(
            "| "
            f"`{recommendation.key}` | "
            f"`{recommendation.recommended_value}` | "
            f"{recommendation.rationale} |"
        )
    recommendation_lines = "\n".join(recommendation_rows)
    recommendation_assignments = "\n".join(
        f"{recommendation.key} = {recommendation.recommended_value}"
        for recommendation in recommended_decision_locks()
    )
    impact_rows = [
        "| Key | Recommended | Affected Gates | Algorithm Steps | Implementation Effect | Change Cost |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for impact in review_decision_impacts():
        affected_gates = "<br>".join(f"`{gate}`" for gate in impact.affected_gates)
        affected_steps = "<br>".join(f"`{step}`" for step in impact.affected_algorithm_steps)
        impact_rows.append(
            "| "
            f"`{impact.key}` | "
            f"`{impact.recommended_value}` | "
            f"{affected_gates} | "
            f"{affected_steps} | "
            f"{impact.implementation_effect} | "
            f"{impact.change_cost} |"
        )
    impact_lines = "\n".join(impact_rows)
    scope_rows = ["| Key | Review Scope | Required References |", "| --- | --- | --- |"]
    for item in review_scope_checklist():
        refs = "<br>".join(f"`{ref}`" for ref in item.required_refs)
        scope_rows.append(f"| `{item.key}` | {item.label} | {refs} |")
    scope_lines = "\n".join(scope_rows)
    allowed_value_rows = ["| Key | Allowed Values |", "| --- | --- |"]
    for impact in review_decision_impacts():
        allowed_values = "<br>".join(f"`{value}`" for value in (impact.recommended_value, *impact.alternatives))
        allowed_value_rows.append(f"| `{impact.key}` | {allowed_values} |")
    allowed_value_lines = "\n".join(allowed_value_rows)
    checklist_lines = "\n".join(
        (
            "- Confirm the six review questions are answered in `docs/starvla_drive_review_decisions.md`.",
            "- After review, run `python3 -m starVLA.tools.validate_review_plan --require-lock`.",
            "- Confirm every public non-private dataset has fixture trainability and every P0/P1 dataset has a "
            "DWC gate entry.",
            "- Confirm no NAVSIM, Waymo, or Bench2Drive metric claim is made without an official artifact.",
            "- Confirm emerging 2026 algorithms are either promoted to first-class scope or left as tracked backlog.",
            "- Confirm all private paths stay behind environment variables or ignored local overrides.",
        )
    )
    return "\n\n".join(
        (
            "# StarVLA-Drive Review Packet",
            "## Native Folder Layout\n\n"
            "```text\n"
            + layout_tree(NATIVE_LAYOUT_PLAN)
            + "\n```\n\n"
            + native_layout_markdown_table(NATIVE_LAYOUT_PLAN),
            "## Dataset Trainability Matrix\n\n" + dataset_markdown_table(DATASET_PLAN),
            "## DWC Dataset Gate Matrix\n\n" + dwc_gate_markdown_table(DWC_GATE_PLAN),
            "## Gate Execution Queue\n\n" + gate_execution_markdown_table(GATE_EXECUTION_QUEUE),
            "## Algorithm Reproduction Matrix\n\n" + reproduction_markdown_table(REPRODUCTION_PLAN),
            "## Current Algorithm Coverage Audit\n\n"
            + algorithm_coverage_markdown_table(ALGORITHM_COVERAGE_PLAN),
            "## Algorithm Execution Queue\n\n" + algorithm_execution_markdown_table(ALGORITHM_EXECUTION_QUEUE),
            "## External VLA/WMA Source Audit\n\n"
            "This table records which public upstream repositories are cloned under `third_party/`, "
            "which ones only have project pages or technical reports, and which StarVLA compatibility "
            "framework owns the canonical-manifest smoke implementation. A cloned repository is source "
            "evidence only; faithful reproduction still needs recipe/checkpoint conversion and official metrics.\n\n"
            + external_vla_source_markdown_table()
            + "\n\nRun `python3 -m starVLA.tools.audit_upstream_reproduction_readiness` after cloning "
            "sources to inspect training/eval/config/dependency/checkpoint surfaces for faithful-reproduction "
            "candidate review.",
            "## Evidence Contract Matrix\n\n" + evidence_markdown_table(),
            "## Official Benchmark Gate Matrix\n\n"
            "The table below is rendered without private artifacts. It should stay pending in public docs; "
            "DWC/local runs promote rows only by passing explicit artifact paths to "
            "`starVLA.eval.official_benchmark_gates`.\n\n"
            + official_gate_markdown_table(build_official_benchmark_gates()),
            "## Review Evidence Bundle Artifact Catalog\n\n" + _review_evidence_bundle_artifact_markdown(),
            "## Roadmap Gates\n\n" + roadmap_markdown_table(ROADMAP_PLAN),
            "## Requirement Traceability\n\n" + traceability_markdown_table(TRACEABILITY_PLAN),
            "## Review Decision Impact Matrix\n\n" + impact_lines,
            "## Review Scope Checklist\n\n" + scope_lines,
            "## Allowed Review Lock Values\n\n" + allowed_value_lines,
            "## Recommended Implementation Queue Preview\n\n" + _recommended_queue_preview_markdown(),
            "## Recommended Decision Locks\n\n"
            + recommendation_lines
            + "\n\n```text\n"
            + recommendation_assignments
            + "\n```",
            "## Review Checklist\n\n" + checklist_lines,
            "## Review Decision Template\n\nUse `" + REVIEW_DECISION_TEMPLATE_PATH + "` to record review decisions.",
            "## Validation Command\n\n```bash\n"
            "python3 -m starVLA.tools.audit_drive_goal_readiness\n"
            "python3 -m starVLA.tools.audit_drive_goal_readiness \\\n"
            "  --review-state outputs/review_evidence/review_state.json \\\n"
            "  --sota-training-matrix outputs/review_evidence/sota_training_matrix.json \\\n"
            "  --implementation-ledger outputs/review_evidence/implementation_evidence_ledger.json \\\n"
            "  --p2-pretraining-trainability \"$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY\"\n"
            "python3 -m starVLA.tools.validate_review_plan\n```",
            "## Review Questions\n\n" + question_lines,
            "## Done Definition\n\n" + done_lines,
        )
    )


def _review_evidence_bundle_artifacts() -> tuple[dict[str, str], ...]:
    return (
        {
            "artifact": "bundle.json",
            "producer": "starVLA.tools.build_review_evidence_bundle",
            "purpose": "Top-level index with artifact paths, selected cases, devices, and summary counts.",
            "claim_boundary": "Use referenced artifacts for claims; the bundle index alone is not metric evidence.",
        },
        {
            "artifact": "trainability.json",
            "producer": "starVLA.tools.run_trainability_smoke",
            "purpose": "Finite loss, backward, and parameter-update evidence for selected dataset/framework cases.",
            "claim_boundary": "Proves trainability for the selected scope, not SOTA or official benchmark quality.",
        },
        {
            "artifact": "leaderboard.json",
            "producer": "starVLA.eval.unified_leaderboard",
            "purpose": "Unified cross-dataset comparison rows with dataset, framework, metric scope, and claim level.",
            "claim_boundary": "Fixture rows stay smoke-only; official rows require benchmark-specific artifacts.",
        },
        {
            "artifact": "official_benchmark_gates.json",
            "producer": "starVLA.eval.official_benchmark_gates",
            "purpose": "NAVSIM, Waymo, Bench2Drive, and nuScenes gate status from supplied official artifacts.",
            "claim_boundary": "Rows remain pending until artifact paths are supplied and validated.",
        },
        {
            "artifact": "official_blockers.json",
            "producer": "starVLA.tools.audit_official_blockers",
            "purpose": "Preflight status showing which official benchmark claims are ready or blocked.",
            "claim_boundary": "Blocked rows are explicit no-claim rows, not failures of the training contract.",
        },
        {
            "artifact": "official_remediation_plan.json",
            "producer": "starVLA.tools.export_official_remediation_plan",
            "purpose": "Concrete commands and expected artifacts needed to unblock official benchmark claims.",
            "claim_boundary": (
                "This is an execution plan; it becomes evidence only after the commands produce artifacts."
            ),
        },
        {
            "artifact": "sota_readiness.json",
            "producer": "starVLA.tools.audit_dwc_sota_readiness",
            "purpose": "Per-framework readiness audit combining trainability, leaderboard, gates, and blockers.",
            "claim_boundary": "SOTA-ready requires real trainability and matching official metric evidence.",
        },
        {
            "artifact": "algorithm_promotion_plan.json",
            "producer": "starVLA.tools.export_algorithm_promotion_plan",
            "purpose": "Per-framework promotion status and next remediation step for algorithm claims.",
            "claim_boundary": "Compatibility smoke is not promoted to faithful reproduction without official metrics.",
        },
        {
            "artifact": "sota_training_matrix.json",
            "producer": "starVLA.tools.export_sota_training_matrix",
            "purpose": (
                "Strict per-framework training matrix joining launch commands, DWC trainability, "
                "official metrics, claim level, and remaining blockers."
            ),
            "claim_boundary": (
                "A row is standard-SOTA-ready only when command metadata, real trainability, "
                "official metric evidence, and faithful reproduction claim level all match."
            ),
        },
        {
            "artifact": "review_state.json",
            "producer": "starVLA.tools.export_review_state",
            "purpose": (
                "Single reviewer-facing state joining dataset launch status, framework readiness, "
                "official metric gates, and remaining blockers."
            ),
            "claim_boundary": (
                "Review-ready means evidence is organized for a decision; it is not a SOTA claim."
            ),
        },
        {
            "artifact": "goal_readiness.json",
            "producer": "starVLA.tools.audit_drive_goal_readiness",
            "purpose": (
                "Objective-level audit that maps review-state evidence onto the original user requirements."
            ),
            "claim_boundary": (
                "Goal readiness is blocked when dataset roots, official metrics, or reproduction claims "
                "remain unresolved."
            ),
        },
        {
            "artifact": "algorithm_dataset_traceability.json",
            "producer": "starVLA.tools.audit_algorithm_dataset_traceability",
            "purpose": "Algorithm-to-dataset coverage check so every framework has an explicit dataset gate.",
            "claim_boundary": "Coverage means planned or wired; readiness still depends on trainability and metrics.",
        },
        {
            "artifact": "external_vla_sources.json",
            "producer": "starVLA.tools.audit_external_vla_sources",
            "purpose": "Public upstream source audit covering cloned third_party repos and pending no-code projects.",
            "claim_boundary": "Source availability is not faithful reproduction or benchmark evidence.",
        },
        {
            "artifact": "upstream_reproduction_readiness.json",
            "producer": "starVLA.tools.audit_upstream_reproduction_readiness",
            "purpose": (
                "Cloned-repo readiness audit for upstream train, eval, config, dependency, license, "
                "dataset, and checkpoint surfaces."
            ),
            "claim_boundary": (
                "Faithful candidates are recipe-port candidates only; SOTA claims still require official "
                "metric artifacts and reviewed checkpoint/config conversion."
            ),
        },
        {
            "artifact": "implementation_evidence_ledger.json",
            "producer": "starVLA.tools.implementation_evidence_ledger",
            "purpose": "Review ledger joining trainability, eval, official gate, and implementation-plan evidence.",
            "claim_boundary": "Ledger rows summarize evidence and should not override benchmark-specific artifacts.",
        },
    )


def _review_evidence_bundle_artifact_markdown() -> str:
    rows = [
        "| Artifact | Producer | Purpose | Claim Boundary |",
        "| --- | --- | --- | --- |",
    ]
    for artifact in _review_evidence_bundle_artifacts():
        rows.append(
            "| "
            f"`{artifact['artifact']}` | "
            f"`{artifact['producer']}` | "
            f"{_markdown_cell(artifact['purpose'])} | "
            f"{_markdown_cell(artifact['claim_boundary'])} |"
        )
    return "\n\n".join(
        (
            "Run this public-safe command for a complete local review evidence chain:\n\n"
            "```bash\n"
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.build_review_evidence_bundle \\\n"
            "  --output-dir outputs/review_evidence\n"
            "```\n\n"
            "DWC or official metric artifacts may be supplied to the same command, but the default stays "
            "safe for open-source users and keeps official rows pending.",
            "\n".join(rows),
        )
    )


def _markdown_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>")


def _recommended_queue_preview_payload() -> dict[str, object]:
    from starVLA.tools.resolve_implementation_plan import build_default_locked_implementation_plan

    plan = build_default_locked_implementation_plan()
    return {
        "source": plan.get("preview_source", "recommended_decision_locks"),
        "active_gate_steps": plan["active_gate_steps"],
        "backlog_gate_steps": plan["backlog_gate_steps"],
        "active_algorithm_steps": plan["active_algorithm_steps"],
        "backlog_algorithm_steps": plan["backlog_algorithm_steps"],
        "completed_algorithm_steps": plan.get("completed_algorithm_steps", []),
        "active_evidence_contracts": plan["active_evidence_contracts"],
        "backlog_evidence_contracts": plan["backlog_evidence_contracts"],
        "completed_evidence_contracts": plan.get("completed_evidence_contracts", []),
        "decision_notes": plan["decision_notes"],
    }


def _recommended_queue_preview_markdown() -> str:
    preview = _recommended_queue_preview_payload()
    active_gate_lines = _step_lines(preview["active_gate_steps"])
    backlog_gate_lines = _step_lines(preview["backlog_gate_steps"])
    active_algorithm_lines = _step_lines(preview["active_algorithm_steps"])
    backlog_algorithm_lines = _step_lines(preview["backlog_algorithm_steps"])
    completed_algorithm_lines = _step_lines(preview["completed_algorithm_steps"])
    active_evidence_lines = _evidence_lines(preview["active_evidence_contracts"])
    backlog_evidence_lines = _evidence_lines(preview["backlog_evidence_contracts"])
    completed_evidence_lines = _evidence_lines(preview["completed_evidence_contracts"])
    note_lines = "\n".join(f"- {note}" for note in preview["decision_notes"])
    return "\n\n".join(
        (
            "This preview is generated from the recommended values above. It does not fill "
            "`docs/starvla_drive_review_decisions.md`; the implementation lock still requires review approval.",
            "Active dataset gates:\n" + active_gate_lines,
            "Backlog dataset gates:\n" + backlog_gate_lines,
            "Active algorithm steps:\n" + active_algorithm_lines,
            "Backlog algorithm steps:\n" + backlog_algorithm_lines,
            "Completed algorithm steps outside the active queue:\n" + completed_algorithm_lines,
            "Active evidence contracts:\n" + active_evidence_lines,
            "Backlog evidence contracts:\n" + backlog_evidence_lines,
            "Completed evidence contracts outside the active queue:\n" + completed_evidence_lines,
            "Decision notes:\n" + note_lines,
        )
    )


def _step_lines(steps: object) -> str:
    if not isinstance(steps, list) or not steps:
        return "- none"
    lines: list[str] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        step_id = step.get("step_id", "unknown")
        purpose = step.get("purpose") or step.get("algorithm_scope") or step.get("gate_id", "")
        lines.append(f"- `{step_id}`: {purpose}")
    return "\n".join(lines) if lines else "- none"


def _evidence_lines(contracts: object) -> str:
    if not isinstance(contracts, list) or not contracts:
        return "- none"
    lines: list[str] = []
    for contract in contracts:
        if not isinstance(contract, dict):
            continue
        evidence_id = contract.get("evidence_id", "unknown")
        source_step_id = contract.get("source_step_id", "unknown")
        lines.append(f"- `{evidence_id}` for `{source_step_id}`")
    return "\n".join(lines) if lines else "- none"


def render_review_plan(*, output_format: str = "markdown") -> str:
    if output_format == "markdown":
        return _markdown_packet()
    if output_format == "json":
        return json.dumps(_json_payload(), indent=2, sort_keys=True)
    raise ValueError(f"Unsupported output format: {output_format}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA-Drive review packet.")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown", help="Output format.")
    parser.add_argument("--output", help="Optional path to write the rendered packet instead of printing it.")
    args = parser.parse_args(argv)

    rendered = render_review_plan(output_format=args.format)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
