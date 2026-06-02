"""Validate the StarVLA-Drive review planning packet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from starVLA.algorithm_coverage_plan import ALGORITHM_COVERAGE_PLAN, algorithm_names
from starVLA.algorithm_execution_plan import (
    ALGORITHM_EXECUTION_QUEUE,
    covered_algorithm_names,
    covered_framework_names,
)
from starVLA.dataset_plan import DATASET_PLAN, P0, P1
from starVLA.dwc_gate_plan import DWC_GATE_PLAN
from starVLA.dwc_gate_plan import gate_ids as dwc_gate_ids
from starVLA.evidence_plan import build_evidence_contracts
from starVLA.gate_execution_plan import GATE_EXECUTION_QUEUE
from starVLA.native_layout_plan import NATIVE_LAYOUT_PLAN, NativeLayoutEntry
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.reproduction_plan import framework_names as reproduction_framework_names
from starVLA.roadmap_plan import (
    REVIEW_DECISION_TEMPLATE_PATH,
    decision_lock_keys,
    recommended_decision_locks,
    review_decision_impacts,
    review_questions,
    review_scope_checklist,
)
from starVLA.tools.export_latest_source_discovery import (
    DEFAULT_LATEST_SOURCE_DISCOVERY_JSON_PATH,
    DEFAULT_LATEST_SOURCE_DISCOVERY_MD_PATH,
    render_latest_source_discovery_json,
    render_latest_source_discovery_markdown,
)
from starVLA.tools.export_review_acceptance_matrix import (
    DEFAULT_REVIEW_ACCEPTANCE_MATRIX_PATH,
    render_review_acceptance_matrix,
)
from starVLA.tools.export_review_artifact_index import (
    DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH,
    DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH,
    render_review_artifact_index_json,
    render_review_artifact_index_markdown,
)
from starVLA.tools.export_review_brief import DEFAULT_REVIEW_BRIEF_PATH, render_review_brief
from starVLA.tools.export_review_checklist import (
    DEFAULT_REVIEW_CHECKLIST_JSON_PATH,
    DEFAULT_REVIEW_CHECKLIST_MD_PATH,
    render_review_checklist_json,
    render_review_checklist_markdown,
)
from starVLA.tools.export_review_handoff import (
    DEFAULT_REVIEW_HANDOFF_PATH,
    FULL_TRAINABILITY_PLAN_PATH,
    render_review_handoff,
)
from starVLA.tools.export_review_master_plan import (
    DEFAULT_REVIEW_MASTER_PLAN_PATH,
    render_review_master_plan,
)
from starVLA.tools.export_review_plan import render_review_plan

DEFAULT_PACKET_PATH = Path("docs/starvla_drive_review_packet.md")
DEFAULT_DECISION_PATH = Path(REVIEW_DECISION_TEMPLATE_PATH)
DEFAULT_MASTER_PLAN_PATH = Path(DEFAULT_REVIEW_MASTER_PLAN_PATH)
DEFAULT_REVIEW_PACKAGE_SUMMARY_JSON_PATH = Path("docs/starvla_drive_review_package_summary.json")
DEFAULT_REVIEW_PACKAGE_SUMMARY_MD_PATH = Path("docs/starvla_drive_review_package_summary.md")
DEFAULT_ACCEPTANCE_MATRIX_PATH = Path(DEFAULT_REVIEW_ACCEPTANCE_MATRIX_PATH)
DEFAULT_ARTIFACT_INDEX_JSON_PATH = Path(DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH)
DEFAULT_ARTIFACT_INDEX_MD_PATH = Path(DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH)
DEFAULT_HANDOFF_PATH = Path(DEFAULT_REVIEW_HANDOFF_PATH)
DEFAULT_BRIEF_PATH = Path(DEFAULT_REVIEW_BRIEF_PATH)
DEFAULT_CHECKLIST_JSON_PATH = Path(DEFAULT_REVIEW_CHECKLIST_JSON_PATH)
DEFAULT_CHECKLIST_MD_PATH = Path(DEFAULT_REVIEW_CHECKLIST_MD_PATH)
DEFAULT_RUNBOOK_PATH = Path("docs/starvla_drive_execution_runbook.md")
DEFAULT_CURRENT_REVIEW_STATE_JSON_PATH = Path("docs/starvla_drive_current_review_state.json")
DEFAULT_CURRENT_REVIEW_STATE_MD_PATH = Path("docs/starvla_drive_current_review_state.md")
DEFAULT_PLAN_COMPLETENESS_JSON_STATIC_PATH = Path("docs/starvla_drive_plan_completeness.json")
DEFAULT_PLAN_COMPLETENESS_MD_STATIC_PATH = Path("docs/starvla_drive_plan_completeness.md")
DEFAULT_GOAL_READINESS_JSON_PATH = Path("docs/starvla_drive_goal_readiness.json")
DEFAULT_GOAL_READINESS_MD_PATH = Path("docs/starvla_drive_goal_readiness.md")
DEFAULT_LATEST_SOURCE_DISCOVERY_JSON_STATIC_PATH = Path(DEFAULT_LATEST_SOURCE_DISCOVERY_JSON_PATH)
DEFAULT_LATEST_SOURCE_DISCOVERY_MD_STATIC_PATH = Path(DEFAULT_LATEST_SOURCE_DISCOVERY_MD_PATH)
DEFAULT_FULL_TRAINABILITY_PLAN_PATH = Path(FULL_TRAINABILITY_PLAN_PATH)
DEFAULT_README_PATH = Path("README.md")
STALE_REVIEW_PHRASES = ("four review questions", "4 review questions", "4 个 review")
DECISION_LOCK_KEYS = decision_lock_keys()
UNFILLED_DECISION_VALUES = {"", "tbd", "todo", "none", "null"}
REVIEW_SOURCE_PATHS = (
    "starVLA/dataset_plan.py",
    "starVLA/dwc_gate_plan.py",
    "starVLA/gate_execution_plan.py",
    "starVLA/native_layout_plan.py",
    "starVLA/reproduction_plan.py",
    "starVLA/algorithm_coverage_plan.py",
    "starVLA/algorithm_execution_plan.py",
    "starVLA/evidence_plan.py",
    "starVLA/roadmap_plan.py",
    "starVLA/traceability_plan.py",
)


def _check_path(path: str | None, label: str, issues: list[str]) -> None:
    if path and not Path(path).exists():
        issues.append(f"{label} does not exist: {path}")


def validate_review_plan(
    *,
    packet_path: Path | str = DEFAULT_PACKET_PATH,
    decision_path: Path | str = DEFAULT_DECISION_PATH,
    master_plan_path: Path | str = DEFAULT_MASTER_PLAN_PATH,
    acceptance_matrix_path: Path | str = DEFAULT_ACCEPTANCE_MATRIX_PATH,
    artifact_index_json_path: Path | str = DEFAULT_ARTIFACT_INDEX_JSON_PATH,
    artifact_index_md_path: Path | str = DEFAULT_ARTIFACT_INDEX_MD_PATH,
    handoff_path: Path | str = DEFAULT_HANDOFF_PATH,
    brief_path: Path | str = DEFAULT_BRIEF_PATH,
    checklist_json_path: Path | str = DEFAULT_CHECKLIST_JSON_PATH,
    checklist_md_path: Path | str = DEFAULT_CHECKLIST_MD_PATH,
    runbook_path: Path | str = DEFAULT_RUNBOOK_PATH,
    current_review_state_json_path: Path | str = DEFAULT_CURRENT_REVIEW_STATE_JSON_PATH,
    current_review_state_md_path: Path | str = DEFAULT_CURRENT_REVIEW_STATE_MD_PATH,
    plan_completeness_json_path: Path | str = DEFAULT_PLAN_COMPLETENESS_JSON_STATIC_PATH,
    plan_completeness_md_path: Path | str = DEFAULT_PLAN_COMPLETENESS_MD_STATIC_PATH,
    goal_readiness_json_path: Path | str = DEFAULT_GOAL_READINESS_JSON_PATH,
    goal_readiness_md_path: Path | str = DEFAULT_GOAL_READINESS_MD_PATH,
    latest_source_discovery_json_path: Path | str = DEFAULT_LATEST_SOURCE_DISCOVERY_JSON_STATIC_PATH,
    latest_source_discovery_md_path: Path | str = DEFAULT_LATEST_SOURCE_DISCOVERY_MD_STATIC_PATH,
    full_trainability_plan_path: Path | str = DEFAULT_FULL_TRAINABILITY_PLAN_PATH,
    readme_path: Path | str = DEFAULT_README_PATH,
    include_current_review_state: bool = True,
    require_lock: bool = False,
) -> list[str]:
    issues: list[str] = []
    packet = Path(packet_path)
    decision = Path(decision_path)
    master_plan = Path(master_plan_path)
    acceptance_matrix = Path(acceptance_matrix_path)
    artifact_index_json = Path(artifact_index_json_path)
    artifact_index_md = Path(artifact_index_md_path)
    handoff = Path(handoff_path)
    brief = Path(brief_path)
    checklist_json = Path(checklist_json_path)
    checklist_md = Path(checklist_md_path)
    runbook = Path(runbook_path)
    current_review_state_json = Path(current_review_state_json_path)
    current_review_state_md = Path(current_review_state_md_path)
    plan_completeness_json = Path(plan_completeness_json_path)
    plan_completeness_md = Path(plan_completeness_md_path)
    goal_readiness_json = Path(goal_readiness_json_path)
    goal_readiness_md = Path(goal_readiness_md_path)
    latest_source_discovery_json = Path(latest_source_discovery_json_path)
    latest_source_discovery_md = Path(latest_source_discovery_md_path)
    full_trainability_plan = Path(full_trainability_plan_path)
    readme = Path(readme_path)

    expected_packet = render_review_plan(output_format="markdown") + "\n"
    if not packet.exists():
        issues.append(f"review packet does not exist: {packet}")
    else:
        packet_text = packet.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("review packet", packet_text, issues)
        if packet_text != expected_packet:
            issues.append(f"review packet is not synced with generated output: {packet}")

    try:
        payload = json.loads(render_review_plan(output_format="json"))
    except json.JSONDecodeError as exc:
        issues.append(f"review JSON export is invalid: {exc}")
    else:
        for key in (
            "native_layout",
            "datasets",
            "dwc_gates",
            "gate_execution_queue",
            "algorithms",
            "algorithm_coverage",
            "algorithm_execution_queue",
            "evidence_contracts",
            "roadmap",
            "traceability",
            "review_questions",
            "review_scope_checklist",
            "recommended_decision_locks",
            "review_decision_impacts",
            "done_definition",
        ):
            if key not in payload:
                issues.append(f"review JSON export is missing key: {key}")
        _check_evidence_contracts_payload(payload, issues)

    if not decision.exists():
        issues.append(f"review decision template does not exist: {decision}")
    else:
        decision_text = decision.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("review decision template", decision_text, issues)
        for question in review_questions():
            if question not in decision_text:
                issues.append(f"review decision template missing review question: {question}")
        if "Recommended Defaults" not in decision_text:
            issues.append("review decision template missing Recommended Defaults section")
        if "Review Scope Checklist" not in decision_text:
            issues.append("review decision template missing Review Scope Checklist section")
        if "Allowed Review Lock Values" not in decision_text:
            issues.append("review decision template missing Allowed Review Lock Values section")
        if "Decision Impact Summary" not in decision_text:
            issues.append("review decision template missing Decision Impact Summary section")
        if "evidence_contracts" not in decision_text:
            issues.append("review decision template missing evidence contracts review item")
        if "starVLA/evidence_plan.py" not in decision_text:
            issues.append("review decision template missing evidence plan source reference")
        for item in review_scope_checklist():
            if item.key not in decision_text:
                issues.append(f"review decision template missing review scope item: {item.key}")
            for required_ref in item.required_refs:
                if required_ref not in decision_text:
                    issues.append(f"review decision template missing review scope reference: {required_ref}")
        for recommendation in recommended_decision_locks():
            expected = f"{recommendation.key} = {recommendation.recommended_value}"
            if expected not in decision_text:
                issues.append(f"review decision template missing recommended default: {expected}")
        for impact in review_decision_impacts():
            if impact.key not in decision_text:
                issues.append(f"review decision template missing decision impact key: {impact.key}")
            for value in (impact.recommended_value, *impact.alternatives):
                if value not in decision_text:
                    issues.append(f"review decision template missing allowed lock value: {value}")
        if "Implementation Lock" not in decision_text:
            issues.append("review decision template missing Implementation Lock section")
        if require_lock:
            _check_decision_lock(decision_text, issues)

    if not master_plan.exists():
        issues.append(f"review master plan does not exist: {master_plan}")
    else:
        master_plan_text = master_plan.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("review master plan", master_plan_text, issues)
        expected_master_plan = render_review_master_plan() + "\n"
        if master_plan_text != expected_master_plan:
            issues.append(f"review master plan is not synced with generated output: {master_plan}")
        for source in REVIEW_SOURCE_PATHS:
            if source not in master_plan_text:
                issues.append(f"review master plan missing generated source: {source}")
        for question in review_questions():
            if question not in master_plan_text:
                issues.append(f"review master plan missing review question: {question}")

    expected_acceptance_matrix = render_review_acceptance_matrix() + "\n"
    if not acceptance_matrix.exists():
        issues.append(f"review acceptance matrix does not exist: {acceptance_matrix}")
    else:
        acceptance_text = acceptance_matrix.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("review acceptance matrix", acceptance_text, issues)
        if acceptance_text != expected_acceptance_matrix:
            issues.append(
                f"review acceptance matrix is not synced with generated output: {acceptance_matrix}"
            )

    expected_artifact_index_json = render_review_artifact_index_json() + "\n"
    if not artifact_index_json.exists():
        issues.append(f"review artifact index JSON does not exist: {artifact_index_json}")
    else:
        artifact_index_json_text = artifact_index_json.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("review artifact index JSON", artifact_index_json_text, issues)
        if artifact_index_json_text != expected_artifact_index_json:
            issues.append(
                f"review artifact index JSON is not synced with generated output: {artifact_index_json}"
            )

    expected_artifact_index_md = render_review_artifact_index_markdown() + "\n"
    if not artifact_index_md.exists():
        issues.append(f"review artifact index Markdown does not exist: {artifact_index_md}")
    else:
        artifact_index_md_text = artifact_index_md.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("review artifact index Markdown", artifact_index_md_text, issues)
        if artifact_index_md_text != expected_artifact_index_md:
            issues.append(
                f"review artifact index Markdown is not synced with generated output: {artifact_index_md}"
            )

    expected_handoff = render_review_handoff() + "\n"
    if not handoff.exists():
        issues.append(f"review handoff does not exist: {handoff}")
    else:
        handoff_text = handoff.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("review handoff", handoff_text, issues)
        if handoff_text != expected_handoff:
            issues.append(f"review handoff is not synced with generated output: {handoff}")

    expected_brief = render_review_brief() + "\n"
    if not brief.exists():
        issues.append(f"review brief does not exist: {brief}")
    else:
        brief_text = brief.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("review brief", brief_text, issues)
        if brief_text != expected_brief:
            issues.append(f"review brief is not synced with generated output: {brief}")

    expected_checklist_json = render_review_checklist_json() + "\n"
    if not checklist_json.exists():
        issues.append(f"review checklist JSON does not exist: {checklist_json}")
    else:
        checklist_json_text = checklist_json.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("review checklist JSON", checklist_json_text, issues)
        if checklist_json_text != expected_checklist_json:
            issues.append(f"review checklist JSON is not synced with generated output: {checklist_json}")

    expected_checklist_md = render_review_checklist_markdown() + "\n"
    if not checklist_md.exists():
        issues.append(f"review checklist Markdown does not exist: {checklist_md}")
    else:
        checklist_md_text = checklist_md.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("review checklist Markdown", checklist_md_text, issues)
        if checklist_md_text != expected_checklist_md:
            issues.append(f"review checklist Markdown is not synced with generated output: {checklist_md}")

    from starVLA.tools.export_execution_runbook import render_execution_runbook

    expected_runbook = render_execution_runbook(use_recommended_preview=True) + "\n"
    if not runbook.exists():
        issues.append(f"execution runbook does not exist: {runbook}")
    else:
        runbook_text = runbook.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("execution runbook", runbook_text, issues)
        if runbook_text != expected_runbook:
            issues.append(f"execution runbook is not synced with generated output: {runbook}")

    if not readme.exists():
        issues.append(f"README does not exist: {readme}")
    else:
        readme_text = readme.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("README", readme_text, issues)
        _check_readme_review_entrypoint(readme_text, issues)

    if include_current_review_state:
        from starVLA.tools.export_current_review_state import (
            render_current_review_state_json,
            render_current_review_state_markdown,
        )

        expected_current_state_json = render_current_review_state_json() + "\n"
        if not current_review_state_json.exists():
            issues.append(f"current review state JSON does not exist: {current_review_state_json}")
        else:
            current_state_json_text = current_review_state_json.read_text(encoding="utf-8")
            _check_no_stale_review_phrases("current review state JSON", current_state_json_text, issues)
            if current_state_json_text != expected_current_state_json:
                issues.append(
                    f"current review state JSON is not synced with generated output: {current_review_state_json}"
                )

        expected_current_state_md = render_current_review_state_markdown() + "\n"
        if not current_review_state_md.exists():
            issues.append(f"current review state Markdown does not exist: {current_review_state_md}")
        else:
            current_state_md_text = current_review_state_md.read_text(encoding="utf-8")
            _check_no_stale_review_phrases("current review state Markdown", current_state_md_text, issues)
            if current_state_md_text != expected_current_state_md:
                issues.append(
                    f"current review state Markdown is not synced with generated output: {current_review_state_md}"
                )

        from starVLA.tools.audit_drive_goal_readiness import (
            render_drive_goal_readiness_json,
            render_drive_goal_readiness_markdown,
        )

        expected_goal_readiness_json = render_drive_goal_readiness_json() + "\n"
        if not goal_readiness_json.exists():
            issues.append(f"goal readiness JSON does not exist: {goal_readiness_json}")
        else:
            goal_readiness_json_text = goal_readiness_json.read_text(encoding="utf-8")
            _check_no_stale_review_phrases("goal readiness JSON", goal_readiness_json_text, issues)
            if goal_readiness_json_text != expected_goal_readiness_json:
                issues.append(
                    f"goal readiness JSON is not synced with generated output: {goal_readiness_json}"
                )

        expected_goal_readiness_md = render_drive_goal_readiness_markdown() + "\n"
        if not goal_readiness_md.exists():
            issues.append(f"goal readiness Markdown does not exist: {goal_readiness_md}")
        else:
            goal_readiness_md_text = goal_readiness_md.read_text(encoding="utf-8")
            _check_no_stale_review_phrases("goal readiness Markdown", goal_readiness_md_text, issues)
            if goal_readiness_md_text != expected_goal_readiness_md:
                issues.append(
                    f"goal readiness Markdown is not synced with generated output: {goal_readiness_md}"
                )

    from starVLA.tools.audit_review_plan_completeness import (
        render_review_plan_completeness_json,
        render_review_plan_completeness_markdown,
    )

    expected_plan_completeness_json = render_review_plan_completeness_json() + "\n"
    if not plan_completeness_json.exists():
        issues.append(f"plan completeness JSON does not exist: {plan_completeness_json}")
    else:
        plan_completeness_json_text = plan_completeness_json.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("plan completeness JSON", plan_completeness_json_text, issues)
        if plan_completeness_json_text != expected_plan_completeness_json:
            issues.append(f"plan completeness JSON is not synced with generated output: {plan_completeness_json}")

    expected_plan_completeness_md = render_review_plan_completeness_markdown() + "\n"
    if not plan_completeness_md.exists():
        issues.append(f"plan completeness Markdown does not exist: {plan_completeness_md}")
    else:
        plan_completeness_md_text = plan_completeness_md.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("plan completeness Markdown", plan_completeness_md_text, issues)
        if plan_completeness_md_text != expected_plan_completeness_md:
            issues.append(f"plan completeness Markdown is not synced with generated output: {plan_completeness_md}")

    expected_latest_source_discovery_json = render_latest_source_discovery_json() + "\n"
    if not latest_source_discovery_json.exists():
        issues.append(f"latest source discovery JSON does not exist: {latest_source_discovery_json}")
    else:
        latest_source_discovery_json_text = latest_source_discovery_json.read_text(encoding="utf-8")
        if latest_source_discovery_json_text != expected_latest_source_discovery_json:
            issues.append(
                "latest source discovery JSON is not synced with generated output: "
                f"{latest_source_discovery_json}"
            )
    expected_latest_source_discovery_md = render_latest_source_discovery_markdown() + "\n"
    if not latest_source_discovery_md.exists():
        issues.append(f"latest source discovery Markdown does not exist: {latest_source_discovery_md}")
    else:
        latest_source_discovery_md_text = latest_source_discovery_md.read_text(encoding="utf-8")
        if latest_source_discovery_md_text != expected_latest_source_discovery_md:
            issues.append(
                "latest source discovery Markdown is not synced with generated output: "
                f"{latest_source_discovery_md}"
            )

    if not full_trainability_plan.exists():
        issues.append(f"full trainability implementation plan does not exist: {full_trainability_plan}")
    else:
        plan_text = full_trainability_plan.read_text(encoding="utf-8")
        _check_no_stale_review_phrases("full trainability implementation plan", plan_text, issues)
        for required_phrase in (
            "CanonicalDrivingWindow + manifest",
            "81/82 framework rows",
            "DWC trajectory-action ready datasets",
            "Waymo RFS",
            "Bench2Drive CARLA",
            "faithful SOTA reproduction",
        ):
            if required_phrase not in plan_text:
                issues.append(
                    f"full trainability implementation plan missing required phrase: {required_phrase}"
                )

    for entry in DATASET_PLAN:
        if entry.priority not in {P0, P1}:
            continue
        _check_path(entry.public_fixture_manifest, f"{entry.dataset} fixture manifest", issues)
        _check_path(entry.public_fixture_root, f"{entry.dataset} fixture root", issues)
        _check_path(entry.public_train_config, f"{entry.dataset} train config", issues)

    for entry in NATIVE_LAYOUT_PLAN:
        _check_native_layout_entry(entry, issues)

    for entry in REPRODUCTION_PLAN:
        _check_path(entry.smoke_config, f"{entry.framework_name} smoke config", issues)
        _check_path(entry.manifest_path, f"{entry.framework_name} manifest", issues)
        _check_path(entry.window_root, f"{entry.framework_name} window root", issues)

    for entry in DWC_GATE_PLAN:
        if not entry.root_envs:
            issues.append(f"{entry.gate_id} has no root envs")
        if not entry.pass_criteria:
            issues.append(f"{entry.gate_id} has no pass criteria")
        if not entry.train_smoke_frameworks:
            issues.append(f"{entry.gate_id} has no train smoke frameworks")

    execution_gate_ids = {entry.gate_id for entry in GATE_EXECUTION_QUEUE}
    for gate_id in dwc_gate_ids():
        if gate_id not in execution_gate_ids:
            issues.append(f"DWC gate is missing from execution queue: {gate_id}")
    for entry in GATE_EXECUTION_QUEUE:
        if not entry.command_template:
            issues.append(f"{entry.step_id} has no command template")
        if not entry.expected_artifacts:
            issues.append(f"{entry.step_id} has no expected artifacts")
        if not entry.done_check:
            issues.append(f"{entry.step_id} has no done checks")

    for entry in ALGORITHM_COVERAGE_PLAN:
        if not entry.primary_reference.startswith("https://"):
            issues.append(f"{entry.algorithm} reference is not an https URL")
        if not entry.implementation_gate:
            issues.append(f"{entry.algorithm} has no implementation gate")
        if not entry.review_decision:
            issues.append(f"{entry.algorithm} has no review decision")

    execution_frameworks = set(covered_framework_names())
    for framework_name in reproduction_framework_names():
        if framework_name not in execution_frameworks:
            issues.append(f"reproduction framework is missing from algorithm execution queue: {framework_name}")
    execution_algorithms = set(covered_algorithm_names())
    for algorithm_name in algorithm_names():
        if algorithm_name not in execution_algorithms:
            issues.append(f"algorithm coverage entry is missing from algorithm execution queue: {algorithm_name}")
    for entry in ALGORITHM_EXECUTION_QUEUE:
        if not entry.framework_names:
            issues.append(f"{entry.step_id} has no framework names")
        if not entry.command_template:
            issues.append(f"{entry.step_id} has no command template")
        if not entry.expected_artifacts:
            issues.append(f"{entry.step_id} has no expected artifacts")
        if not entry.done_check:
            issues.append(f"{entry.step_id} has no done checks")
        if not entry.claim_boundary:
            issues.append(f"{entry.step_id} has no claim boundary")

    _check_evidence_contracts(issues)

    decision_impact_keys = tuple(entry.key for entry in review_decision_impacts())
    if decision_impact_keys != DECISION_LOCK_KEYS:
        issues.append("review decision impact keys do not match implementation lock keys")
    for entry in review_decision_impacts():
        if entry.question not in review_questions():
            issues.append(f"review decision impact question is not registered: {entry.key}")
        if not entry.affected_gates:
            issues.append(f"review decision impact has no affected gates: {entry.key}")
        if not entry.affected_algorithm_steps:
            issues.append(f"review decision impact has no affected algorithm steps: {entry.key}")
        if not entry.implementation_effect:
            issues.append(f"review decision impact has no implementation effect: {entry.key}")
        if not entry.change_cost:
            issues.append(f"review decision impact has no change cost: {entry.key}")

    return issues


def _check_evidence_contracts_payload(payload: dict[str, object], issues: list[str]) -> None:
    evidence_payload = payload.get("evidence_contracts")
    if not isinstance(evidence_payload, list):
        issues.append("review JSON evidence_contracts is not a list")
        return
    expected_ids = {contract.evidence_id for contract in build_evidence_contracts()}
    payload_ids = {
        entry.get("evidence_id")
        for entry in evidence_payload
        if isinstance(entry, dict)
    }
    if payload_ids != expected_ids:
        issues.append("review JSON evidence_contracts do not cover every execution step")


def _check_evidence_contracts(issues: list[str]) -> None:
    expected_step_ids = {entry.step_id for entry in GATE_EXECUTION_QUEUE}
    expected_step_ids.update(entry.step_id for entry in ALGORITHM_EXECUTION_QUEUE)
    contracts = build_evidence_contracts()
    contract_step_ids = {entry.source_step_id for entry in contracts}
    if contract_step_ids != expected_step_ids:
        issues.append("evidence contracts do not cover every gate and algorithm execution step")
    for contract in contracts:
        if not contract.required_artifacts:
            issues.append(f"{contract.evidence_id} has no required artifacts")
        if not contract.validation_commands:
            issues.append(f"{contract.evidence_id} has no validation commands")
        if not contract.success_criteria:
            issues.append(f"{contract.evidence_id} has no success criteria")
        if not contract.claim_unlocked:
            issues.append(f"{contract.evidence_id} has no claim boundary")
        if not contract.storage_policy:
            issues.append(f"{contract.evidence_id} has no storage policy")


def _check_no_stale_review_phrases(label: str, text: str, issues: list[str]) -> None:
    lowered = text.lower()
    for phrase in STALE_REVIEW_PHRASES:
        if phrase.lower() in lowered:
            issues.append(f"{label} contains stale review phrase: {phrase}")


def _check_decision_lock(text: str, issues: list[str]) -> None:
    lock_values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "=" not in line:
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        if key in DECISION_LOCK_KEYS:
            lock_values[key] = value

    for key in DECISION_LOCK_KEYS:
        value = lock_values.get(key)
        if value is None:
            issues.append(f"review decision lock missing key: {key}")
        elif value.lower() in UNFILLED_DECISION_VALUES:
            issues.append(f"review decision lock is not filled: {key}")
        elif value not in _allowed_decision_lock_values()[key]:
            allowed_values = ", ".join(_allowed_decision_lock_values()[key])
            issues.append(f"invalid review decision lock value for {key}: {value}. Allowed: {allowed_values}")


def _allowed_decision_lock_values() -> dict[str, tuple[str, ...]]:
    return {
        impact.key: (impact.recommended_value, *impact.alternatives)
        for impact in review_decision_impacts()
    }


def _check_readme_review_entrypoint(text: str, issues: list[str]) -> None:
    required_paths = (
        (str(DEFAULT_MASTER_PLAN_PATH), "README missing review master plan entrypoint"),
        (str(DEFAULT_REVIEW_PACKAGE_SUMMARY_JSON_PATH), "README missing review package summary JSON entrypoint"),
        (str(DEFAULT_REVIEW_PACKAGE_SUMMARY_MD_PATH), "README missing review package summary Markdown entrypoint"),
        (str(DEFAULT_ACCEPTANCE_MATRIX_PATH), "README missing review acceptance matrix entrypoint"),
        (str(DEFAULT_ARTIFACT_INDEX_JSON_PATH), "README missing review artifact index JSON entrypoint"),
        (str(DEFAULT_ARTIFACT_INDEX_MD_PATH), "README missing review artifact index Markdown entrypoint"),
        (str(DEFAULT_HANDOFF_PATH), "README missing review handoff entrypoint"),
        (str(DEFAULT_BRIEF_PATH), "README missing review brief entrypoint"),
        (str(DEFAULT_CHECKLIST_MD_PATH), "README missing review checklist entrypoint"),
        (str(DEFAULT_CURRENT_REVIEW_STATE_MD_PATH), "README missing current review state entrypoint"),
        (str(DEFAULT_PLAN_COMPLETENESS_MD_STATIC_PATH), "README missing plan completeness entrypoint"),
        (str(DEFAULT_GOAL_READINESS_MD_PATH), "README missing goal readiness entrypoint"),
        (str(DEFAULT_LATEST_SOURCE_DISCOVERY_MD_STATIC_PATH), "README missing latest source discovery entrypoint"),
        (str(DEFAULT_PACKET_PATH), "README missing review packet link"),
        (str(DEFAULT_DECISION_PATH), "README missing review decision link"),
        (str(DEFAULT_FULL_TRAINABILITY_PLAN_PATH), "README missing full trainability plan link"),
        (str(DEFAULT_RUNBOOK_PATH), "README missing execution runbook link"),
    )
    for required_path, message in required_paths:
        if required_path not in text:
            issues.append(f"{message}: {required_path}")


def _check_native_layout_entry(entry: NativeLayoutEntry, issues: list[str]) -> None:
    path = entry.path
    if "starVLA/domains" in path or "starVLA/driving" in path:
        issues.append(f"native layout contains wrapper package path: {path}")
    if not entry.purpose:
        issues.append(f"native layout missing purpose: {path}")
    if not entry.review_status:
        issues.append(f"native layout missing review status: {path}")
    if not entry.next_evidence:
        issues.append(f"native layout missing next evidence: {path}")
    if entry.must_exist and not Path(path).exists():
        issues.append(f"native layout required path does not exist: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the StarVLA-Drive review planning packet.")
    parser.add_argument("--packet", default=str(DEFAULT_PACKET_PATH), help="Path to the static review packet.")
    parser.add_argument("--decisions", default=str(DEFAULT_DECISION_PATH), help="Path to the review decision template.")
    parser.add_argument("--master-plan", default=str(DEFAULT_MASTER_PLAN_PATH), help="Path to the review master plan.")
    parser.add_argument(
        "--acceptance-matrix",
        default=str(DEFAULT_ACCEPTANCE_MATRIX_PATH),
        help="Path to the review acceptance matrix.",
    )
    parser.add_argument(
        "--artifact-index-json",
        default=str(DEFAULT_ARTIFACT_INDEX_JSON_PATH),
        help="Path to the review artifact index JSON.",
    )
    parser.add_argument(
        "--artifact-index-md",
        default=str(DEFAULT_ARTIFACT_INDEX_MD_PATH),
        help="Path to the review artifact index Markdown.",
    )
    parser.add_argument("--handoff", default=str(DEFAULT_HANDOFF_PATH), help="Path to the review handoff.")
    parser.add_argument("--brief", default=str(DEFAULT_BRIEF_PATH), help="Path to the concise review brief.")
    parser.add_argument(
        "--checklist-json",
        default=str(DEFAULT_CHECKLIST_JSON_PATH),
        help="Path to the review checklist JSON.",
    )
    parser.add_argument(
        "--checklist-md",
        default=str(DEFAULT_CHECKLIST_MD_PATH),
        help="Path to the review checklist Markdown.",
    )
    parser.add_argument("--runbook", default=str(DEFAULT_RUNBOOK_PATH), help="Path to the execution runbook preview.")
    parser.add_argument(
        "--current-review-state-json",
        default=str(DEFAULT_CURRENT_REVIEW_STATE_JSON_PATH),
        help="Path to the current review state JSON.",
    )
    parser.add_argument(
        "--current-review-state-md",
        default=str(DEFAULT_CURRENT_REVIEW_STATE_MD_PATH),
        help="Path to the current review state Markdown.",
    )
    parser.add_argument(
        "--goal-readiness-json",
        default=str(DEFAULT_GOAL_READINESS_JSON_PATH),
        help="Path to the active-goal readiness JSON.",
    )
    parser.add_argument(
        "--goal-readiness-md",
        default=str(DEFAULT_GOAL_READINESS_MD_PATH),
        help="Path to the active-goal readiness Markdown.",
    )
    parser.add_argument("--readme", default=str(DEFAULT_README_PATH), help="Path to the repository README.")
    parser.add_argument("--require-lock", action="store_true", help="Require Implementation Lock choices to be filled.")
    parser.add_argument("--json", action="store_true", help="Print validation output as JSON.")
    args = parser.parse_args(argv)

    issues = validate_review_plan(
        packet_path=args.packet,
        decision_path=args.decisions,
        master_plan_path=args.master_plan,
        acceptance_matrix_path=args.acceptance_matrix,
        artifact_index_json_path=args.artifact_index_json,
        artifact_index_md_path=args.artifact_index_md,
        handoff_path=args.handoff,
        brief_path=args.brief,
        checklist_json_path=args.checklist_json,
        checklist_md_path=args.checklist_md,
        runbook_path=args.runbook,
        current_review_state_json_path=args.current_review_state_json,
        current_review_state_md_path=args.current_review_state_md,
        goal_readiness_json_path=args.goal_readiness_json,
        goal_readiness_md_path=args.goal_readiness_md,
        readme_path=args.readme,
        require_lock=args.require_lock,
    )
    if args.json:
        print(json.dumps({"ok": not issues, "issues": issues}, indent=2, sort_keys=True))
    elif issues:
        print("StarVLA-Drive review plan validation failed:")
        for issue in issues:
            print(f"- {issue}")
    else:
        print("StarVLA-Drive review plan validation passed.")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
