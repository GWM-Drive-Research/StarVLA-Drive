"""Export the concise StarVLA-Drive review brief."""

from __future__ import annotations

import argparse
from pathlib import Path

from starVLA.algorithm_execution_plan import ALGORITHM_EXECUTION_QUEUE
from starVLA.dwc_gate_plan import DWC_GATE_PLAN
from starVLA.evidence_plan import build_evidence_contracts
from starVLA.external_vla_sources import OPEN_SOURCE_VLA_SOURCES, PENDING_VLA_SOURCES, framework_source_names
from starVLA.gate_execution_plan import GATE_EXECUTION_QUEUE
from starVLA.latest_public_source_gate_plan import (
    LATEST_PUBLIC_SOURCE_FRAMEWORKS,
    LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS,
)
from starVLA.native_layout_plan import NATIVE_LAYOUT_PLAN
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.roadmap_plan import (
    REVIEW_DECISION_TEMPLATE_PATH,
    decision_lock_keys,
    recommended_decision_locks,
    review_decision_impacts,
)
from starVLA.tools.audit_upstream_reproduction_readiness import build_upstream_reproduction_readiness

DEFAULT_REVIEW_BRIEF_PATH = "docs/starvla_drive_review_brief.md"
DEFAULT_EXECUTION_RUNBOOK_PATH = "docs/starvla_drive_execution_runbook.md"


def _recommended_lock_block() -> str:
    return "\n".join(
        f"{recommendation.key} = {recommendation.recommended_value}"
        for recommendation in recommended_decision_locks()
    )


def _decision_summary_table() -> str:
    rows = [
        "| Decision | Recommended | Affects | Cost If Changed |",
        "| --- | --- | --- | --- |",
    ]
    for impact in review_decision_impacts():
        affected = ", ".join((*impact.affected_gates, *impact.affected_algorithm_steps))
        rows.append(
            "| "
            f"`{impact.key}` | "
            f"`{impact.recommended_value}` | "
            f"{affected} | "
            f"{impact.change_cost} |"
        )
    return "\n".join(rows)


def _recommended_queue_preview() -> str:
    from starVLA.tools.resolve_implementation_plan import build_default_locked_implementation_plan

    plan = build_default_locked_implementation_plan()
    active_gates = _step_id_list(plan["active_gate_steps"])
    backlog_gates = _step_id_list(plan["backlog_gate_steps"])
    active_algorithms = _step_id_list(plan["active_algorithm_steps"])
    backlog_algorithms = _step_id_list(plan["backlog_algorithm_steps"])
    completed_algorithms = _step_id_list(plan.get("completed_algorithm_steps", []))
    active_evidence = _evidence_id_list(plan["active_evidence_contracts"])
    backlog_evidence = _evidence_id_list(plan["backlog_evidence_contracts"])
    completed_evidence = _evidence_id_list(plan.get("completed_evidence_contracts", []))
    return "\n".join(
        (
            f"- Active dataset gates: {active_gates}.",
            f"- Backlog dataset gates: {backlog_gates}.",
            f"- Active algorithm steps: {active_algorithms}.",
            f"- Backlog algorithm steps: {backlog_algorithms}.",
            f"- Completed algorithm steps outside the active queue: {completed_algorithms}.",
            f"- Active evidence contracts: {active_evidence}.",
            f"- Backlog evidence contracts: {backlog_evidence}.",
            f"- Completed evidence contracts outside the active queue: {completed_evidence}.",
            "- This is a generated preview only; the implementation lock remains in the review decision file.",
            f"- Full recommended preview runbook: `{DEFAULT_EXECUTION_RUNBOOK_PATH}`.",
        )
    )


def _step_id_list(steps: object) -> str:
    if not isinstance(steps, list) or not steps:
        return "none"
    step_ids = [
        f"`{step['step_id']}`"
        for step in steps
        if isinstance(step, dict) and "step_id" in step
    ]
    return ", ".join(step_ids) if step_ids else "none"


def _evidence_id_list(contracts: object) -> str:
    if not isinstance(contracts, list) or not contracts:
        return "none"
    evidence_ids = [
        f"`{contract['evidence_id']}`"
        for contract in contracts
        if isinstance(contract, dict) and "evidence_id" in contract
    ]
    return ", ".join(evidence_ids) if evidence_ids else "none"


def _status_lines() -> tuple[str, ...]:
    passed_gates = [entry.gate_id for entry in DWC_GATE_PLAN if entry.status.startswith("passed")]
    probed_gates = [
        entry.gate_id
        for entry in DWC_GATE_PLAN
        if "probe_passed" in entry.status or entry.status == "roots_detected_py123d_pending"
    ]
    status_line = (
        "The implementation lock is approved; continue the locked gate queue."
        if _current_decision_lock_filled()
        else "The planning package is ready for user review, but not implementation-locked."
    )
    return (
        status_line,
        f"Native layout entries planned: {len(NATIVE_LAYOUT_PLAN)}.",
        f"Dataset execution steps planned: {len(GATE_EXECUTION_QUEUE)}.",
        f"Algorithm execution steps planned: {len(ALGORITHM_EXECUTION_QUEUE)}.",
        f"Evidence contracts planned: {len(build_evidence_contracts())}.",
        f"Passed real-data tiny gates: {', '.join(passed_gates) if passed_gates else 'none'}.",
        f"Probed real-data gates awaiting conversion: {', '.join(probed_gates) if probed_gates else 'none'}.",
    )


def _current_decision_lock_filled() -> bool:
    path = Path(REVIEW_DECISION_TEMPLATE_PATH)
    if not path.exists():
        return False
    lock_values: dict[str, str] = {}
    valid_keys = set(decision_lock_keys())
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        if key in valid_keys:
            lock_values[key] = value
    return bool(lock_values) and all(
        key in lock_values and lock_values[key].strip().lower() not in {"", "tbd", "todo", "none", "null"}
        for key in decision_lock_keys()
    )


def render_review_brief() -> str:
    status_lines = "\n".join(f"- {line}" for line in _status_lines())
    lock_block = _recommended_lock_block()
    decision_summary = _decision_summary_table()
    queue_preview = _recommended_queue_preview()
    planned_frameworks = len(REPRODUCTION_PLAN)
    dwc_real_frameworks = planned_frameworks - len(LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS)
    pending_dwc_rows = ", ".join(f"`{name}`" for name in LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS) or "none"
    pending_dwc_sentence = (
        "No framework-level DWC/PPU trainability rows remain pending."
        if not LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS
        else f"Fresh framework-level DWC/PPU trainability rows still required: {pending_dwc_rows}."
    )
    cloned_sources = len(OPEN_SOURCE_VLA_SOURCES)
    mapped_source_frameworks = len(set(framework_source_names()))
    pending_sources = len(PENDING_VLA_SOURCES)
    upstream_readiness = build_upstream_reproduction_readiness()
    upstream_summary = upstream_readiness["summary"]
    latest_public_real_frameworks = len(LATEST_PUBLIC_SOURCE_FRAMEWORKS) - len(
        LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS
    )
    latest_public_real_device_rows = latest_public_real_frameworks * 2
    return "\n\n".join(
        (
            "# StarVLA-Drive Review Brief",
            "## Status\n\n" + status_lines,
            "## Recommended Lock\n\n```text\n" + lock_block + "\n```",
            "## Recommended Queue Preview\n\n" + queue_preview,
            "## What Is Already Proven\n\n"
            "- Native autonomous-driving package layout is planned without `domains/` or `starVLA/driving` wrappers; "
            "the full folder expansion is in `docs/starvla_drive_review_packet.md`.\n"
            "- Public NAVSIM, nuScenes, Waymo E2E, Bench2Drive, AV2, nuPlan, KITTI-360, and PandaSet "
            "fixtures validate and train through "
            "`manifest_dataset`.\n"
            "- Public fixture trainability smoke covers all 8 public P0/P1/P2 dataset fixtures and all "
            f"{planned_frameworks} planned reproduction frameworks through `manifest_dataset`; DWC/PPU "
            "evidence is tracked separately from this public smoke coverage.\n"
            f"- External upstream source audit tracks {cloned_sources} cloned public VLA/WMA repositories under "
            f"`third_party/`, {mapped_source_frameworks} StarVLA-mapped compatibility frameworks, and "
            f"{pending_sources} pending no-public-code project/report entries.\n"
            "- Upstream reproduction-readiness audit separates "
            f"{upstream_summary['faithful_candidates']} faithful-reproduction recipe candidates, "
            f"{upstream_summary['faithful_candidates_needing_artifacts']} candidates still missing "
            f"license/dependency artifacts, {upstream_summary['partial_candidates']} partial candidates, "
            f"and {upstream_summary['source_reference_only']} source-reference-only rows from the "
            f"{upstream_summary['cloned_sources']} cloned public repositories.\n"
            "- The third-party VLA expansion artifacts prove OneVL, ReCogDrive, DriveVLA-W0, VGGDrive, "
            "EvoDriveVLA, Impromptu-VLA, and MindDrive compat rows on DWC real NAVSIM, nuScenes, and "
            "Bench2Drive manifests with CPU and PPU/CUDA finite loss/backward/update rows.\n"
            "- nuScenes-mini DWC raw-table gate has finite CPU/CUDA loss evidence for direct VLA and WMA smoke models.\n"
            "- Waymo E2E DWC train shard converts through E2EDFrame proto into a canonical manifest and returns "
            "finite CPU/CUDA loss for diffusion and world-token smoke models; SDK-free JSONL/submission export "
            "smoke produces E2ED_SUBMISSION rows with 20 4Hz waypoints; optional protobuf writer is implemented "
            "for Waymo SDK runtimes.\n"
            "- Bench2Drive mounted route archive converts into a canonical manifest and returns finite CPU/CUDA "
            "loss for route-focused VLA/WMA compatibility models; control export validation passes on the "
            "DWC route manifest and remains separate from CARLA scoring.\n"
            "- The expanded DWC real-manifest trainability artifact covers nuScenes, Waymo E2E, and Bench2Drive "
            "with 28 passing CPU/PPU framework-device rows across 14 planned frameworks.\n"
            "- NAVSIM trainval logs now build a real two-window canonical manifest on DWC and pass six "
            "NAVSIM planner/reasoning frameworks on CPU and PPU/CUDA.\n"
            "- nuPlan mini converted-pickle data now builds a real canonical manifest on DWC and passes "
            "DrivingTrajectorySmoke and DriveWorldVLACompat trainability on CPU and PPU/CUDA.\n"
            "- PandaSet raw log 001 now builds a py123d-backed canonical manifest on DWC and passes "
            "DrivingTrajectorySmoke and DriveWorldVLACompat trainability on CPU and PPU/CUDA.\n"
            "- The combined strict DWC trainability audit proves the previous real-data scope as "
            f"real-trainable: {dwc_real_frameworks}/{planned_frameworks} planned frameworks pass real DWC CPU/PPU "
            "trainability after merging the previous real-manifest, ChainFlow, earlier latest-open-source, "
            "newest open-source expansion, and latest public-source DWC gate artifacts. "
            f"{pending_dwc_sentence} "
            "Faithful SOTA claims remain blocked until upstream recipes, checkpoints, and official metrics "
            "are supplied.\n"
            "- The latest open VLA/WMA expansion DWC artifact covers DriveMoE, WAM-Flow, WAM-Diff, "
            "CoReVLA, ColaVLA, OpenREAD, AlphaDrive, ReflectDrive, Xiaomi DriveLaW/DriveMRP/WorldSplat, "
            "Li Auto DriveVLM/ReconDreamer/DriveDreamer4D/GaussianAD/GeoDrive, plus AutoDrive-R2, "
            "FSDrive, KnowVal, ExploreVLA, and World4Drive with 42 passing CPU/PPU rows across the "
            "latest expansion artifacts. The refreshed latest public-source DWC artifacts now cover "
            "UniWorldVLA, DriveJEPA, OneDrive, AutoDrive-P3, DynFlowDrive, MeanFuser, Senna, DrivePI, "
            "GenieDrive, Genesis, DGGT, GSDrive, MindDriver, doScenes, HERMES++, SimLingo, ORION, "
            "WiseAD, DeepSight, Drive My Way, SimScale, RAD-2, DVGT-2, LightVLA, and StateTransformer-2 "
            f"with {latest_public_real_device_rows} passing CPU/PPU rows; "
            "`R3DPACompat` remains pending because the mounted KITTI-360 data is pretraining-only rather "
            "than a standard trajectory-action raw root. "
            "Alpamayo is cloned and mapped through the existing "
            "`AlpamayoReasoningCompat` contract. OpenTau, DriveFine, and DriveDreamer-Policy are cloned "
            "as source-audit-only references and do not change the trainable-framework denominator.\n"
            "- The newest company/university open-source DWC refresh covers SparseOccVLA, ResWorld, "
            "VectorWorld, WorldDrive, SNG-VLA, ELF-VLA, and VECTOR-Drive with 14 passing CPU/PPU rows "
            "on NAVSIM/OpenScene, nuScenes-mini, and Bench2Drive canonical manifests.\n"
            "- NAVSIM official preflight on DWC confirms extracted `navhard_two_stage` sensor/scene layout, "
            "official devkit entrypoint, StarVLA Hydra agent installation, capped metric-cache smoke, and "
            "capped official scorer CSV conversion; full-split metric-cache generation and scoring now pass "
            "with 5912 successful scenarios, zero failed scenarios, and a NAVSIM PDMS artifact parsed from "
            "`extended_pdm_score_combined`.\n"
            "- Unified evaluation now has a DWC reference leaderboard with one official NAVSIM-ready gate, "
            "one Waymo submission-ready/RFS-pending gate, one Bench2Drive control-export-ready/metric-pending gate, "
            "one other pending official/non-primary gate, "
            "and no invalid official artifacts.\n"
            "- The implementation evidence ledger combines trainability artifacts, unified leaderboard rows, "
            "and official benchmark gates into one cross-dataset readiness surface.\n"
            "- The DWC SOTA readiness audit now renders a dataset x algorithm x metric matrix that separates "
            "real trainability, official metric comparability, and faithful SOTA-claim readiness.\n"
            "- The strict SOTA training matrix now binds each planned framework to its launch command, "
            "DWC trainability state, official metric state, claim level, and blocker list, so public "
            "trainability or DWC trainability cannot be mistaken for faithful SOTA reproduction.\n"
            "- The review-state artifact now merges DWC launch status, SOTA readiness, P2 remediation, and "
            "official blocker evidence into one reviewer-facing summary.\n"
            "- The goal-readiness artifact now maps that review state back onto the original objective, so "
            "dataset-root, metric, and SOTA-claim blockers stay visible in one audit.\n"
            "- The one-command review evidence bundle now emits the full public evidence chain: trainability, "
            "leaderboard, official gates, blocker preflight, remediation plan, SOTA readiness, algorithm "
            "promotion plan, strict SOTA training matrix, review state, goal readiness, traceability, "
            "external-source readiness, and implementation ledger.\n"
            "- P2 DWC input audit now uses strict dataset-specific root checks and a bounded candidate-root "
            "locator: nuPlan and PandaSet are ready for the claimed tiny gates; AV2 is missing a standard "
            "sensor split and only exposes a VQA/image archive candidate; KITTI-360 candidates include "
            "point-cloud/segmentation, semantic scene-completion, and preprocessed world-feature data, but "
            "no standard raw root. These are marked pretraining-only and are not counted as "
            "trajectory-action trainability.\n"
            "- P2 pretraining-only candidates now have a separate manifest builder and "
            "`DrivingPretrainingSmoke` gate, so AV2 VQA/image archives and KITTI-360 world-feature "
            "candidates can be validated for WMA/VQA pretraining without unlocking trajectory-action "
            "or SOTA claims.\n"
            "- Dataset, algorithm, roadmap, traceability, decision-impact, and execution queues are machine-validated.",
            "## What Is Not Claimed Yet\n\n"
            "- The existing NAVSIM PDMS/EPDMS artifact proves the reference DWC scoring path, not every future "
            "checkpoint or algorithm-specific NAVSIM score.\n"
            "- Waymo has an SDK-free submission-ready artifact, but no RFS/challenge score or real-SDK protobuf "
            "validation artifact has been produced yet.\n"
            "- No Bench2Drive/CARLA closed-loop score artifact has been produced yet.\n"
            "- Official benchmark gates are machine-readable through "
            "`python3 -m starVLA.eval.official_benchmark_gates`; pending rows must stay pending until the "
            "corresponding official artifact is supplied.\n"
            "- Compatibility skeletons are not faithful upstream reproductions until checkpoint/config conversion and "
            "official metrics exist.\n"
            "- `upstream_reproduction_readiness.json` marks recipe-port candidates only; those rows are not "
            "validated faithful reproductions or SOTA claims by themselves.\n"
            "- AV2 and KITTI-360 real py123d/raw exports remain pending; the current AV2 candidate is not a "
            "standard sensor root, KITTI-360 candidates are missing `data_2d_raw`, `data_3d_raw`, `data_poses`, "
            "and `calibration`, and py123d stays outside training imports.",
            "## Decision Impact Summary\n\n" + decision_summary,
            "## How To Approve\n\n"
            "1. Review `docs/starvla_drive_review_packet.md` for the full generated plan.\n"
            f"2. Edit `{REVIEW_DECISION_TEMPLATE_PATH}` and copy approved values into `Implementation Lock`.\n"
            "3. Run `python3 -m starVLA.tools.audit_drive_goal_readiness --review-state <review_state.json> "
            "--sota-training-matrix <sota_training_matrix.json> --implementation-ledger "
            "<implementation_ledger.json> --p2-pretraining-trainability <p2_pretraining_trainability.json>` "
            "for the evidence-aware objective-level readiness audit.\n"
            "4. Run `python3 -m starVLA.tools.review_status` to check readiness and lock status.\n"
            "5. Run `python3 -m starVLA.tools.resolve_implementation_plan` to preview the locked execution queues.\n"
            "6. Run `python3 -m starVLA.eval.official_benchmark_gates` to verify official metric claim gates are "
            "explicit before any SOTA claim.\n"
            "7. Run `python3 -m starVLA.tools.audit_algorithm_dataset_traceability` to verify every planned "
            "algorithm is linked to one dataset, manifest, smoke config, trainability case, and metric gate.\n"
            "8. Run `python3 -m starVLA.tools.build_review_evidence_bundle --output-dir outputs/review_evidence` "
            "for a one-command public fixture trainability/eval/blocker/remediation/promotion/ledger bundle.\n"
            "9. Run `python3 -m starVLA.tools.implementation_evidence_ledger` after each DWC/PPU or official "
            "benchmark artifact to refresh the cross-dataset readiness surface.\n"
            "10. Run `python3 -m starVLA.tools.export_review_state` with the latest DWC readiness artifacts "
            "to refresh the one-page reviewer state.\n"
            "11. Use `" + DEFAULT_EXECUTION_RUNBOOK_PATH + "` as the recommended execution preview, or regenerate it "
            "with `python3 -m starVLA.tools.export_execution_runbook --recommended-preview --output "
            + DEFAULT_EXECUTION_RUNBOOK_PATH
            + "`.\n"
            "12. After approval, regenerate the executable runbook with "
            "`python3 -m starVLA.tools.export_execution_runbook --decisions "
            + REVIEW_DECISION_TEMPLATE_PATH
            + " --output "
            + DEFAULT_EXECUTION_RUNBOOK_PATH
            + "`.\n"
            "13. Run `python3 -m starVLA.tools.validate_review_plan --require-lock`.\n"
            "14. Continue implementation only after the lock passes or after review edits are reflected in the "
            "structured sources.",
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the concise StarVLA-Drive review brief.")
    parser.add_argument("--output", default=DEFAULT_REVIEW_BRIEF_PATH, help="Path to write the rendered brief.")
    args = parser.parse_args(argv)

    Path(args.output).write_text(render_review_brief() + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
