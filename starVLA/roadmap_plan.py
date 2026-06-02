"""Structured roadmap gates for the StarVLA-Drive review plan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class RoadmapPhase:
    phase_id: str
    purpose: str
    deliverables: tuple[str, ...]
    exit_evidence: tuple[str, ...]
    gate: str
    status: str


@dataclass(frozen=True)
class ReviewDecisionRecommendation:
    key: str
    recommended_value: str
    rationale: str


@dataclass(frozen=True)
class ReviewDecisionImpact:
    key: str
    question: str
    recommended_value: str
    alternatives: tuple[str, ...]
    affected_gates: tuple[str, ...]
    affected_algorithm_steps: tuple[str, ...]
    implementation_effect: str
    change_cost: str


@dataclass(frozen=True)
class ReviewScopeItem:
    key: str
    label: str
    required_refs: tuple[str, ...]


ROADMAP_PLAN: tuple[RoadmapPhase, ...] = (
    RoadmapPhase(
        phase_id="P0.0",
        purpose="Native contract freeze",
        deliverables=(
            "canonical schema, manifest records, validators, coordinates, and contract docs",
            "native package layout with no domains/driving wrapper package",
        ),
        exit_evidence=(
            "schema and manifest round-trip tests pass",
            "runtime code, tests, examples, and public docs have no wrapper-package imports",
        ),
        gate="native-layout",
        status="public smoke implemented; keep enforced by tests and search checks",
    ),
    RoadmapPhase(
        phase_id="P0.1",
        purpose="Public fixture trainability",
        deliverables=(
            "NAVSIM, nuScenes, Waymo E2E, Bench2Drive, AV2, nuPlan, KITTI-360, and PandaSet fixture manifests",
            "dataset_py=manifest_dataset configs for every public non-private fixture",
            "manifest validator and dataset-statistics smoke",
            "standard trainability smoke JSON for representative P0/P1/P2 framework rows",
        ),
        exit_evidence=(
            "all public fixture manifests validate",
            "all public manifest smoke configs load through build_dataloader",
            "one batch from each public non-private fixture returns finite action_loss",
            "run_trainability_smoke reports finite loss, backward pass, and parameter update",
        ),
        gate="public-trainability",
        status="implemented for P0/P1/P2 public fixture manifests",
    ),
    RoadmapPhase(
        phase_id="P0.2",
        purpose="DWC tiny real-data trainability",
        deliverables=(
            "environment-variable based DWC/PPU runbook",
            "raw nuScenes tiny manifest builder for mounted official tables",
            "finite-loss trainability smoke on generated private scratch manifests",
        ),
        exit_evidence=(
            "DWC roots are probed by fixed shallow checks",
            "generated tiny manifest validates with no private paths in committed files",
            "PPU Torch runtime returns finite action_loss, backward pass, and parameter update on real-data batches",
        ),
        gate="dwc-real-data-trainability",
        status=(
            "passed for P0/P1 real-data tiny gates plus nuPlan native and PandaSet py123d gates; "
            "AV2 standard sensor root and KITTI-360 standard raw conversion remain pending"
        ),
    ),
    RoadmapPhase(
        phase_id="P0.3",
        purpose="NAVSIM official metric gate",
        deliverables=(
            "StarVLA NAVSIM official-agent adapter",
            "NAVSIM Hydra agent config installer",
            "official devkit command bridge",
        ),
        exit_evidence=(
            "StarVLANAVSIMAgent imports with official devkit on PYTHONPATH",
            "official NAVSIM run_pdm_score.py produces a metrics artifact",
            "PDMS/EPDMS values are recorded before any NAVSIM reproduction claim",
        ),
        gate="navsim-official-pdms-epdms",
        status=(
            "DWC reference run passed full official NAVSIM scoring; "
            "rerun per promoted checkpoint before public performance claims"
        ),
    ),
    RoadmapPhase(
        phase_id="P1.0",
        purpose="Unified eval board plus baseline/direct VLA trainability",
        deliverables=(
            "cross-dataset eval leaderboard for fixture, DWC, and official metric rows",
            "PDM-style and TransFuser-style baseline framework entries",
            "Qwen/Gemma/CosmosReason direct trajectory framework entries",
            "real-data trainability smoke for at least one direct VLA config",
        ),
        exit_evidence=(
            "NAVSIM, nuScenes, Waymo E2E, and Bench2Drive smoke rows share one result schema",
            "framework registry builds every baseline/direct VLA entry",
            "fixture and real-data manifests return finite action_loss",
            "standard trainability artifact records representative framework/device rows",
            "NAVSIM fixture/eval smoke runs for baseline planners",
        ),
        gate="baseline-direct-vla",
        status=(
            "unified fixture leaderboard and CPU-safe skeleton entries implemented; "
            "tiny DWC nuScenes finite-loss smoke passes for direct VLA"
        ),
    ),
    RoadmapPhase(
        phase_id="P1.1",
        purpose="Diffusion planner and Waymo export",
        deliverables=(
            "DiffusionLTF-style trajectory diffusion planner",
            "denoising sampler path for prediction export",
            "Waymo E2E prediction package writer",
        ),
        exit_evidence=(
            "Diffusion planner trains on canonical Waymo manifest batches",
            "Waymo JSONL/submission export artifact is generated from canonical trajectory predictions",
            "Waymo official protobuf writer is implemented and RFS challenge packaging is "
            "validated before a metric claim",
        ),
        gate="waymo-diffusion-export",
        status=(
            "diffusion loss and SDK-free export smoke pass; optional protobuf writer implemented; "
            "RFS validation pending"
        ),
    ),
    RoadmapPhase(
        phase_id="P1.2",
        purpose="Bench2Drive closed-loop bridge",
        deliverables=(
            "Bench2Drive route/measurement conversion recipe",
            "CARLA agent bridge consuming StarVLA trajectory outputs",
            "closed-loop result collection contract",
        ),
        exit_evidence=(
            "Bench2Drive manifest preserves route command fields",
            "CARLA bridge consumes predicted trajectory and emits benchmark actions",
            "closed-loop driving score artifact is recorded",
        ),
        gate="bench2drive-closed-loop",
        status="fixture/action/control-export smoke exists; CARLA runtime pending",
    ),
    RoadmapPhase(
        phase_id="P1.3",
        purpose="WMA and reasoning VLA variants",
        deliverables=(
            "DriveWorld-VLA, CoWorld-VLA, and VLAWorld world-token recipes",
            "LaST-VLA latent reasoning recipe",
            "Alpamayo-style reasoning input/output contract",
        ),
        exit_evidence=(
            "each WMA/reasoning family has field mapping notes",
            "each family trains on canonical manifest batches",
            "each family has an explicit benchmark gate and claim level",
        ),
        gate="wma-reasoning-vla",
        status="compatibility skeletons exist; tiny DWC nuScenes finite-loss smoke passes for one WMA variant",
    ),
    RoadmapPhase(
        phase_id="P2",
        purpose="Broader py123d dataset expansion",
        deliverables=(
            "Argoverse 2, nuPlan, KITTI-360, and PandaSet py123d fixtures or row exports",
            "optional py123d Arrow export bridge",
            "per-dataset trainability and availability-flag checks",
        ),
        exit_evidence=(
            "each P2 manifest validates and trains through manifest_dataset",
            "py123d remains optional and absent from core training imports",
            "dataset license and redistribution boundaries are documented",
        ),
        gate="p2-py123d-expansion",
        status=(
            "P2 public fixtures implemented; nuPlan native and PandaSet py123d real tiny gates pass; "
            "AV2 and KITTI-360 real conversion remain pending"
        ),
    ),
)


REVIEW_SCOPE_CHECKLIST: tuple[ReviewScopeItem, ...] = (
    ReviewScopeItem(
        key="native_folder_layout",
        label="Approve the native StarVLA folder layout and reject wrapper packages.",
        required_refs=(
            "starVLA/native_layout_plan.py",
            "docs/starvla_drive_review_packet.md",
            "starVLA/canonical/",
            "starVLA/adapters/",
            "starVLA/model/framework/reproductions/",
        ),
    ),
    ReviewScopeItem(
        key="p0_p1_trainability",
        label="Approve the trainability gate plan for public P0/P1/P2 datasets.",
        required_refs=(
            "starVLA/dataset_plan.py",
            "starVLA/gate_execution_plan.py",
            "examples/NAVSIM/",
            "examples/nuScenes/",
            "examples/WaymoE2E/",
            "examples/Bench2Drive/",
            "examples/Argoverse2/",
            "examples/nuPlan/",
            "examples/KITTI360/",
            "examples/PandaSet/",
        ),
    ),
    ReviewScopeItem(
        key="dwc_ppu_real_data_gates",
        label="Approve DWC/PPU real-data gates without committing private paths or generated manifests.",
        required_refs=(
            "starVLA/dwc_gate_plan.py",
            "docs/dwc_ppu_validation.md",
            "dwc-nuscenes-mini-raw",
            "dwc-waymo-e2e-shard",
            "dwc-bench2drive-route",
        ),
    ),
    ReviewScopeItem(
        key="key_algorithm_execution",
        label="Approve the algorithm execution queue and first-class/backlog split.",
        required_refs=(
            "starVLA/reproduction_plan.py",
            "starVLA/algorithm_coverage_plan.py",
            "starVLA/algorithm_execution_plan.py",
            "A0-navsim-baselines",
            "A7-emerging-2026-review-backlog",
        ),
    ),
    ReviewScopeItem(
        key="official_metric_boundaries",
        label="Approve claim boundaries for NAVSIM, Waymo, Bench2Drive, and compatibility skeletons.",
        required_refs=(
            "NAVSIM PDMS/EPDMS",
            "Waymo RFS/challenge export",
            "Bench2Drive closed-loop driving score",
            "faithful_reproduction",
        ),
    ),
    ReviewScopeItem(
        key="open_source_hygiene",
        label="Approve the open-source hygiene constraints for fixtures, paths, licenses, and optional deps.",
        required_refs=(
            "public fixtures",
            "private paths",
            "py123d remains optional",
            "dataset license",
        ),
    ),
)


REVIEW_QUESTIONS: tuple[str, ...] = (
    "Keep NAVSIM as the first official metric gate, with Waymo and Bench2Drive promoted after trainability gates?",
    "Start direct VLA with Qwen-compatible trajectory heads, or make Gemma/CosmosReason the first heavy backbone?",
    "Add OpenDriveVLA and AutoVLA as first-class framework entries now, or keep them as compatibility backlog?",
    "After nuScenes, run the Waymo E2E TFRecord gate before Bench2Drive route extraction, or invert that order?",
    (
        "Promote any 2026 emerging algorithms (MindVLA-U1, SAMoE-VLA, AutoMoT, "
        "LVDrive, LatentVLA, StyleVLA) into first-class entries now, or keep them as tracked backlog?"
    ),
    (
        "Keep P2 py123d datasets fixture-only for the first public release, "
        "or add AV2/nuPlan raw builders alongside nuScenes?"
    ),
)


RECOMMENDED_DECISION_LOCKS: tuple[ReviewDecisionRecommendation, ...] = (
    ReviewDecisionRecommendation(
        key="official_metric_order",
        recommended_value="navsim_first",
        rationale=(
            "NAVSIM is the fastest public official metric gate; Waymo and Bench2Drive should follow "
            "after their trainability/export gates are green."
        ),
    ),
    ReviewDecisionRecommendation(
        key="first_heavy_direct_vla_backbone",
        recommended_value="qwen",
        rationale=(
            "Qwen-compatible heads match the existing StarVLA registry and keep the first real-data "
            "direct-VLA smoke small before heavier reasoning backbones."
        ),
    ),
    ReviewDecisionRecommendation(
        key="opendrivevla_autovla_scope",
        recommended_value="opendrive_first_auto_backlog",
        rationale=(
            "OpenDriveVLA should get an early compatibility entry, while AutoVLA stays tracked until "
            "the P0/P1 gates stop moving."
        ),
    ),
    ReviewDecisionRecommendation(
        key="post_nuscenes_dwc_gate_order",
        recommended_value="waymo_first",
        rationale=(
            "Waymo E2E TFRecord conversion exercises export/RFS requirements earlier than the "
            "Bench2Drive closed-loop bridge."
        ),
    ),
    ReviewDecisionRecommendation(
        key="emerging_2026_algorithm_scope",
        recommended_value="tracked_backlog",
        rationale=(
            "MindVLA-U1, SAMoE-VLA, AutoMoT, LVDrive, LatentVLA, and StyleVLA should remain visible "
            "without broadening first-class implementation before P0/P1 evidence is solid."
        ),
    ),
    ReviewDecisionRecommendation(
        key="p2_py123d_scope",
        recommended_value="fixture_only",
        rationale=(
            "Keep AV2, nuPlan, KITTI-360, and PandaSet behind fixture/adapter gates until the "
            "native P0/P1 contract is locked."
        ),
    ),
)


REVIEW_DECISION_IMPACTS: tuple[ReviewDecisionImpact, ...] = (
    ReviewDecisionImpact(
        key="official_metric_order",
        question=REVIEW_QUESTIONS[0],
        recommended_value="navsim_first",
        alternatives=("waymo_first", "bench2drive_first"),
        affected_gates=("dwc-navsim-official", "dwc-waymo-e2e-shard", "dwc-bench2drive-route"),
        affected_algorithm_steps=("A0-navsim-baselines", "A2-waymo-diffusion-open-x-av", "A3-bench2drive-unidrive"),
        implementation_effect=(
            "Sets the first official metric artifact required before public reproduction claims. "
            "NAVSIM first keeps the shortest path to an official planning score."
        ),
        change_cost=(
            "Promoting Waymo or Bench2Drive first moves work onto semantic proto conversion or CARLA "
            "closed-loop setup before the simpler NAVSIM score gate is proven."
        ),
    ),
    ReviewDecisionImpact(
        key="first_heavy_direct_vla_backbone",
        question=REVIEW_QUESTIONS[1],
        recommended_value="qwen",
        alternatives=("gemma", "cosmos_reason"),
        affected_gates=("dwc-nuscenes-mini-raw", "baseline-direct-vla"),
        affected_algorithm_steps=("A1-direct-vla-opendrive-autovla",),
        implementation_effect=(
            "Chooses which direct-VLA backbone receives the first real-data training recipe. "
            "Qwen matches existing StarVLA wrappers and keeps the first gate small."
        ),
        change_cost=(
            "Gemma or CosmosReason first requires additional wrapper/checkpoint import work before "
            "the direct trajectory head is proved on real data."
        ),
    ),
    ReviewDecisionImpact(
        key="opendrivevla_autovla_scope",
        question=REVIEW_QUESTIONS[2],
        recommended_value="opendrive_first_auto_backlog",
        alternatives=("both_first_class", "both_backlog"),
        affected_gates=("dwc-nuscenes-mini-raw", "baseline-direct-vla"),
        affected_algorithm_steps=("A1-direct-vla-opendrive-autovla", "A7-emerging-2026-review-backlog"),
        implementation_effect=(
            "Determines whether OpenDriveVLA and AutoVLA become immediate framework entries or remain "
            "tracked compatibility work."
        ),
        change_cost=(
            "Adding both now broadens implementation before P0/P1 dataset gates are green; keeping both "
            "backlog delays direct-VLA coverage beyond QwenDrivingTrajectory."
        ),
    ),
    ReviewDecisionImpact(
        key="post_nuscenes_dwc_gate_order",
        question=REVIEW_QUESTIONS[3],
        recommended_value="waymo_first",
        alternatives=("bench2drive_first", "parallel_if_capacity_allows"),
        affected_gates=("dwc-waymo-e2e-shard", "dwc-bench2drive-route"),
        affected_algorithm_steps=("A2-waymo-diffusion-open-x-av", "A3-bench2drive-unidrive"),
        implementation_effect=(
            "Chooses the next real-data conversion gate after nuScenes. Waymo first unlocks diffusion "
            "and export/RFS work earlier."
        ),
        change_cost=(
            "Bench2Drive first prioritizes route/CARLA readiness but delays Waymo diffusion/export evidence; "
            "parallel work increases PPU/storage coordination overhead."
        ),
    ),
    ReviewDecisionImpact(
        key="emerging_2026_algorithm_scope",
        question=REVIEW_QUESTIONS[4],
        recommended_value="tracked_backlog",
        alternatives=("promote_mindvla_u1", "promote_samoe_or_automot", "promote_lvdrive_latent_style"),
        affected_gates=("review-lock", "wma-reasoning-vla", "p2-py123d-expansion"),
        affected_algorithm_steps=("A5-wma-world-token-family", "A7-emerging-2026-review-backlog"),
        implementation_effect=(
            "Sets whether newly tracked 2026 methods are first-class now or stay as planned coverage until "
            "P0/P1 evidence is stable."
        ),
        change_cost=(
            "Promoting emerging methods adds new framework/config/test obligations before official "
            "dataset gates and metric boundaries are stable."
        ),
    ),
    ReviewDecisionImpact(
        key="p2_py123d_scope",
        question=REVIEW_QUESTIONS[5],
        recommended_value="fixture_only",
        alternatives=("add_av2_builder", "add_nuplan_builder", "add_av2_and_nuplan_builders"),
        affected_gates=("dwc-pandaset-py123d", "dwc-p2-py123d-batch"),
        affected_algorithm_steps=("A5-wma-world-token-family", "A7-emerging-2026-review-backlog"),
        implementation_effect=(
            "Sets whether P2 datasets stay fixture/py123d-row based for the first public release or get "
            "native raw builders now."
        ),
        change_cost=(
            "Adding AV2 or nuPlan raw builders increases dataset-specific maintenance before the native "
            "P0/P1 contract and public docs are locked."
        ),
    ),
)


REVIEW_DECISION_TEMPLATE_PATH = "docs/starvla_drive_review_decisions.md"


DONE_DEFINITION: tuple[str, ...] = (
    (
        "Every public non-private dataset has a public fixture and dataloader trainability; "
        "every P0/P1 dataset also has a real-data conversion path, DWC gate entry, and eval/export gate."
    ),
    (
        "Every planned key algorithm family has a registered framework, public "
        "config, shape/loss smoke, real-data trainability evidence, documented claim level, "
        "or an explicit review-approved backlog status."
    ),
    (
        "NAVSIM official metrics, Waymo official RFS packaging, and Bench2Drive "
        "closed-loop gates have artifacts or are explicitly scoped out by review."
    ),
    (
        "Public docs and configs contain no private roots, generated private "
        "manifests, credentials, or downloaded dataset artifacts."
    ),
    "Robot VLA behavior is not regressed by the native autonomous-driving additions.",
)


def phase_ids(entries: Iterable[RoadmapPhase] = ROADMAP_PLAN) -> tuple[str, ...]:
    return tuple(entry.phase_id for entry in entries)


def review_questions() -> tuple[str, ...]:
    return REVIEW_QUESTIONS


def review_scope_checklist() -> tuple[ReviewScopeItem, ...]:
    return REVIEW_SCOPE_CHECKLIST


def recommended_decision_locks() -> tuple[ReviewDecisionRecommendation, ...]:
    return RECOMMENDED_DECISION_LOCKS


def review_decision_impacts() -> tuple[ReviewDecisionImpact, ...]:
    return REVIEW_DECISION_IMPACTS


def decision_lock_keys() -> tuple[str, ...]:
    return tuple(entry.key for entry in RECOMMENDED_DECISION_LOCKS)


def done_definition() -> tuple[str, ...]:
    return DONE_DEFINITION


def markdown_table(entries: Iterable[RoadmapPhase] = ROADMAP_PLAN) -> str:
    rows = [
        "| Phase | Purpose | Gate | Status | Exit Evidence |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        exit_evidence = "<br>".join(entry.exit_evidence)
        rows.append(
            "| "
            f"{entry.phase_id} | "
            f"{entry.purpose} | "
            f"`{entry.gate}` | "
            f"{entry.status} | "
            f"{exit_evidence} |"
        )
    return "\n".join(rows)
