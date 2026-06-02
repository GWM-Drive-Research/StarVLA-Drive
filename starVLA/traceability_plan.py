"""Requirement traceability for the StarVLA-Drive review packet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class RequirementTraceabilityEntry:
    requirement_id: str
    user_requirement: str
    plan_coverage: tuple[str, ...]
    acceptance_evidence: tuple[str, ...]
    current_status: str
    next_evidence: tuple[str, ...]


TRACEABILITY_PLAN: tuple[RequirementTraceabilityEntry, ...] = (
    RequirementTraceabilityEntry(
        requirement_id="native-autodrive-framework",
        user_requirement="StarVLA should be a native autonomous-driving framework, not a wrapped robot/domain stack.",
        plan_coverage=(
            "Native package paths under starVLA/canonical, adapters, dataloader, model, eval, and tools",
            "No domains/driving or starVLA/driving package in the intended architecture",
            "CanonicalDrivingWindow plus manifest as the internal contract",
        ),
        acceptance_evidence=(
            "wrapper-package search has no runtime-code hits",
            "canonical schema, manifest, dataloader, and framework registry tests pass",
            "public docs point to native layout and not a driving wrapper package",
        ),
        current_status="native layout and smoke tests are implemented; keep enforcing with search checks",
        next_evidence=(
            "run full native-layout grep before commit",
            "confirm robot VLA imports still work after native additions",
        ),
    ),
    RequirementTraceabilityEntry(
        requirement_id="all-trainsets-trainable",
        user_requirement="All planned autonomous-driving training datasets should be trainable through this framework.",
        plan_coverage=(
            "Dataset trainability matrix in starVLA/dataset_plan.py",
            "DWC real-data gate matrix in starVLA/dwc_gate_plan.py",
            "P0/P1 public fixtures for NAVSIM, nuScenes, Waymo E2E, and Bench2Drive",
            "P2 public fixtures plus py123d-backed expansion plan for AV2, nuPlan, KITTI-360, and PandaSet",
        ),
        acceptance_evidence=(
            "each public non-private manifest validates",
            "each public non-private train config loads through dataset_py=manifest_dataset",
            "starVLA.tools.run_trainability_smoke records finite loss, backward, and parameter update rows for P0/P1/P2",
            "each P0/P1 real-data gate produces a finite action_loss batch",
            "each public P2 fixture validates and trains before real py123d gates are claimed",
        ),
        current_status=(
            "P0/P1/P2 public fixtures are trainable; DWC nuScenes-mini, NAVSIM trainval, "
            "Waymo E2E, Bench2Drive, nuPlan, and PandaSet tiny real-data gates pass; strict "
            "public fixture coverage has 82/82 planned reproduction frameworks after the latest "
            "company/university open-source expansion; the latest combined strict DWC trainability "
            "artifacts cover 81/82 planned frameworks; only the R3DPA/KITTI-360 standard raw gate "
            "still needs fresh DWC/PPU trajectory-action evidence; AV2 standard sensor root and "
            "KITTI-360 standard raw conversion remain pending"
        ),
        next_evidence=(
            "scale Waymo and Bench2Drive from tiny gates to repeatable manifest shards",
            "run first real py123d/raw P2 conversion for AV2 or KITTI-360 when standard roots are available",
            "rerun official NAVSIM PDMS/EPDMS for every promoted checkpoint/config before public claims",
        ),
    ),
    RequirementTraceabilityEntry(
        requirement_id="key-vla-algorithms",
        user_requirement="Implement current key autonomous-driving VLA/WMA algorithms in the framework.",
        plan_coverage=(
            "Algorithm reproduction matrix in starVLA/reproduction_plan.py",
            "Current algorithm coverage audit in starVLA/algorithm_coverage_plan.py",
            (
                "Registered smoke/compatibility entries for baseline, direct VLA, "
                "diffusion, UniDriveVLA, LaST-VLA, WMA, and reasoning variants"
            ),
            "Claim-level separation between smoke, trainable, official metric, and faithful reproduction",
        ),
        acceptance_evidence=(
            "every planned family has a registered framework.name and public config",
            "each framework builds and returns finite loss on canonical manifest batches",
            (
                "standard trainability smoke covers representative baseline, direct VLA, "
                "diffusion, WMA, and compatibility rows"
            ),
            "emerging algorithms have an explicit first-class or backlog decision before broad implementation",
            "faithful reproduction claims require upstream recipe/checkpoint mapping plus official benchmark artifacts",
        ),
        current_status=(
            "CPU-safe skeleton entries exist for all planned reproduction frameworks and they "
            "train on public canonical fixtures; DWC/PPU real-manifest evidence already proves the "
            "prior cloned open-source expansion, including DriveMoE, WAM-Flow, WAM-Diff, "
            "CoReVLA, ColaVLA, OpenREAD, AlphaDrive, ReflectDrive, Xiaomi DriveLaW/DriveMRP/"
            "WorldSplat, Li Auto DriveVLM/ReconDreamer/DriveDreamer4D/GaussianAD/GeoDrive, "
            "AutoDrive-R2, FSDrive, KnowVal, ExploreVLA, World4Drive, SparseOccVLA, ResWorld, "
            "VectorWorld, WorldDrive, SNG-VLA, ELF-VLA, VECTOR-Drive, UniWorldVLA, SimLingo, "
            "ORION, Senna, WiseAD, Drive-JEPA, Genesis, DGGT, GSDrive, MindDriver, doScenes, "
            "HERMES++, OneDrive, AutoDrive-P3, DynFlowDrive, MeanFuser, DeepSight, "
            "SimScale, RAD-2, DVGT-2, and "
            "Drive My Way; Alpamayo is cloned "
            "and mapped through the existing Alpamayo reasoning contract; OpenTau is cloned as a "
            "toolchain reference, while DriveFine and DriveDreamer-Policy are cloned as paper-stub "
            "sources without changing the trainable-framework denominator; the latest DeepSight/GSDrive/"
            "OneDrive/AutoDrive-P3/Drive My Way/DynFlowDrive/MindDriver/MeanFuser/doScenes/HERMES++/"
            "R3DPA/SimScale/RAD-2/DVGT-2 public-code sweep is cloned and mapped as a compatibility "
            "skeleton; R3DPA still requires a standard KITTI-360 raw trajectory-action DWC row; "
            "project-page or public-stub repos such as ChainFlow, ReflectDrive, Genesis, GaussianAD, "
            "and GeoDrive still need released upstream code or a reviewed paper-contract recipe; "
            "faithful upstream recipe/checkpoint conversion and Waymo/Bench2Drive official metrics remain pending"
        ),
        next_evidence=(
            "add heavy-backbone import/build recipes for Qwen/Gemma/CosmosReason",
            "add checkpoint/config conversion notes for UniDriveVLA, UniWorldVLA, SimLingo, "
            "LaST-VLA, DriveWorld, CoWorld, VLAWorld, DriveMoE, WAM-Flow, DriveLaW, and ColaVLA",
            "review whether MindVLA-U1, SAMoE-VLA, AutoMoT, LVDrive, LatentVLA, and "
            "StyleVLA stay backlog after the latest source expansion",
            "connect official NAVSIM, Waymo, and Bench2Drive metric gates",
        ),
    ),
    RequirementTraceabilityEntry(
        requirement_id="unified-eval-comparison",
        user_requirement="Evaluation should support one cross-dataset comparison surface for SOTA training runs.",
        plan_coverage=(
            "UnifiedEvalRecord in starVLA/eval/unified_leaderboard.py",
            "fixture smoke collection for NAVSIM, nuScenes, Waymo E2E, and Bench2Drive",
            "JSON and Markdown leaderboard artifacts with claim_level and metric_scope fields",
            "future official rows can replace fixture scopes without changing downstream comparison code",
        ),
        acceptance_evidence=(
            "python3 -m starVLA.eval.unified_leaderboard writes leaderboard.json and leaderboard.md",
            "tests/eval/test_unified_leaderboard.py covers normalization, sorting, writing, and CLI smoke",
            "DWC runbook includes a remote command that writes the same artifacts under scratch",
        ),
        current_status=(
            "unified fixture leaderboard implemented; DWC reference run appends an official "
            "NAVSIM PDMS row and keeps Waymo RFS plus Bench2Drive closed-loop pending"
        ),
        next_evidence=(
            "append per-checkpoint official NAVSIM PDMS/EPDMS rows after each promoted run",
            "append Waymo RFS rows after official challenge tooling validates submissions",
            "append Bench2Drive closed-loop rows after the CARLA bridge is implemented",
        ),
    ),
    RequirementTraceabilityEntry(
        requirement_id="reviewable-planning",
        user_requirement="Define the full plan first so it can be reviewed before broad implementation continues.",
        plan_coverage=(
            "docs/starvla_drive_review_packet.md checked-in review snapshot",
            (
                "export_review_plan combines dataset, algorithm, roadmap, traceability, "
                "review questions, and done definition"
            ),
            "sync test ensures the static review packet matches generated output",
        ),
        acceptance_evidence=(
            "python3 -m starVLA.tools.export_review_plan --format markdown works",
            "docs/starvla_drive_review_packet.md is synced with generated markdown",
            "review questions and done definition are present in the packet",
        ),
        current_status="review packet exists and is machine-synced",
        next_evidence=(
            "user reviews and approves or edits the six review questions",
            "lock approved defaults before broadening implementation",
        ),
    ),
    RequirementTraceabilityEntry(
        requirement_id="dwc-ppu-validation",
        user_requirement=(
            "Use DWC datasets and PPU to run real integration tests without "
            "leaking private environment assumptions."
        ),
        plan_coverage=(
            "docs/dwc_ppu_validation.md runbook",
            "DWC gate matrix in starVLA/dwc_gate_plan.py",
            "DWC/PPU phase gate in starVLA/roadmap_plan.py",
            "Dataset matrix real-data gates for nuScenes, NAVSIM/OpenScene, Waymo, and Bench2Drive",
        ),
        acceptance_evidence=(
            "fixed-root DWC probes pass",
            "STARVLA_PYTHON Torch CUDA probe reports devices",
            "PY123D_PYTHON imports py123d where needed",
            "generated private manifests remain under scratch and no private roots enter committed files",
        ),
        current_status=(
            "DWC roots and Torch CUDA were probed; P0/P1 real manifests plus nuPlan "
            "return finite CPU/CUDA loss; NAVSIM full official reference scoring passed; "
            "default remote Python still lacks py123d"
        ),
        next_evidence=(
            "identify py123d-capable interpreter or install environment",
            "rerun NAVSIM official scoring for promoted checkpoints rather than the reference smoke config",
            "add real-data shard gates for Waymo E2E and Bench2Drive",
        ),
    ),
    RequirementTraceabilityEntry(
        requirement_id="open-source-hygiene",
        user_requirement="Keep the framework simple, public, and suitable for the community.",
        plan_coverage=(
            "public fixtures and configs are DWC-free",
            "private-path validator rejects generated manifests with private roots",
            "dataset/model/eval dependencies remain lazy and optional where benchmarks are external",
        ),
        acceptance_evidence=(
            "private-path grep finds only validator constants and negative tests",
            "no credentials, generated private manifests, or downloaded datasets are committed",
            "public smoke commands run without DWC access",
        ),
        current_status="public-path hygiene checks pass for the current planning slice",
        next_evidence=(
            "run private-path grep before each commit",
            "keep benchmark/devkit imports lazy",
            "document license boundaries for every added dataset or checkpoint",
        ),
    ),
)


def requirement_ids(
    entries: Iterable[RequirementTraceabilityEntry] = TRACEABILITY_PLAN,
) -> tuple[str, ...]:
    return tuple(entry.requirement_id for entry in entries)


def markdown_table(entries: Iterable[RequirementTraceabilityEntry] = TRACEABILITY_PLAN) -> str:
    rows = [
        "| Requirement | Coverage | Current Status | Next Evidence |",
        "| --- | --- | --- | --- |",
    ]
    for entry in entries:
        coverage = "<br>".join(entry.plan_coverage)
        next_evidence = "<br>".join(entry.next_evidence)
        rows.append(
            "| "
            f"`{entry.requirement_id}`: {entry.user_requirement} | "
            f"{coverage} | "
            f"{entry.current_status} | "
            f"{next_evidence} |"
        )
    return "\n".join(rows)
