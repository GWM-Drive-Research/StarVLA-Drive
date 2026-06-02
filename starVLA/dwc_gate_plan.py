"""DWC/PPU gate plan for real autonomous-driving dataset trainability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class DwcGateEntry:
    gate_id: str
    dataset: str
    priority: str
    root_envs: tuple[str, ...]
    input_format: str
    conversion_plan: str
    train_smoke_frameworks: tuple[str, ...]
    pass_criteria: tuple[str, ...]
    current_evidence: str
    next_actions: tuple[str, ...]
    status: str


DWC_GATE_PLAN: tuple[DwcGateEntry, ...] = (
    DwcGateEntry(
        gate_id="dwc-nuscenes-mini-raw",
        dataset="nuScenes mini",
        priority="P0",
        root_envs=("DWC_NUSCENES_ROOT", "STARVLA_DWC_WORKDIR", "STARVLA_PYTHON"),
        input_format="official nuScenes v1.0-mini JSON tables plus camera sample files",
        conversion_plan=(
            "run starVLA.tools.build_nuscenes_manifest into scratch, then validate "
            "the generated manifest and train one tiny batch through manifest_dataset"
        ),
        train_smoke_frameworks=("DrivingTrajectorySmoke", "QwenDrivingTrajectory", "DriveWorldVLACompat"),
        pass_criteria=(
            "manifest validator reports no issues",
            "CPU action_loss is finite",
            "PPU/CUDA action_loss is finite",
            "generated private manifest remains outside git",
        ),
        current_evidence="passed with a two-window CAM_FRONT raw-table manifest on PPU",
        next_actions=(
            "increase the limit beyond the two-window gate",
            "add debug open-loop ADE/FDE over the generated manifest",
        ),
        status="passed_tiny_gate",
    ),
    DwcGateEntry(
        gate_id="dwc-navsim-official",
        dataset="NAVSIM/OpenScene",
        priority="P0",
        root_envs=(
            "DWC_OPENSCENE_ROOT",
            "DWC_OPENSCENE_LAYOUT_ROOT",
            "DWC_OPENSCENE_PACKAGE_ROOT",
            "NAVSIM_DEVKIT_ROOT",
            "NAVSIM_EVAL_ENV_ROOT",
            "NAVSIM_EVAL_PYTHON",
            "NAVSIM_METRIC_CACHE",
            "NUPLAN_MAPS_ROOT",
            "MICROMAMBA",
            "STARVLA_PYTHON",
        ),
        input_format=(
            "extracted OpenScene/NAVSIM trainval logs and sensor blobs for trainability; "
            "official-layout shim plus NAVSIM metric cache for PDMS/EPDMS"
        ),
        conversion_plan=(
            "run starVLA.tools.build_navsim_manifest on trainval logs for canonical "
            "training windows; separately prepare the official OpenScene symlink layout, "
            "install StarVLANAVSIMAgent into the official devkit, build metric cache "
            "metadata when missing, and run navsim/planning/script/run_pdm_score.py "
            "with Hydra overrides"
        ),
        train_smoke_frameworks=(
            "DrivingPDMPlanner",
            "DrivingTransFuserPlanner",
            "LaSTVLACompat",
            "ReasoningVLACompat",
            "AlpamayoReasoningCompat",
        ),
        pass_criteria=(
            "trainval canonical manifest validates with future ego trajectory labels",
            "NAVSIM planner/reasoning frameworks return finite CPU and PPU/CUDA action_loss",
            "StarVLANAVSIMAgent imports inside the official devkit",
            "official run_pdm_score.py emits a metrics artifact",
            "PDMS/EPDMS values are recorded before any NAVSIM claim",
        ),
        current_evidence=(
            "DWC auto_p0 NAVSIM/OpenScene has extracted trainval/test/private logs, "
            "sensor blobs, and navhard two-stage data; devkit entrypoint and agent "
            "config installation pass; Python 3.9 NAVSIM eval env imports hydra, "
            "omegaconf, nuplan, navsim, torch, and pytorch_lightning; official "
            "layout shim is ready; capped metric-cache smoke wrote metadata; "
            "capped run_pdm_score.py exited successfully and wrote a NAVSIM score CSV; "
            "one trainval log now builds a two-window canonical manifest and returns "
            "finite CPU/CUDA action_loss for five NAVSIM planner/reasoning frameworks; "
            "full navhard_two_stage metric-cache generation completed with 5912 successful "
            "scenarios and zero failed scenarios; official score conversion reads PDMS from "
            "the extended_pdm_score_combined summary row and passes the NAVSIM official gate"
        ),
        next_actions=(
            "expand the trainval canonical manifest beyond the two-window gate",
            "rerun full official scoring for each promoted checkpoint/config",
            "append official NAVSIM metrics rows into the unified leaderboard for each run",
            "keep tiny/capped official scorer artifacts marked smoke-only",
        ),
        status="passed_trainval_and_official_metric_gate",
    ),
    DwcGateEntry(
        gate_id="dwc-waymo-e2e-shard",
        dataset="Waymo E2E/WOD-E2E",
        priority="P1",
        root_envs=("DWC_WAYMO_E2E_ROOT", "STARVLA_DWC_WORKDIR", "STARVLA_PYTHON"),
        input_format="Waymo E2E TFRecord shards plus scenario-cluster metadata",
        conversion_plan=(
            "run starVLA.tools.build_waymo_e2e_manifest on one mounted E2EDFrame "
            "TFRecord shard; it reads TFRecord framing without TensorFlow and writes "
            "canonical Waymo E2E windows directly"
        ),
        train_smoke_frameworks=("DiffusionLTFPlanner", "CoWorldVLACompat"),
        pass_criteria=(
            "one mounted shard converts into canonical windows",
            "manifest validator reports no issues",
            "DiffusionLTFPlanner returns finite CPU and PPU/CUDA action_loss",
            "Waymo prediction/export smoke writes challenge-shaped rows",
        ),
        current_evidence=(
            "DWC auto_p0 Waymo E2E root contains 263 train, 93 val, and 266 test "
            "TFRecord shards; no-deps Waymo E2EDFrame proto parsing works; one "
            "train shard converted into two canonical windows with a clean manifest; "
            "DiffusionLTFPlanner and CoWorldVLACompat return finite CPU and PPU/CUDA "
            "action_loss; JSONL and submission JSON export smoke produced two "
            "E2ED_SUBMISSION rows with 20 4Hz waypoints; optional protobuf writer is "
            "implemented and awaits a Waymo SDK runtime for real .bin validation"
        ),
        next_actions=(
            "scale the builder from tiny shard caps to manifest shards",
            "run optional official protobuf packaging when the Waymo SDK is available",
            "run RFS/export validation in the official challenge tooling",
            "decide whether to vendor documented proto install instructions or keep sdk_path override only",
        ),
        status="passed_tiny_gate_export_smoke_passed_proto_writer_implemented",
    ),
    DwcGateEntry(
        gate_id="dwc-bench2drive-route",
        dataset="Bench2Drive",
        priority="P1",
        root_envs=("DWC_BENCH2DRIVE_PACKAGE_ROOT", "STARVLA_DWC_WORKDIR", "STARVLA_PYTHON"),
        input_format="Bench2Drive route tarballs and download manifest",
        conversion_plan=(
            "run starVLA.tools.build_bench2drive_manifest on one route archive, "
            "copy selected camera frames into scratch, and convert annotation pose/speed/"
            "command fields into ego-frame trajectory targets"
        ),
        train_smoke_frameworks=("UniDriveVLACompat", "VLAWorldCompat"),
        pass_criteria=(
            "one route package extracts under scratch",
            "route command and measurements survive canonical conversion",
            "manifest validator reports no issues",
            "UniDriveVLACompat returns finite CPU and PPU/CUDA action_loss",
            "Bench2Drive control export validates bounded steer/throttle/brake rows",
        ),
        current_evidence=(
            "DWC root contains complete Bench2Drive route tarballs; a two-window route manifest "
            "was generated from a real archive and returned finite CPU/CUDA action_loss for "
            "DrivingTrajectorySmoke, UniDriveVLACompat, VLAWorldCompat, LVDriveCompat, and "
            "StyleVLACompat; control-export validation now passes on the generated DWC route manifest "
            "with bounded steer/throttle/brake rows"
        ),
        next_actions=(
            "increase the route/sample limit after the two-window gate",
            "run the CARLA closed-loop runtime as a separate official metric gate",
        ),
        status="passed_tiny_gate_control_export_ready",
    ),
    DwcGateEntry(
        gate_id="dwc-pandaset-py123d",
        dataset="PandaSet",
        priority="P2",
        root_envs=("DWC_PANDASET_ROOT", "PY123D_PYTHON", "STARVLA_DWC_WORKDIR", "STARVLA_PYTHON"),
        input_format="PandaSet per-scene camera, lidar, meta, and annotation directories",
        conversion_plan=(
            "run starVLA.tools.build_py123d_manifest with a py123d-capable "
            "conversion interpreter, then train from the generated manifest with "
            "the standard StarVLA runtime"
        ),
        train_smoke_frameworks=("DrivingTrajectorySmoke", "DriveWorldVLACompat"),
        pass_criteria=(
            "py123d-backed builder produces a canonical StarVLA manifest",
            "camera and optional lidar availability flags validate",
            "CPU and PPU/CUDA finite action_loss smoke passes through manifest_dataset",
        ),
        current_evidence=(
            "DWC PandaSet root contains raw log directories; py123d conversion environment "
            "imports PandaSet parser; log 001 builds a two-window canonical manifest with six "
            "camera streams and valid [3, 6] trajectory targets; DrivingTrajectorySmoke and "
            "DriveWorldVLACompat return finite CPU/CUDA action_loss with backward/update evidence"
        ),
        next_actions=(
            "increase PandaSet scene and frame limits beyond the two-window smoke",
            "add explicit lidar/world-target availability summaries for larger PandaSet manifests",
        ),
        status="passed_py123d_tiny_gate",
    ),
    DwcGateEntry(
        gate_id="dwc-p2-py123d-batch",
        dataset="Argoverse 2, nuPlan, KITTI-360",
        priority="P2",
        root_envs=(
            "DWC_AV2_ROOT",
            "DWC_NUPLAN_ROOT",
            "DWC_KITTI360_ROOT",
            "PY123D_PYTHON",
            "STARVLA_DWC_WORKDIR",
            "STARVLA_PYTHON",
        ),
        input_format="dataset-native roots or py123d-supported exports",
        conversion_plan=(
            "use py123d as the upstream reader/exporter where available; for nuPlan mini, "
            "use the native converted-pickle builder to write CanonicalDrivingWindow manifests "
            "without importing py123d in training"
        ),
        train_smoke_frameworks=("DrivingTrajectorySmoke", "DriveWorldVLACompat"),
        pass_criteria=(
            "each dataset produces at least one canonical manifest shard",
            "availability flags explain missing map, lidar, or world labels",
            "finite action_loss smoke passes for every claimed dataset",
        ),
        current_evidence=(
            "current DWC audit with dataset-specific root checks finds nuPlan and PandaSet ready "
            "for claimed tiny gates, but no standard AV2 sensor root. The inspected AV2 "
            "unstructured shard is image QA/VQA data rather than trajectory supervision and is "
            "marked pretraining-only. KITTI-360 visible candidates include point-cloud/segmentation, "
            "semantic scene-completion, and preprocessed world-feature data, but no standard raw "
            "root or StarVLA trajectory-action trainability claim. nuPlan mini converted-pickle data "
            "builds a two-window canonical manifest and returns finite CPU/CUDA action_loss for "
            "DrivingTrajectorySmoke and DriveWorldVLACompat; PandaSet now has its own py123d tiny gate"
        ),
        next_actions=(
            "expand the native nuPlan converted-pickle gate beyond two frames",
            "locate or extract a standard AV2 sensor root with ego future trajectory labels",
            "confirm a standard raw KITTI-360 root; current fallback candidates are pretraining-only",
        ),
        status="passed_nuplan_native_gate_pandaset_py123d_gate_av2_kitti_pending",
    ),
)


def gate_ids(entries: Iterable[DwcGateEntry] = DWC_GATE_PLAN) -> tuple[str, ...]:
    return tuple(entry.gate_id for entry in entries)


def markdown_table(entries: Iterable[DwcGateEntry] = DWC_GATE_PLAN) -> str:
    rows = [
        "| Gate | Dataset | Priority | Root Envs | Input Format | Status | Pass Criteria | Next Actions |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        root_envs = "<br>".join(f"`{env}`" for env in entry.root_envs)
        criteria = "<br>".join(entry.pass_criteria)
        next_actions = "<br>".join(entry.next_actions)
        rows.append(
            "| "
            f"`{entry.gate_id}` | "
            f"{entry.dataset} | "
            f"{entry.priority} | "
            f"{root_envs} | "
            f"{entry.input_format} | "
            f"{entry.status} | "
            f"{criteria} | "
            f"{next_actions} |"
        )
    return "\n".join(rows)
