"""Structured trainability plan for autonomous-driving datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

P0 = "P0"
P1 = "P1"
P2 = "P2"
PRIVATE_GATED = "private_gated"


@dataclass(frozen=True)
class DatasetPlanEntry:
    dataset: str
    priority: str
    adapter: str
    public_fixture_manifest: str | None
    public_fixture_root: str | None
    public_train_config: str | None
    raw_builder: str | None
    real_data_gate: str
    trainability_done_when: str
    metric_gate: str
    status: str
    next_evidence: tuple[str, ...]
    reference_url: str | None = None


DATASET_PLAN: tuple[DatasetPlanEntry, ...] = (
    DatasetPlanEntry(
        dataset="NAVSIM/OpenScene",
        priority=P0,
        adapter="starVLA/adapters/navsim_adapter.py",
        public_fixture_manifest="examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl",
        public_fixture_root="examples/NAVSIM/fixtures/manifest_smoke",
        public_train_config="examples/NAVSIM/train_files/manifest_smoke.yaml",
        raw_builder="starVLA/tools/build_navsim_manifest.py",
        real_data_gate=(
            "build a tiny trainval canonical manifest from OpenScene/NAVSIM logs, "
            "then separately run the official NAVSIM evaluator for PDMS/EPDMS"
        ),
        trainability_done_when=(
            "trainval manifest validates and NAVSIM baseline/VLA/reasoning configs "
            "load through manifest_dataset with finite CPU and PPU/CUDA action_loss"
        ),
        metric_gate="official NAVSIM PDMS/EPDMS artifact",
        status=(
            "public fixture trainable; DWC trainval tiny gate passed; "
            "DWC full official NAVSIM score artifact validated"
        ),
        next_evidence=(
            "expand the NAVSIM trainval manifest beyond the two-window gate",
            "rerun official NAVSIM PDMS/EPDMS for each promoted checkpoint/config before public claims",
        ),
        reference_url="https://github.com/autonomousvision/navsim",
    ),
    DatasetPlanEntry(
        dataset="nuScenes mini",
        priority=P0,
        adapter="starVLA/adapters/nuscenes_adapter.py",
        public_fixture_manifest="examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl",
        public_fixture_root="examples/nuScenes/fixtures/manifest_smoke",
        public_train_config="examples/nuScenes/train_files/manifest_smoke.yaml",
        raw_builder="starVLA/tools/build_nuscenes_manifest.py",
        real_data_gate="build a tiny manifest from mounted official nuScenes tables",
        trainability_done_when=(
            "raw tiny manifest validates and trains through manifest_dataset "
            "with finite action_loss"
        ),
        metric_gate="debug open-loop ADE/FDE only",
        status="public fixture trainable; DWC raw-table tiny gate passed for nuScenes-mini",
        next_evidence=(
            "expand raw-table gate beyond two CAM_FRONT windows",
            "add debug open-loop ADE/FDE smoke on generated mini manifests",
        ),
        reference_url="https://www.nuscenes.org/",
    ),
    DatasetPlanEntry(
        dataset="Waymo E2E/WOD-E2E",
        priority=P1,
        adapter="starVLA/adapters/waymo_e2e_adapter.py",
        public_fixture_manifest="examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl",
        public_fixture_root="examples/WaymoE2E/fixtures/manifest_smoke",
        public_train_config="examples/WaymoE2E/train_files/manifest_smoke.yaml",
        raw_builder="starVLA/tools/build_waymo_e2e_manifest.py",
        real_data_gate="convert a small mounted E2EDFrame train shard into canonical manifest windows",
        trainability_done_when=(
            "manifest shard validates, batches train with finite loss, and "
            "prediction export produces challenge-ready rows"
        ),
        metric_gate="Waymo RFS/challenge export",
        status=(
            "public fixture trainable; DWC E2EDFrame tiny gate passed; "
            "SDK-free submission export ready; official RFS pending"
        ),
        next_evidence=(
            "scale small-shard conversion into repeatable manifest shards",
            "validate official protobuf/RFS packaging in a Waymo SDK runtime",
        ),
        reference_url="https://waymo.com/open/challenges/2025/e2e-driving/",
    ),
    DatasetPlanEntry(
        dataset="Bench2Drive",
        priority=P1,
        adapter="starVLA/adapters/bench2drive_adapter.py",
        public_fixture_manifest="examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl",
        public_fixture_root="examples/Bench2Drive/fixtures/manifest_smoke",
        public_train_config="examples/Bench2Drive/train_files/manifest_smoke.yaml",
        raw_builder="starVLA/tools/build_manifest_from_records.py --dataset bench2drive",
        real_data_gate="convert a route/measurement subset into canonical manifest windows",
        trainability_done_when=(
            "manifest validates, batches train with finite loss, and route command "
            "fields survive adapter, collate, and framework input"
        ),
        metric_gate="CARLA closed-loop driving score",
        status=(
            "public fixture trainable; DWC route tiny gate passed; "
            "control export validates; CARLA closed-loop score pending"
        ),
        next_evidence=(
            "increase real route/sample limits beyond the tiny gate",
            "wire Bench2Drive CARLA closed-loop agent bridge and normalize score artifacts",
        ),
        reference_url="https://github.com/Thinklab-SJTU/Bench2Drive",
    ),
    DatasetPlanEntry(
        dataset="Argoverse 2",
        priority=P2,
        adapter="starVLA/adapters/py123d_adapter.py",
        public_fixture_manifest="examples/Argoverse2/fixtures/manifest_smoke/manifest.jsonl",
        public_fixture_root="examples/Argoverse2/fixtures/manifest_smoke",
        public_train_config="examples/Argoverse2/train_files/manifest_smoke.yaml",
        raw_builder="py123d export -> build_manifest_from_records",
        real_data_gate="export py123d rows into canonical records",
        trainability_done_when="manifest validates and trains on camera/map/trajectory fields",
        metric_gate="open-loop smoke",
        status=(
            "public fixture trainable; current DWC audit is missing a standard AV2 sensor root; "
            "inspected unstructured shard is image QA/VQA only and marked pretraining-only; "
            "trajectory py123d export pending"
        ),
        next_evidence=(
            "locate or extract a standard AV2 sensor root with ego future trajectory labels",
            "validate AV2 real manifest through manifest_dataset",
        ),
        reference_url="https://www.argoverse.org/av2.html",
    ),
    DatasetPlanEntry(
        dataset="nuPlan",
        priority=P2,
        adapter="starVLA/adapters/py123d_adapter.py plus starVLA/tools/build_nuplan_manifest.py",
        public_fixture_manifest="examples/nuPlan/fixtures/manifest_smoke/manifest.jsonl",
        public_fixture_root="examples/nuPlan/fixtures/manifest_smoke",
        public_train_config="examples/nuPlan/train_files/manifest_smoke.yaml",
        raw_builder="starVLA/tools/build_nuplan_manifest.py",
        real_data_gate="export route/map-heavy planning windows into canonical records",
        trainability_done_when="route/map-heavy manifest validates and trains through the same dataloader",
        metric_gate="open-loop smoke, later NAVSIM-style planner analysis",
        status="public fixture trainable; DWC nuPlan mini converted-pickle tiny gate passed",
        next_evidence=(
            "expand the mounted nuPlan converted-pickle gate beyond two frames",
            "add route/map-heavy open-loop metric smoke on generated nuPlan manifests",
        ),
        reference_url="https://www.nuscenes.org/nuplan",
    ),
    DatasetPlanEntry(
        dataset="KITTI-360",
        priority=P2,
        adapter="starVLA/adapters/py123d_adapter.py",
        public_fixture_manifest="examples/KITTI360/fixtures/manifest_smoke/manifest.jsonl",
        public_fixture_root="examples/KITTI360/fixtures/manifest_smoke",
        public_train_config="examples/KITTI360/train_files/manifest_smoke.yaml",
        raw_builder="py123d export -> build_manifest_from_records",
        real_data_gate="export py123d rows into perception/world pretraining records",
        trainability_done_when="perception/world pretraining manifest validates and trains",
        metric_gate="smoke only",
        status=(
            "public fixture trainable; DWC fallback root is visible but not confirmed as "
            "standard raw KITTI-360 for py123d; real manifest trainability pending"
        ),
        next_evidence=(
            "locate or extract a standard KITTI-360 raw sample root",
            "run py123d row export on that mounted sample",
            "validate world/perception availability flags on real manifests",
        ),
        reference_url="https://www.cvlibs.net/datasets/kitti-360/",
    ),
    DatasetPlanEntry(
        dataset="PandaSet",
        priority=P2,
        adapter="starVLA/adapters/py123d_adapter.py",
        public_fixture_manifest="examples/PandaSet/fixtures/manifest_smoke/manifest.jsonl",
        public_fixture_root="examples/PandaSet/fixtures/manifest_smoke",
        public_train_config="examples/PandaSet/train_files/manifest_smoke.yaml",
        raw_builder="py123d export -> build_manifest_from_records",
        real_data_gate="export py123d rows into perception/world pretraining records",
        trainability_done_when="perception/world pretraining manifest validates and trains",
        metric_gate="smoke only",
        status=(
            "public fixture trainable; DWC PandaSet log 001 builds a py123d-backed "
            "canonical manifest and passes CPU/PPU trainability"
        ),
        next_evidence=(
            "expand the PandaSet py123d gate beyond the two-window smoke",
            "validate camera/lidar/world target availability flags on larger real manifests",
        ),
        reference_url="https://pandaset.org/",
    ),
    DatasetPlanEntry(
        dataset="Physical-AI/Alpamayo-style data",
        priority=PRIVATE_GATED,
        adapter="future reasoning-data adapter",
        public_fixture_manifest=None,
        public_fixture_root=None,
        public_train_config=None,
        raw_builder=None,
        real_data_gate="only ingest if license and model/data access permit open-source-compatible use",
        trainability_done_when=(
            "reasoning prompt, navigation text, ego history, and trajectory target "
            "manifest validates and trains"
        ),
        metric_gate="NAVSIM transfer plus explanation audit",
        status="planned private/license-gated dataset",
        next_evidence=(
            "confirm licensing and access boundaries",
            "define reasoning prompt and explanation target schema",
        ),
        reference_url=None,
    ),
)


def dataset_names(entries: Iterable[DatasetPlanEntry] = DATASET_PLAN) -> tuple[str, ...]:
    return tuple(entry.dataset for entry in entries)


def markdown_table(entries: Iterable[DatasetPlanEntry] = DATASET_PLAN) -> str:
    rows = [
        "| Dataset | Priority | Adapter | Public Config | Status | Metric Gate | Next Evidence |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        next_evidence = "<br>".join(entry.next_evidence)
        public_config = f"`{entry.public_train_config}`" if entry.public_train_config else "planned"
        rows.append(
            "| "
            f"{entry.dataset} | "
            f"{entry.priority} | "
            f"`{entry.adapter}` | "
            f"{public_config} | "
            f"{entry.status} | "
            f"{entry.metric_gate} | "
            f"{next_evidence} |"
        )
    return "\n".join(rows)
