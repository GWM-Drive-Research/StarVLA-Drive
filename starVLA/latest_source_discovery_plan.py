"""Reviewable discovery plan for latest autonomous-driving VLA/WMA sources."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

LAST_REVIEWED_ON = "2026-05-26"


DISCOVERY_METHODS = (
    "GitHub organization scan: xiaomi-research",
    "GitHub organization scan: xiaomi-mlab",
    "GitHub organization scan: LiAutoAD",
    "GitHub organization scan: Huawei",
    "GitHub repository search: autonomous driving VLA",
    "GitHub repository search: DriveVLA / NAVSIM / Bench2Drive / driving world model",
    "Awesome-LLM4AD latest-2026 sweep for public Code rows and no-code project pages",
    "Project-page follow-up for no-public-code rows such as VLA-World, X-World, UniDrive-WM, and DiffVLA",
)


@dataclass(frozen=True)
class SourceDiscoveryBucket:
    bucket_id: str
    label: str
    source_names: tuple[str, ...]
    pending_names: tuple[str, ...]
    notes: str

    def __post_init__(self) -> None:
        if not self.bucket_id.strip():
            raise ValueError("bucket_id must be non-empty")
        if not self.label.strip():
            raise ValueError(f"{self.bucket_id} label must be non-empty")
        if not self.source_names and not self.pending_names:
            raise ValueError(f"{self.bucket_id} must track at least one source")


SOURCE_DISCOVERY_BUCKETS: tuple[SourceDiscoveryBucket, ...] = (
    SourceDiscoveryBucket(
        bucket_id="xiaomi_ev_research",
        label="Xiaomi Research / Xiaomi EV / Xiaomi MLab",
        source_names=(
            "UniDriveVLA",
            "OneVL",
            "ReCogDrive",
            "MindDrive",
            "ORION",
            "DriveLaW",
            "DriveMRP",
            "WorldSplat",
            "Genesis",
            "DGGT",
            "DriveFine",
        ),
        pending_names=(),
        notes=(
            "All discovered public Xiaomi driving VLA/WMA repositories are mirrored or cloned. "
            "DriveFine and Genesis remain release-stub/source-only for faithful reproduction until code is released."
        ),
    ),
    SourceDiscoveryBucket(
        bucket_id="li_auto_ad",
        label="Li Auto AD",
        source_names=(
            "LightVLA",
            "DriveVLM",
            "DIVE",
            "ReconDreamer",
            "DriveDreamer4D",
            "DriveDreamer-Policy",
            "GaussianAD",
            "GeoDrive",
            "StateTransformer-2",
        ),
        pending_names=(),
        notes=(
            "Li Auto repositories are tracked separately as driving-native, world-model, project-page, "
            "planner-baseline, or robot-VLA transfer rows; source-only rows do not increase faithful SOTA claims."
        ),
    ),
    SourceDiscoveryBucket(
        bucket_id="xpeng_related",
        label="XPENG and XPENG-affiliated work",
        source_names=("EvoDriveVLA",),
        pending_names=("XPENG VLA 2.0 / X-World",),
        notes=(
            "EvoDriveVLA is public and mapped. XPENG VLA 2.0 / X-World has no public Git repository "
            "in the current discovery pass and remains pending."
        ),
    ),
    SourceDiscoveryBucket(
        bucket_id="huawei_associated",
        label="Huawei-associated open work",
        source_names=("GenieDrive",),
        pending_names=("VLA-World",),
        notes=(
            "GenieDrive is public and mapped. VLA-World is tracked as a Huawei-associated project page "
            "without a public Git repository in the current discovery pass."
        ),
    ),
    SourceDiscoveryBucket(
        bucket_id="university_open_academic",
        label="University and open academic projects",
        source_names=(
            "AutoDrive-R2",
            "FSDrive",
            "KnowVal",
            "Senna",
            "WiseAD",
            "Drive-JEPA",
            "OpenDriveVLA",
            "AutoVLA",
            "LaST-VLA",
            "UniWorldVLA",
            "DriveWorld-VLA",
            "CoWorld-VLA",
            "Impromptu-VLA",
            "ChainFlow-VLA",
            "DriveMoE",
            "WAM-Flow",
            "WAM-Diff",
            "CoReVLA",
            "SimLingo",
            "ColaVLA",
            "OpenREAD",
            "AlphaDrive",
            "ReflectDrive",
            "DriveVLA-W0",
            "VGGDrive",
            "ExploreVLA",
            "World4Drive",
            "UniVLA",
            "OpenTau",
            "SAMoE-VLA",
            "StyleVLA",
            "SparseOccVLA",
            "ResWorld",
            "VectorWorld",
            "WorldDrive",
            "SNG-VLA",
            "ELF-VLA",
            "VECTOR-Drive",
            "DrivePI",
            "DeepSight",
            "GSDrive",
            "OneDrive",
            "AutoDrive-P3",
            "Drive My Way",
            "DynFlowDrive",
            "MindDriver",
            "MeanFuser",
            "doScenes-VLM-Planning",
            "HERMES++",
            "R3DPA",
            "SimScale",
            "RAD-2",
            "DVGT-2",
            "CoWVLA",
        ),
        pending_names=(
            "UniDrive-WM",
            "DiffVLA",
            "CriticVLA",
            "ProDrive",
            "SGDrive",
            "LatentVLA",
            "DriveVLM-RL",
            "Sim2Real-AD",
            "UniDWM",
            "GEM",
        ),
        notes=(
            "Academic rows include first-class framework mappings, source-only toolchains, and public-stub "
            "contracts. Project pages without Git remain pending."
        ),
    ),
    SourceDiscoveryBucket(
        bucket_id="nvidia_physical_ai",
        label="NVIDIA Physical AI",
        source_names=("Alpamayo 1",),
        pending_names=(),
        notes=(
            "Alpamayo is cloned and mapped as a reasoning/action contract. Gated model and data access stay "
            "outside public defaults."
        ),
    ),
)


def bucket_source_names(buckets: Iterable[SourceDiscoveryBucket] = SOURCE_DISCOVERY_BUCKETS) -> tuple[str, ...]:
    return tuple(name for bucket in buckets for name in bucket.source_names)


def bucket_pending_names(buckets: Iterable[SourceDiscoveryBucket] = SOURCE_DISCOVERY_BUCKETS) -> tuple[str, ...]:
    return tuple(name for bucket in buckets for name in bucket.pending_names)
