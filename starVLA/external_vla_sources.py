"""Catalog of public autonomous-driving VLA/WMA upstream repositories.

The source code under ``third_party/`` is intentionally ignored by git. This
module records which public upstream projects are expected to be cloned locally
and how each maps into StarVLA's native canonical driving contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ExternalVLASource:
    name: str
    organization: str
    upstream_url: str
    clone_path: str | None
    framework_name: str | None
    datasets: tuple[str, ...]
    metric_gates: tuple[str, ...]
    source_status: str
    implementation_status: str
    notes: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("source name must be non-empty")
        if not self.organization.strip():
            raise ValueError(f"{self.name} organization must be non-empty")
        if not self.upstream_url.startswith("https://"):
            raise ValueError(f"{self.name} upstream_url must be https")
        if self.clone_path is not None and not self.clone_path.startswith("third_party/"):
            raise ValueError(f"{self.name} clone_path must live under third_party/")
        if self.framework_name is not None and not self.framework_name.strip():
            raise ValueError(f"{self.name} framework_name must be non-empty when present")
        if not self.datasets:
            raise ValueError(f"{self.name} must list at least one dataset or benchmark")
        if not self.metric_gates:
            raise ValueError(f"{self.name} must list at least one metric gate")


OPEN_SOURCE_VLA_SOURCES: tuple[ExternalVLASource, ...] = (
    ExternalVLASource(
        name="UniDriveVLA",
        organization="Xiaomi Research",
        upstream_url="https://github.com/xiaomi-research/unidrivevla",
        clone_path="third_party/unidrivevla",
        framework_name="UniDriveVLACompat",
        datasets=("nuScenes", "Bench2Drive"),
        metric_gates=("nuScenes open-loop", "Bench2Drive closed-loop"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Mixture-of-Transformers driving VLA with released training/eval code and weights.",
    ),
    ExternalVLASource(
        name="OneVL",
        organization="Xiaomi Research",
        upstream_url="https://github.com/xiaomi-research/onevl",
        clone_path="third_party/onevl",
        framework_name="OneVLCompat",
        datasets=("NAVSIM", "ROADWork"),
        metric_gates=("NAVSIM PDMS", "ROADWork open-loop"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Latent-CoT driving VLA; StarVLA first maps it to NAVSIM trajectory-action smoke.",
    ),
    ExternalVLASource(
        name="ReCogDrive",
        organization="Xiaomi Research",
        upstream_url="https://github.com/xiaomi-research/recogdrive",
        clone_path="third_party/recogdrive",
        framework_name="ReCogDriveCompat",
        datasets=("NAVSIM", "Bench2Drive", "DriveLM", "DriveBench"),
        metric_gates=("NAVSIM PDMS", "Bench2Drive closed-loop"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Cognitive VLA plus diffusion planner; faithful reproduction still needs released recipe conversion.",
    ),
    ExternalVLASource(
        name="MindDrive",
        organization="Xiaomi MLab",
        upstream_url="https://github.com/xiaomi-mlab/MindDrive",
        clone_path="third_party/minddrive",
        framework_name="MindDriveCompat",
        datasets=("Bench2Drive", "CARLA"),
        metric_gates=("Bench2Drive driving score", "CARLA closed-loop"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Online-RL VLA over linguistic decisions and trajectories.",
    ),
    ExternalVLASource(
        name="ORION",
        organization="Xiaomi MLab / HUST",
        upstream_url="https://github.com/xiaomi-mlab/Orion",
        clone_path="third_party/orion",
        framework_name="OrionCompat",
        datasets=("Bench2Drive", "CARLA"),
        metric_gates=("Bench2Drive driving score", "Bench2Drive success rate"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="ICCV 2025 vision-language instructed action generation framework with training and eval code.",
    ),
    ExternalVLASource(
        name="DriveLaW",
        organization="Xiaomi Research",
        upstream_url="https://github.com/xiaomi-research/drivelaw",
        clone_path="third_party/xiaomi-drivelaw",
        framework_name="DriveLaWCompat",
        datasets=("NAVSIM", "latent driving world data"),
        metric_gates=("NAVSIM PDMS", "future video prediction metrics"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="CVPR 2026 latent world model that unifies planning and video generation.",
    ),
    ExternalVLASource(
        name="DriveMRP",
        organization="Xiaomi Research",
        upstream_url="https://github.com/xiaomi-research/drivemrp",
        clone_path="third_party/xiaomi-drivemrp",
        framework_name="DriveMRPCompat",
        datasets=("nuPlan", "DriveMRP-10K"),
        metric_gates=("motion-risk prediction accuracy", "nuPlan-derived risk smoke"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "Motion-risk prediction VLM data and training recipe; StarVLA maps it to reasoning metadata "
            "plus trajectory gates."
        ),
    ),
    ExternalVLASource(
        name="WorldSplat",
        organization="Xiaomi Research",
        upstream_url="https://github.com/xiaomi-research/worldsplat",
        clone_path="third_party/xiaomi-worldsplat",
        framework_name="WorldSplatCompat",
        datasets=("nuScenes",),
        metric_gates=("nuScenes world-generation metrics", "future scene quality"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="ICLR 2026 Gaussian-centric 4D scene generation framework for autonomous driving.",
    ),
    ExternalVLASource(
        name="Genesis",
        organization="Xiaomi EV / HUST",
        upstream_url="https://github.com/xiaomi-research/genesis",
        clone_path="third_party/xiaomi-genesis",
        framework_name="GenesisWorldModelCompat",
        datasets=("nuScenes", "multimodal driving scene generation"),
        metric_gates=("nuScenes video/LiDAR generation metrics", "downstream perception utility"),
        source_status="mirrored_public_stub_repo",
        implementation_status="starvla_compat_framework_registered_from_project_contract",
        notes=(
            "NeurIPS 2025 multimodal driving scene generation project; current upstream release is "
            "README/assets only and tracks model, inference, and training code as pending."
        ),
    ),
    ExternalVLASource(
        name="DGGT",
        organization="Xiaomi EV / AIR Tsinghua / HKU / BAAI",
        upstream_url="https://github.com/xiaomi-research/dggt",
        clone_path="third_party/xiaomi-dggt",
        framework_name="DGGTCompat",
        datasets=("Waymo", "nuScenes", "Argoverse2"),
        metric_gates=("PSNR/SSIM/LPIPS reconstruction metrics", "cross-dataset transfer metrics"),
        source_status="mirrored_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "Pose-free feedforward 4D dynamic driving reconstruction with released training and inference "
            "code; StarVLA maps it to optional world targets plus canonical trajectory smokes."
        ),
    ),
    ExternalVLASource(
        name="DrivePI",
        organization="The University of Hong Kong / Yinwang Intelligent Technology / Tianjin University / HUST",
        upstream_url="https://github.com/happinesslz/DrivePI",
        clone_path="third_party/drivepi",
        framework_name="DrivePICompat",
        datasets=("nuScenes", "OpenOcc"),
        metric_gates=("nuScenes planning L2/collision", "OpenOcc occupancy and occupancy-flow metrics"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "CVPR 2026 spatial-aware 4D MLLM with released training/eval code for occupancy, "
            "occupancy flow, QA, and planning; license file is not present in the current checkout."
        ),
    ),
    ExternalVLASource(
        name="GenieDrive",
        organization="The University of Hong Kong / Huawei Noah's Ark Lab / HUST",
        upstream_url="https://github.com/Huster-YZY/GenieDrive",
        clone_path="third_party/geniedrive",
        framework_name="GenieDriveCompat",
        datasets=("nuScenes", "Occ3D-nuScenes"),
        metric_gates=("4D occupancy forecasting", "occupancy-guided video generation"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "CVPR 2026 physics-aware driving world model with released 4D occupancy forecasting, "
            "occupancy rasterization, video generation code, weights, and MIT license."
        ),
    ),
    ExternalVLASource(
        name="DeepSight",
        organization="Academic open-source",
        upstream_url="https://github.com/hotdogcheesewhite/DeepSight",
        clone_path="third_party/deepsight",
        framework_name="DeepSightCompat",
        datasets=("Bench2Drive",),
        metric_gates=("Bench2Drive planning",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="May 2026 VLA planning source tracked as a Bench2Drive-compatible StarVLA skeleton.",
    ),
    ExternalVLASource(
        name="GSDrive",
        organization="Academic open-source",
        upstream_url="https://github.com/ZionGo6/GSDrive",
        clone_path="third_party/gsdrive",
        framework_name="GSDriveCompat",
        datasets=("nuScenes",),
        metric_gates=("nuScenes planning", "3D Gaussian reward/probing metrics"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="CVPR 2026 planning policy improvement with 3D Gaussian splatting reward/probing.",
    ),
    ExternalVLASource(
        name="OneDrive",
        organization="Academic open-source",
        upstream_url="https://github.com/Z1zyw/OneDrive",
        clone_path="third_party/onedrive",
        framework_name="OneDriveCompat",
        datasets=("NAVSIM", "nuScenes"),
        metric_gates=("NAVSIM PDMS", "nuScenes L2/collision"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="April 2026 unified multi-paradigm driving VLA with public code.",
    ),
    ExternalVLASource(
        name="AutoDrive-P3",
        organization="Academic open-source",
        upstream_url="https://github.com/haha-yuki-haha/AutoDrive-P3",
        clone_path="third_party/autodrive-p3",
        framework_name="AutoDriveP3Compat",
        datasets=("nuScenes", "NAVSIM"),
        metric_gates=("nuScenes planning", "NAVSIM PDMS"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="March 2026 perception, prediction, and planning framework with public code.",
    ),
    ExternalVLASource(
        name="Drive My Way",
        organization="Academic open-source",
        upstream_url="https://github.com/tasl-lab/DMW",
        clone_path="third_party/drive-my-way",
        framework_name="DriveMyWayCompat",
        datasets=("Bench2Drive",),
        metric_gates=("Bench2Drive planning",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Bench2Drive planning source mapped through canonical route and language/action metadata.",
    ),
    ExternalVLASource(
        name="DynFlowDrive",
        organization="Academic open-source",
        upstream_url="https://github.com/xiaolul2/DynFlowDrive",
        clone_path="third_party/dynflowdrive",
        framework_name="DynFlowDriveCompat",
        datasets=("nuScenes", "NAVSIM"),
        metric_gates=("nuScenes planning", "NAVSIM PDMS"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="March 2026 dynamic flow driving planner with public training/eval code.",
    ),
    ExternalVLASource(
        name="MindDriver",
        organization="Academic open-source",
        upstream_url="https://github.com/hotdogcheesewhite/MindDriver",
        clone_path="third_party/minddriver",
        framework_name="MindDriverCompat",
        datasets=("nuScenes",),
        metric_gates=("nuScenes planning",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="February 2026 nuScenes planning VLM/VLA source with public code.",
    ),
    ExternalVLASource(
        name="MeanFuser",
        organization="Academic open-source",
        upstream_url="https://github.com/wjl2244/MeanFuser",
        clone_path="third_party/meanfuser",
        framework_name="MeanFuserCompat",
        datasets=("NAVSIM",),
        metric_gates=("NAVSIM PDMS/EPDMS",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="February 2026 NAVSIM fusion planner with public code.",
    ),
    ExternalVLASource(
        name="doScenes-VLM-Planning",
        organization="Mi3-Lab",
        upstream_url="https://github.com/Mi3-Lab/doScenes-VLM-Planning",
        clone_path="third_party/doscenes-vlm-planning",
        framework_name="DoScenesVLMPlanningCompat",
        datasets=("doScenes", "nuScenes"),
        metric_gates=("instruction-conditioned planning", "nuScenes open-loop"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Instruction-conditioned planning dataset/code over nuScenes-derived scenes.",
    ),
    ExternalVLASource(
        name="HERMES++",
        organization="HUST / Mach Drive / The University of Hong Kong",
        upstream_url="https://github.com/H-EmbodVis/HERMESV2",
        clone_path="third_party/hermesv2",
        framework_name="HermesV2Compat",
        datasets=("nuScenes", "driving world model benchmarks"),
        metric_gates=("3D scene understanding", "future geometry prediction"),
        source_status="mirrored_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Unified driving world model with public code and weights; cloned via archive mirror after git timeout.",
    ),
    ExternalVLASource(
        name="R3DPA",
        organization="Valeo.ai",
        upstream_url="https://github.com/valeoai/R3DPA",
        clone_path="third_party/r3dpa",
        framework_name="R3DPACompat",
        datasets=("KITTI-360",),
        metric_gates=("KITTI-360 LiDAR scene generation",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="ICRA 2026 LiDAR scene generation source tracked as a P2 WMA/pretraining row.",
    ),
    ExternalVLASource(
        name="SimScale",
        organization="OpenDriveLab / CASIA / HKU / Xiaomi EV",
        upstream_url="https://github.com/OpenDriveLab/SimScale",
        clone_path="third_party/simscale",
        framework_name="SimScalePlanner",
        datasets=("NAVSIM", "nuPlan", "OpenScene"),
        metric_gates=("NAVSIM v2 EPDMS", "sim-real co-training ablation"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "CVPR 2026 sim-real co-training framework with released NAVSIM code, data, models, and "
            "Apache-2.0 license; StarVLA maps it through the NAVSIM canonical trajectory contract."
        ),
    ),
    ExternalVLASource(
        name="RAD-2",
        organization="HUST / Horizon Robotics",
        upstream_url="https://github.com/hustvl/RAD",
        clone_path="third_party/rad",
        framework_name="RAD2Compat",
        datasets=("nuScenes", "3DGS RL environments", "ReconDreamer-RL"),
        metric_gates=("closed-loop reward", "advantage/planning metrics"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "RAD/RAD-2 reinforcement-learning source with public planning head, action-anchor, and "
            "advantage scripts; StarVLA keeps RL metrics separate from supervised trajectory smoke."
        ),
    ),
    ExternalVLASource(
        name="DVGT-2",
        organization="Academic open-source",
        upstream_url="https://github.com/wzzheng/DVGT",
        clone_path="third_party/dvgt",
        framework_name="DVGT2Compat",
        datasets=("NAVSIM", "nuScenes", "Waymo", "Argoverse 2", "KITTI"),
        metric_gates=("NAVSIM closed-loop", "nuScenes open-loop", "dense geometry metrics"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "DVGT-2 Vision-Geometry-Action code released in 2026 with training/eval surfaces; StarVLA maps "
            "its dense geometry context into optional world tokens plus trajectory actions."
        ),
    ),
    ExternalVLASource(
        name="Alpamayo 1",
        organization="NVIDIA",
        upstream_url="https://github.com/NVlabs/alpamayo",
        clone_path="third_party/alpamayo",
        framework_name="AlpamayoReasoningCompat",
        datasets=("PhysicalAI-Autonomous-Vehicles", "Alpamayo release samples"),
        metric_gates=("trajectory L2/ADE", "reasoning trace audit"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "Official reasoning-and-action AV VLA release with SFT/RL scripts; gated model/data access and "
            "non-commercial weights must stay outside public defaults."
        ),
    ),
    ExternalVLASource(
        name="LightVLA",
        organization="Li Auto AD",
        upstream_url="https://github.com/LiAutoAD/LightVLA",
        clone_path="third_party/lightvla",
        framework_name="LightVLACompat",
        datasets=("NAVSIM", "nuScenes", "LIBERO upstream reference"),
        metric_gates=("StarVLA trajectory smoke", "robot VLA success rate upstream"),
        source_status="cloned_public_repo",
        implementation_status="starvla_method_transfer_framework_registered",
        notes=(
            "Li Auto ICRA 2026 differentiable visual-token pruning VLA. Upstream is robot/LIBERO; StarVLA "
            "maps the pruning mechanism into driving camera-token reduction without claiming driving SOTA."
        ),
    ),
    ExternalVLASource(
        name="DIVE",
        organization="Li Auto AD / HIT Shenzhen / Tsinghua / Westlake / NUS",
        upstream_url="https://github.com/LiAutoAD/DIVE",
        clone_path="third_party/li-dive",
        framework_name=None,
        datasets=("nuScenes", "CODA corner-case scene generation"),
        metric_gates=("video generation quality", "corner-case scene generation challenge"),
        source_status="mirrored_public_project_page",
        implementation_status="project_page_pending_train_code",
        notes=(
            "DiT-based multiview autonomous-driving video generation project page. The public checkout is "
            "website/source evidence only, so it is tracked without a trainable StarVLA framework row."
        ),
    ),
    ExternalVLASource(
        name="StateTransformer-2",
        organization="Tsinghua MARS Lab / Li Auto AD",
        upstream_url="https://github.com/Tsinghua-MARS-Lab/StateTransformer",
        clone_path="third_party/statetransformer",
        framework_name="StateTransformerPlanner",
        datasets=("nuPlan", "Waymo", "Li Auto private upstream reference"),
        metric_gates=("nuPlan open-loop", "nuPlan closed-loop simulation", "InterPlan score"),
        source_status="mirrored_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "MoE autoregressive motion planner with NuPlan/Waymo preprocessing and simulation code. "
            "StarVLA maps it as a non-VLA but important SOTA planning baseline over canonical trajectories."
        ),
    ),
    ExternalVLASource(
        name="CoWVLA",
        organization="CVPR 2026 open-source",
        upstream_url="https://github.com/fx-hit/CoWVLA",
        clone_path="third_party/cowvla",
        framework_name="CoWVLACompat",
        datasets=("NAVSIM", "robot latent-motion reference"),
        metric_gates=("StarVLA trajectory smoke", "no driving SOTA metric until a driving recipe exists"),
        source_status="mirrored_public_repo",
        implementation_status="starvla_compat_framework_registered_source_boundary",
        notes=(
            "Chain-of-World latent-motion VLA with public code and weights. Upstream benchmarks are LIBERO "
            "and SimplerEnv rather than autonomous driving, so StarVLA maps only the latent world-motion "
            "idea into optional world tokens and keeps driving claims metric-blocked."
        ),
    ),
    ExternalVLASource(
        name="DriveVLM",
        organization="Li Auto AD",
        upstream_url="https://github.com/LiAutoAD/DriveVLM",
        clone_path="third_party/li-drivevlm",
        framework_name="LiDriveVLMCompat",
        datasets=("nuScenes", "SUP-AD", "Waymo"),
        metric_gates=("nuScenes open-loop", "DriveVLM task metrics"),
        source_status="cloned_project_page_repo",
        implementation_status="starvla_compat_framework_registered_from_project_contract",
        notes="Project-page/PDF repository for Li Auto DriveVLM; no faithful train script is present in the checkout.",
    ),
    ExternalVLASource(
        name="ReconDreamer",
        organization="Li Auto AD",
        upstream_url="https://github.com/LiAutoAD/ReconDreamer",
        clone_path="third_party/li-recondreamer",
        framework_name="LiReconDreamerCompat",
        datasets=("Waymo",),
        metric_gates=("Waymo novel-trajectory rendering metrics",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Driving reconstruction/world-model reference for closed-loop simulation and novel maneuvers.",
    ),
    ExternalVLASource(
        name="DriveDreamer4D",
        organization="Li Auto AD",
        upstream_url="https://github.com/LiAutoAD/DriveDreamer4D",
        clone_path="third_party/li-drivedreamer4d",
        framework_name="LiDriveDreamer4DCompat",
        datasets=("Waymo",),
        metric_gates=("Waymo 4D reconstruction/rendering metrics",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="4D driving world model and synthetic-data reference for closed-loop simulation.",
    ),
    ExternalVLASource(
        name="DriveDreamer-Policy",
        organization="Li Auto / academic open-source",
        upstream_url="https://github.com/youngzhou1999/DriveDreamer-Policy",
        clone_path="third_party/drivedreamer-policy",
        framework_name=None,
        datasets=("NAVSIM", "world-model policy generation"),
        metric_gates=("NAVSIM PDMS/EPDMS",),
        source_status="cloned_public_stub_repo",
        implementation_status="paper_stub_pending_code",
        notes=(
            "Public repo currently contains README/assets only; keep it cloned as source evidence and "
            "do not add trainability claims until executable code is released."
        ),
    ),
    ExternalVLASource(
        name="GaussianAD",
        organization="Li Auto AD",
        upstream_url="https://github.com/LiAutoAD/GaussianAD",
        clone_path="third_party/li-gaussianad",
        framework_name="LiGaussianADCompat",
        datasets=("nuScenes", "3D Gaussian driving features"),
        metric_gates=("open-loop planning", "Gaussian scene representation quality"),
        source_status="cloned_public_stub_repo",
        implementation_status="starvla_compat_framework_registered_from_paper_contract",
        notes="Current checkout is a public stub that says code will be released after company verification.",
    ),
    ExternalVLASource(
        name="GeoDrive",
        organization="Li Auto AD / Peking University / UC Berkeley",
        upstream_url="https://github.com/LiAutoAD/GeoDrive",
        clone_path="third_party/li-geodrive",
        framework_name="LiGeoDriveCompat",
        datasets=("Waymo", "trajectory-conditioned world-model data"),
        metric_gates=("3D spatial-awareness metrics", "action controllability"),
        source_status="cloned_public_stub_repo",
        implementation_status="starvla_compat_framework_registered_from_paper_contract",
        notes="Project repo currently exposes paper/README and tracks inference/checkpoint release as pending.",
    ),
    ExternalVLASource(
        name="EvoDriveVLA",
        organization="Peking University / XPENG",
        upstream_url="https://github.com/hey-cjj/EvoDriveVLA",
        clone_path="third_party/evolvedrivevla",
        framework_name="EvoDriveVLACompat",
        datasets=("nuScenes",),
        metric_gates=("nuScenes open-loop trajectory evaluation",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="XPENG-affiliated collaborative perception-planning distillation VLA.",
    ),
    ExternalVLASource(
        name="AutoDrive-R2",
        organization="AMAP-ML / Alibaba / XJTU",
        upstream_url="https://github.com/AMAP-ML/AutoDrive-R2",
        clone_path="third_party/autodrive-r2",
        framework_name="AutoDriveR2Compat",
        datasets=("nuScenes", "Waymo"),
        metric_gates=("nuScenes open-loop", "Waymo waypoint evaluation", "reasoning/self-reflection audit"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="ICLR 2026 reasoning and self-reflection VLA for trajectory prediction with SFT and GRPO scripts.",
    ),
    ExternalVLASource(
        name="FSDrive",
        organization="XJTU / AMAP / Alibaba DAMO",
        upstream_url="https://github.com/MIV-XJTU/FSDrive",
        clone_path="third_party/fsdrive",
        framework_name="FSDriveCompat",
        datasets=("nuScenes",),
        metric_gates=("nuScenes L2", "collision rate", "spatio-temporal CoT visualization"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="FutureSightDrive spatio-temporal CoT VLA with released nuScenes training/evaluation scripts.",
    ),
    ExternalVLASource(
        name="KnowVal",
        organization="Peking University VDIG",
        upstream_url="https://github.com/VDIGPKU/KnowVal",
        clone_path="third_party/knowval",
        framework_name="KnowValCompat",
        datasets=("traffic-law knowledge graph", "candidate driving trajectories"),
        metric_gates=("knowledge retrieval", "value-model trajectory scoring"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "Knowledge-augmented value-guided driving system; StarVLA maps it as a value/retrieval planner "
            "component rather than a direct trajectory SOTA claim."
        ),
    ),
    ExternalVLASource(
        name="Senna",
        organization="HUST / Horizon Robotics",
        upstream_url="https://github.com/hustvl/Senna",
        clone_path="third_party/senna",
        framework_name="SennaCompat",
        datasets=("nuScenes", "Senna-VLM driving QA"),
        metric_gates=("nuScenes planning", "meta-action planning accuracy"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Large VLM plus end-to-end planning reference with released training/evaluation scripts.",
    ),
    ExternalVLASource(
        name="WiseAD",
        organization="Nanyang Technological University / Zhejiang University",
        upstream_url="https://github.com/wyddmw/WiseAD",
        clone_path="third_party/wisead",
        framework_name="WiseADCompat",
        datasets=("Carla", "LingoQA", "DRAMA"),
        metric_gates=("LingoQA Lingo-Judge", "Carla closed-loop pending"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Knowledge-augmented VLM for driving QA and target-waypoint trajectory planning.",
    ),
    ExternalVLASource(
        name="Drive-JEPA",
        organization="academic open-source",
        upstream_url="https://github.com/linhanwang/Drive-JEPA",
        clone_path="third_party/drive-jepa",
        framework_name="DriveJEPAPlanner",
        datasets=("NAVSIM/OpenScene", "Bench2Drive planned"),
        metric_gates=("NAVSIM PDMS/EPDMS", "Bench2Drive pending"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Video JEPA plus multimodal trajectory distillation planner with released NAVSIM code/checkpoints.",
    ),
    ExternalVLASource(
        name="OpenDriveVLA",
        organization="DriveVLA",
        upstream_url="https://github.com/DriveVLA/OpenDriveVLA",
        clone_path="third_party/opendrivevla",
        framework_name="OpenDriveVLACompat",
        datasets=("nuScenes",),
        metric_gates=("nuScenes open-loop",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Inference/checkpoint code is public; training script release remains upstream pending.",
    ),
    ExternalVLASource(
        name="AutoVLA",
        organization="UCLA Mobility Lab",
        upstream_url="https://github.com/ucla-mobility/AutoVLA",
        clone_path="third_party/autovla",
        framework_name="AutoVLACompat",
        datasets=("nuPlan/NAVSIM", "Waymo E2E", "nuScenes", "CARLA"),
        metric_gates=("NAVSIM PDMS", "Waymo RFS", "nuScenes open-loop", "CARLA closed-loop"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Adaptive reasoning and GRPO fine-tuning must stay behind supervised smoke gates.",
    ),
    ExternalVLASource(
        name="LaST-VLA",
        organization="Academic open-source",
        upstream_url="https://github.com/luo-yc17/LaST-VLA",
        clone_path="third_party/last-vla",
        framework_name="LaSTVLACompat",
        datasets=("NAVSIM",),
        metric_gates=("NAVSIM PDMS/EPDMS",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Current upstream README says training/inference/checkpoint release remains pending.",
    ),
    ExternalVLASource(
        name="UniWorldVLA",
        organization="Logos Robotics Group / Li Auto-associated",
        upstream_url="https://github.com/LogosRoboticsGroup/UniWorldVLA",
        clone_path="third_party/uniworldvla",
        framework_name="UniWorldVLACompat",
        datasets=("NAVSIM", "nuPlan", "nuScenes"),
        metric_gates=("NAVSIM PDMS/EPDMS", "world-model generation metrics"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "Interleaved world modeling VLA with public NAVSIM training/eval surfaces; StarVLA maps its "
            "world/action tokens into optional canonical world labels plus trajectory actions."
        ),
    ),
    ExternalVLASource(
        name="DriveWorld-VLA",
        organization="Academic open-source",
        upstream_url="https://github.com/liulin815/DriveWorld-VLA",
        clone_path="third_party/driveworld-vla",
        framework_name="DriveWorldVLACompat",
        datasets=("NAVSIM", "nuScenes"),
        metric_gates=("NAVSIM PDMS",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="World-token planner with NAVSIM training/evaluation scripts.",
    ),
    ExternalVLASource(
        name="CoWorld-VLA",
        organization="AFARI Research / UESTC",
        upstream_url="https://github.com/AFARI-Research/CoWorld-VLA",
        clone_path="third_party/coworld-vla",
        framework_name="CoWorldVLACompat",
        datasets=("NAVSIM",),
        metric_gates=("NAVSIM PDM score",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Inference and NAVSIM PDM evaluation are public; training code remains upstream pending.",
    ),
    ExternalVLASource(
        name="Impromptu-VLA",
        organization="Academic open-source",
        upstream_url="https://github.com/ahydchh/Impromptu-VLA",
        clone_path="third_party/impromptu-vla",
        framework_name="ImpromptuVLACompat",
        datasets=("nuScenes", "NAVSIM", "Waymo", "Mapillary SLS"),
        metric_gates=("nuScenes open-loop",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Open weights and open data for driving VLA; StarVLA starts from nuScenes canonical smoke.",
    ),
    ExternalVLASource(
        name="ChainFlow-VLA",
        organization="AFARI Research",
        upstream_url="https://github.com/AFARI-Research/ChainFlow-VLA",
        clone_path="third_party/chainflow-vla",
        framework_name="ChainFlowVLACompat",
        datasets=("nuScenes", "DriveLM-nuScenes", "DriveCoT"),
        metric_gates=("nuScenes open-loop", "DriveLM-nuScenes reasoning/VQA"),
        source_status="cloned_public_stub_repo",
        implementation_status="starvla_compat_framework_registered_from_paper_contract",
        notes="Latest world-grounded CoT driving VLA source; current upstream checkout is a public release stub.",
    ),
    ExternalVLASource(
        name="DriveMoE",
        organization="Shanghai Jiao Tong University Thinklab",
        upstream_url="https://github.com/Thinklab-SJTU/DriveMoE",
        clone_path="third_party/drivemoe",
        framework_name="DriveMoECompat",
        datasets=("Bench2Drive",),
        metric_gates=("Bench2Drive open-loop", "Bench2Drive closed-loop"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="CVPR 2026 Drive-pi0 and mixture-of-experts VLA with Bench2Drive training/eval scripts.",
    ),
    ExternalVLASource(
        name="WAM-Flow",
        organization="Fudan University Generative Vision",
        upstream_url="https://github.com/fudan-generative-vision/WAM-Flow",
        clone_path="third_party/wam-flow",
        framework_name="WAMFlowPlanner",
        datasets=("NAVSIM",),
        metric_gates=("NAVSIM PDMS/EPDMS",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="CVPR 2026 world-awareness action model using discrete flow matching for NAVSIM planning.",
    ),
    ExternalVLASource(
        name="WAM-Diff",
        organization="Fudan University Generative Vision",
        upstream_url="https://github.com/fudan-generative-vision/WAM-Diff",
        clone_path="third_party/wam-diff",
        framework_name="WAMDiffPlanner",
        datasets=("NAVSIM",),
        metric_gates=("NAVSIM PDMS/EPDMS",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "Masked diffusion VLA framework with MoE and online RL; NAVSIM eval code is still partially "
            "pending upstream."
        ),
    ),
    ExternalVLASource(
        name="CoReVLA",
        organization="Academic open-source",
        upstream_url="https://github.com/FanGShiYuu/CoReVLA",
        clone_path="third_party/corevla",
        framework_name="CoReVLACompat",
        datasets=("Bench2Drive", "CAVE takeover data", "LingoQA"),
        metric_gates=("Bench2Drive closed-loop", "DPO preference/refinement metrics"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Collect-and-refine long-tail driving VLA with Bench2Drive/CARLA closed-loop evaluation instructions.",
    ),
    ExternalVLASource(
        name="SimLingo",
        organization="Academic open-source",
        upstream_url="https://github.com/RenzKa/simlingo",
        clone_path="third_party/simlingo",
        framework_name="SimLingoCompat",
        datasets=("Bench2Drive", "CARLA"),
        metric_gates=("Bench2Drive closed-loop", "CARLA leaderboard"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "Language-action alignment driving agent with public training/eval code; StarVLA maps route, "
            "language, and action outputs onto the canonical Bench2Drive trajectory contract."
        ),
    ),
    ExternalVLASource(
        name="ColaVLA",
        organization="Academic open-source",
        upstream_url="https://github.com/pqh22/ColaVLA",
        clone_path="third_party/colavla",
        framework_name="ColaVLACompat",
        datasets=("nuScenes",),
        metric_gates=("nuScenes open-loop", "nuScenes closed-loop"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="CVPR 2026 cognitive latent reasoning VLA with released training/evaluation scripts.",
    ),
    ExternalVLASource(
        name="OpenREAD",
        organization="Academic open-source",
        upstream_url="https://github.com/wyddmw/OpenREAD",
        clone_path="third_party/openread",
        framework_name="OpenREADCompat",
        datasets=("nuScenes", "LingoQA", "OpenREAD"),
        metric_gates=("nuScenes STP-3/UniAD trajectory metrics", "Lingo-Judge reasoning metrics"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "Open-ended reasoning for E2E driving with public inference/eval assets; training code remains "
            "upstream pending."
        ),
    ),
    ExternalVLASource(
        name="AlphaDrive",
        organization="HUST-VL",
        upstream_url="https://github.com/hustvl/AlphaDrive",
        clone_path="third_party/alphadrive",
        framework_name="AlphaDriveCompat",
        datasets=("DriveBench", "planning reasoning data"),
        metric_gates=("meta-action planning accuracy", "reasoning evaluation"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="GRPO planning-reasoning VLM/VLA reference with public training and evaluation scripts.",
    ),
    ExternalVLASource(
        name="ReflectDrive",
        organization="Academic open-source",
        upstream_url="https://github.com/pixeli99/ReflectDrive",
        clone_path="third_party/reflectdrive",
        framework_name="ReflectDriveCompat",
        datasets=("NAVSIM",),
        metric_gates=("NAVSIM PDMS/EPDMS",),
        source_status="cloned_public_stub_repo",
        implementation_status="starvla_compat_framework_registered_from_paper_contract",
        notes="Reflective discrete diffusion VLA repo currently tracks code/training release as pending.",
    ),
    ExternalVLASource(
        name="DriveVLA-W0",
        organization="BAAI/BraveGroup ecosystem",
        upstream_url="https://github.com/BraveGroup/DriveVLA-W0",
        clone_path="third_party/drivevla-w0",
        framework_name="DriveVLAW0Compat",
        datasets=("NAVSIM", "nuPlan"),
        metric_gates=("NAVSIM PDMS",),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="World-model pretraining plus flow-matching action expert.",
    ),
    ExternalVLASource(
        name="VGGDrive",
        organization="Academic open-source",
        upstream_url="https://github.com/WJ-CV/VGGDrive",
        clone_path="third_party/vggdrive",
        framework_name="VGGDriveCompat",
        datasets=("NAVSIM", "nuScenes", "DriveLM", "OmniDrive"),
        metric_gates=("NAVSIM PDMS", "nuScenes open-loop"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Cross-view geometric grounding for driving VLA.",
    ),
    ExternalVLASource(
        name="ExploreVLA",
        organization="Academic open-source",
        upstream_url="https://github.com/zihaosheng/ExploreVLA",
        clone_path="third_party/explorevla",
        framework_name="ExploreVLACompat",
        datasets=("NAVSIM",),
        metric_gates=("NAVSIM PDMS", "exploration reward/uncertainty audit"),
        source_status="cloned_public_stub_repo",
        implementation_status="starvla_compat_framework_registered_from_paper_contract",
        notes="NAVSIM world-model exploration project; current checkout says full code release is coming soon.",
    ),
    ExternalVLASource(
        name="World4Drive",
        organization="Academic open-source",
        upstream_url="https://github.com/ucaszyp/World4Drive",
        clone_path="third_party/world4drive",
        framework_name="World4DriveCompat",
        datasets=("nuScenes",),
        metric_gates=("nuScenes planning", "latent world-model ablation"),
        source_status="cloned_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Intention-aware physical latent world-model E2E driving stack with nuScenes training/eval scripts.",
    ),
    ExternalVLASource(
        name="UniVLA",
        organization="BAAI/Academic open-source",
        upstream_url="https://github.com/baaivision/UniVLA",
        clone_path="third_party/univla",
        framework_name=None,
        datasets=("robotics", "autonomous driving via DriveVLA-W0"),
        metric_gates=("DriveVLA-W0 NAVSIM PDMS",),
        source_status="cloned_public_repo",
        implementation_status="foundation_reference_only",
        notes="General VLA foundation repo; autonomous-driving path is tracked through DriveVLA-W0.",
    ),
    ExternalVLASource(
        name="OpenTau",
        organization="TensorAuto",
        upstream_url="https://github.com/TensorAuto/OpenTau",
        clone_path="third_party/opentau",
        framework_name=None,
        datasets=("autonomous driving", "robotics", "LeRobot-compatible datasets"),
        metric_gates=("training reproducibility", "OpenTau diagnostics"),
        source_status="cloned_public_repo",
        implementation_status="foundation_toolchain_reference_only",
        notes=(
            "Open-source VLA training toolchain that explicitly targets physical AI including autonomous "
            "driving; it is tracked as infrastructure reference, not a driving algorithm SOTA candidate."
        ),
    ),
    ExternalVLASource(
        name="DriveFine",
        organization="HUST / Xiaomi EV / AIR Tsinghua",
        upstream_url="https://github.com/MSunDYY/DriveFine",
        clone_path="third_party/drivefine",
        framework_name=None,
        datasets=("NAVSIM", "NavHard"),
        metric_gates=("NAVSIM PDMS/EPDMS", "NavHard robustness"),
        source_status="cloned_public_stub_repo",
        implementation_status="paper_stub_pending_code",
        notes=(
            "Refining-augmented masked diffusion VLA project repo is public but currently contains only "
            "README/images; keep it cloned and pending until training/eval code is released."
        ),
    ),
    ExternalVLASource(
        name="SAMoE-VLA",
        organization="University open-source",
        upstream_url="https://github.com/ZihanYou/SAMoE-VLA",
        clone_path="third_party/samoe-vla",
        framework_name="SAMoEVLACompat",
        datasets=("nuScenes", "LangAuto"),
        metric_gates=("nuScenes open-loop", "LangAuto planning/reasoning"),
        source_status="mirrored_public_stub_repo",
        implementation_status="starvla_compat_framework_registered_from_project_contract",
        notes=(
            "Scene-adaptive MoE driving VLA project repo currently exposes README/assets only; "
            "StarVLA tracks the router/action contract without faithful trainability claims."
        ),
    ),
    ExternalVLASource(
        name="StyleVLA",
        organization="Academic open-source",
        upstream_url="https://github.com/anonymous-paper-2026/StyleVLA",
        clone_path="third_party/stylevla",
        framework_name="StyleVLACompat",
        datasets=("Bench2Drive", "CommonRoad-style driving style demos"),
        metric_gates=("Bench2Drive closed-loop", "kinematic/style feasibility"),
        source_status="filtered_public_project_page_mirror",
        implementation_status="starvla_compat_framework_registered_from_project_contract",
        notes=(
            "Project-page repository is dominated by large demo media and exposes no training code; "
            "local mirror keeps README/page sources and records upstream revision."
        ),
    ),
    ExternalVLASource(
        name="SparseOccVLA",
        organization="HUST / academic open-source",
        upstream_url="https://github.com/MSunDYY/SparseOccVLA",
        clone_path="third_party/sparseoccvla",
        framework_name="SparseOccVLACompat",
        datasets=("nuScenes", "4D occupancy planning"),
        metric_gates=("nuScenes planning", "occupancy/world-model metrics"),
        source_status="mirrored_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Sparse-query occupancy VLA for unified 4D scene understanding and planning.",
    ),
    ExternalVLASource(
        name="ResWorld",
        organization="Academic open-source",
        upstream_url="https://github.com/mengtan00/ResWorld",
        clone_path="third_party/resworld",
        framework_name="ResWorldCompat",
        datasets=("nuScenes", "NAVSIM"),
        metric_gates=("nuScenes planning", "NAVSIM PDMS/EPDMS"),
        source_status="mirrored_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes=(
            "Temporal residual world-model planner; mapped to optional canonical world tokens plus "
            "trajectory actions."
        ),
    ),
    ExternalVLASource(
        name="VectorWorld",
        organization="Academic open-source",
        upstream_url="https://github.com/jiangchaokang/VectorWorld",
        clone_path="third_party/vectorworld",
        framework_name="VectorWorldCompat",
        datasets=("vector-graph driving world data", "NAVSIM transfer"),
        metric_gates=("closed-loop vector rollout", "NAVSIM transfer smoke"),
        source_status="mirrored_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Streaming vector-graph world model for autonomous-driving rollout and planning research.",
    ),
    ExternalVLASource(
        name="WorldDrive",
        organization="Academic open-source",
        upstream_url="https://github.com/TabGuigui/WorldDrive",
        clone_path="third_party/worlddrive",
        framework_name="WorldDriveCompat",
        datasets=("nuScenes", "NAVSIM"),
        metric_gates=("nuScenes planning", "NAVSIM PDMS/EPDMS"),
        source_status="mirrored_public_repo",
        implementation_status="starvla_compat_framework_registered",
        notes="Unifies scene generation and planning via a trajectory-aware driving world model.",
    ),
    ExternalVLASource(
        name="SNG-VLA",
        organization="Fudan MAGIC Lab / academic open-source",
        upstream_url="https://github.com/Zhihua-Hua/SNG-VLA",
        clone_path="third_party/sng-vla",
        framework_name="SNGVLACompat",
        datasets=("NAVSIM", "navigation-guidance driving data"),
        metric_gates=("NAVSIM PDMS/EPDMS", "navigation guidance accuracy"),
        source_status="mirrored_public_stub_repo",
        implementation_status="starvla_compat_framework_registered_from_project_contract",
        notes="Sequential Navigation Guidance VLA repo currently exposes README/assets and license only.",
    ),
    ExternalVLASource(
        name="ELF-VLA",
        organization="Academic open-source",
        upstream_url="https://github.com/luo-yc17/ELF-VLA",
        clone_path="third_party/elf-vla",
        framework_name="ELFVLACompat",
        datasets=("NAVSIM", "failure feedback driving data"),
        metric_gates=("NAVSIM PDMS/EPDMS", "failure feedback ablation"),
        source_status="mirrored_public_stub_repo",
        implementation_status="starvla_compat_framework_registered_from_project_contract",
        notes="Explicit-learning-from-failures VLA repo is public but currently contains only README/assets.",
    ),
    ExternalVLASource(
        name="VECTOR-Drive",
        organization="InfiniDrive / academic open-source",
        upstream_url="https://github.com/InfiniDrive/VECTOR-Drive",
        clone_path="third_party/vector-drive",
        framework_name="VECTORDriveCompat",
        datasets=("Bench2Drive", "VLA trajectory planning"),
        metric_gates=("Bench2Drive driving score", "flow-action decoding"),
        source_status="mirrored_public_stub_repo",
        implementation_status="starvla_compat_framework_registered_from_project_contract",
        notes=(
            "Tightly coupled VLA project repo is public with docs/assets; keep as contract skeleton until "
            "training and evaluation code are released."
        ),
    ),
)


PENDING_VLA_SOURCES: tuple[ExternalVLASource, ...] = (
    ExternalVLASource(
        name="VLA-World",
        organization="Huawei-associated public project page",
        upstream_url="https://vlaworld.github.io/",
        clone_path=None,
        framework_name="VLAWorldCompat",
        datasets=("Bench2Drive", "world-model driving benchmarks"),
        metric_gates=("Bench2Drive closed-loop", "world prediction"),
        source_status="project_page_no_public_git_repo_found",
        implementation_status="starvla_compat_framework_registered_from_paper_contract",
        notes="Project page exposes no resolvable GitHub URL at audit time; keep as pending, not cloned.",
    ),
    ExternalVLASource(
        name="XPENG VLA 2.0 / X-World",
        organization="XPENG",
        upstream_url="https://www.xpeng.com/",
        clone_path=None,
        framework_name=None,
        datasets=("not disclosed",),
        metric_gates=("not disclosed",),
        source_status="technical_report_or_news_no_public_git_repo_found",
        implementation_status="pending_public_code",
        notes="Do not clone or claim reproduction until XPENG publishes a public repository.",
    ),
    ExternalVLASource(
        name="UniDrive-WM",
        organization="Bosch/academic project page",
        upstream_url="https://unidrive-wm.github.io/UniDrive-WM/",
        clone_path=None,
        framework_name=None,
        datasets=("NAVSIM",),
        metric_gates=("NAVSIM PDMS",),
        source_status="project_page_no_public_git_repo_found",
        implementation_status="pending_public_code",
        notes="Project page did not expose a GitHub URL during the source audit.",
    ),
    ExternalVLASource(
        name="DiffVLA",
        organization="Academic project page",
        upstream_url="https://diffvla.github.io/",
        clone_path=None,
        framework_name=None,
        datasets=("not confirmed",),
        metric_gates=("not confirmed",),
        source_status="project_page_no_public_git_repo_found",
        implementation_status="pending_public_code",
        notes="No public GitHub URL was found during the source audit.",
    ),
    ExternalVLASource(
        name="CriticVLA",
        organization="Academic project/report",
        upstream_url="https://github.com/Thinklab-SJTU/Awesome-LLM4AD",
        clone_path=None,
        framework_name=None,
        datasets=("Bench2Drive",),
        metric_gates=("Bench2Drive closed-loop",),
        source_status="paper_or_project_page_no_public_git_repo_found",
        implementation_status="pending_public_code",
        notes="Tracked from the latest public-source sweep; no resolvable GitHub repository found.",
    ),
    ExternalVLASource(
        name="ProDrive",
        organization="Academic project/report",
        upstream_url="https://arxiv.org/abs/2604.25329",
        clone_path=None,
        framework_name=None,
        datasets=("NAVSIM",),
        metric_gates=("NAVSIM PDMS/EPDMS",),
        source_status="paper_or_project_page_no_public_git_repo_found",
        implementation_status="pending_public_code",
        notes="World-model proactive planning paper tracked as pending until public code exists.",
    ),
    ExternalVLASource(
        name="SGDrive",
        organization="Academic project/report",
        upstream_url="https://arxiv.org/abs/2601.05640",
        clone_path=None,
        framework_name=None,
        datasets=("NAVSIM",),
        metric_gates=("NAVSIM PDMS/EPDMS",),
        source_status="paper_or_project_page_no_public_git_repo_found",
        implementation_status="pending_public_code",
        notes="Scene-to-goal hierarchical VLM planning method has no public Git repository in this sweep.",
    ),
    ExternalVLASource(
        name="LatentVLA",
        organization="Academic project/report",
        upstream_url="https://arxiv.org/abs/2601.05611",
        clone_path=None,
        framework_name="LatentVLACompat",
        datasets=("NAVSIM", "nuScenes"),
        metric_gates=("NAVSIM PDMS", "nuScenes open-loop"),
        source_status="paper_or_project_page_no_public_git_repo_found",
        implementation_status="starvla_compat_framework_registered_from_paper_contract",
        notes="StarVLA keeps a paper-contract skeleton, but no public upstream Git repository was found.",
    ),
    ExternalVLASource(
        name="DriveVLM-RL",
        organization="University of Wisconsin-Madison / Purdue University",
        upstream_url="https://zilin-huang.github.io/DriveVLM-RL-website/",
        clone_path=None,
        framework_name=None,
        datasets=("CARLA",),
        metric_gates=("CARLA closed-loop",),
        source_status="project_page_no_public_git_repo_found",
        implementation_status="pending_public_code",
        notes="Project page exists, but its code link resolves to the same page rather than GitHub.",
    ),
    ExternalVLASource(
        name="Sim2Real-AD",
        organization="University of Wisconsin-Madison / Purdue University",
        upstream_url="https://zilin-huang.github.io/Sim2Real-AD-website/",
        clone_path=None,
        framework_name=None,
        datasets=("CARLA", "real-vehicle deployment"),
        metric_gates=("CARLA closed-loop", "sim-to-real deployment audit"),
        source_status="project_page_no_public_git_repo_found",
        implementation_status="pending_public_code",
        notes="Project page exists but no public GitHub repository was found in this sweep.",
    ),
    ExternalVLASource(
        name="UniDWM",
        organization="Academic project/report",
        upstream_url="https://github.com/Say2L/UniDWM",
        clone_path=None,
        framework_name=None,
        datasets=("driving world model benchmarks",),
        metric_gates=("generation", "planning"),
        source_status="github_url_404_no_public_git_repo_found",
        implementation_status="pending_public_code",
        notes="The listed GitHub URL returned 404 during clone/API checks; keep pending until a public repo resolves.",
    ),
    ExternalVLASource(
        name="GEM",
        organization="Academic project/report",
        upstream_url="https://github.com/wuyang98/GEM",
        clone_path=None,
        framework_name=None,
        datasets=("LiDAR world model benchmarks",),
        metric_gates=("LiDAR world generation",),
        source_status="public_readme_no_open_code",
        implementation_status="pending_public_code",
        notes="Public README states the code will not be open-sourced in the short term, so it is not cloned as code.",
    ),
)


def all_vla_sources() -> tuple[ExternalVLASource, ...]:
    return (*OPEN_SOURCE_VLA_SOURCES, *PENDING_VLA_SOURCES)


def framework_source_names(sources: Iterable[ExternalVLASource] = OPEN_SOURCE_VLA_SOURCES) -> tuple[str, ...]:
    return tuple(source.framework_name for source in sources if source.framework_name)


def clone_paths(sources: Iterable[ExternalVLASource] = OPEN_SOURCE_VLA_SOURCES) -> tuple[Path, ...]:
    return tuple(Path(source.clone_path) for source in sources if source.clone_path)


def markdown_table(sources: Iterable[ExternalVLASource] = all_vla_sources()) -> str:
    rows = [
        "| Source | Organization | Status | StarVLA Framework | Datasets | Metric Gates | Upstream | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for source in sources:
        framework = f"`{source.framework_name}`" if source.framework_name else "not registered"
        rows.append(
            "| "
            f"{source.name} | "
            f"{source.organization} | "
            f"`{source.source_status}` / `{source.implementation_status}` | "
            f"{framework} | "
            f"{'<br>'.join(source.datasets)} | "
            f"{'<br>'.join(source.metric_gates)} | "
            f"{source.upstream_url} | "
            f"{source.notes} |"
        )
    return "\n".join(rows)
