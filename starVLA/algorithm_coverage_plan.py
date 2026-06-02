"""Coverage audit for current autonomous-driving VLA/WMA algorithm families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class AlgorithmCoverageEntry:
    algorithm: str
    family: str
    first_public_date: str
    primary_reference: str
    coverage_status: str
    starvla_target: str
    implementation_gate: tuple[str, ...]
    review_decision: str


ALGORITHM_COVERAGE_PLAN: tuple[AlgorithmCoverageEntry, ...] = (
    AlgorithmCoverageEntry(
        algorithm="OpenDriveVLA",
        family="direct VLA with 2D/3D visual alignment and trajectory action generation",
        first_public_date="2025-03",
        primary_reference="https://arxiv.org/abs/2503.23463",
        coverage_status="planned first-class compatibility wrapper",
        starvla_target="OpenDriveVLACompat over DrivingSceneEncoder plus trajectory head",
        implementation_gate=(
            "map 2D/3D structured visual tokens into the canonical scene context",
            "train on nuScenes manifest with finite loss",
            "run nuScenes open-loop ADE/FDE debug before any reproduction claim",
        ),
        review_decision="Approve whether OpenDriveVLA becomes first-class before AutoVLA.",
    ),
    AlgorithmCoverageEntry(
        algorithm="AutoVLA",
        family="adaptive reasoning VLA with reinforcement fine-tuning",
        first_public_date="2025-06",
        primary_reference="https://github.com/ucla-mobility/AutoVLA",
        coverage_status="planned first-class or backlog decision",
        starvla_target="AutoVLACompat using reasoning tokens plus optional RL fine-tuning hooks",
        implementation_gate=(
            "map fast/slow reasoning outputs into canonical trajectory action targets",
            "define an offline RL reward/eval contract before GRPO-style fine-tuning",
            "prove supervised finite-loss smoke before RL claims",
        ),
        review_decision="Approve first-class scope now or keep as compatibility backlog.",
    ),
    AlgorithmCoverageEntry(
        algorithm="UniDriveVLA",
        family="unified understanding, perception, and action planning",
        first_public_date="2026-04",
        primary_reference="https://github.com/xiaomi-research/unidrivevla",
        coverage_status="implemented compatibility skeleton",
        starvla_target="UniDriveVLACompat",
        implementation_gate=(
            "document released checkpoint/config conversion",
            "train on Bench2Drive canonical route windows with finite loss",
            "run Bench2Drive closed-loop bridge before score claims",
        ),
        review_decision="Keep as P1 first-class because code, weights, and eval scripts are public.",
    ),
    AlgorithmCoverageEntry(
        algorithm="LaST-VLA",
        family="latent spatio-temporal chain-of-thought VLA",
        first_public_date="2026-03",
        primary_reference="https://github.com/luo-yc17/LaST-VLA",
        coverage_status="implemented compatibility skeleton",
        starvla_target="LaSTVLACompat",
        implementation_gate=(
            "map latent spatio-temporal CoT targets into world/reasoning tokens",
            "add ablation config for latent token count",
            "run NAVSIM metric gate before reasoning-performance claims",
        ),
        review_decision="Keep as first-class latent reasoning family.",
    ),
    AlgorithmCoverageEntry(
        algorithm="ChainFlow-VLA",
        family="world-grounded chain-of-thought driving VLA",
        first_public_date="2026-05",
        primary_reference="https://github.com/AFARI-Research/ChainFlow-VLA",
        coverage_status="implemented compatibility skeleton from public stub repo",
        starvla_target="ChainFlowVLACompat with world and reasoning tokens",
        implementation_gate=(
            "track upstream source release separately from the current public README stub",
            "map DriveCoT or world-grounded reasoning fields into canonical language/world metadata",
            "run nuScenes open-loop and reasoning/VQA gates before any reproduction claim",
        ),
        review_decision="Keep as latest-tracked P1 reasoning VLA; no faithful claim until upstream code is released.",
    ),
    AlgorithmCoverageEntry(
        algorithm="DriveWorld-VLA / CoWorld-VLA / VLA-World",
        family="VLA/WMA world-token and latent-world planning",
        first_public_date="2026-02 to 2026-05",
        primary_reference="https://arxiv.org/abs/2605.10426",
        coverage_status="implemented compatibility skeletons",
        starvla_target="DriveWorldVLACompat, CoWorldVLACompat, VLAWorldCompat",
        implementation_gate=(
            "map future BEV, occupancy, agent futures, or expert world tokens into world labels",
            "train at least one WMA variant on a real canonical manifest",
            "run NAVSIM or Waymo official metric/export gate before performance claims",
        ),
        review_decision="Keep as first-class WMA family; decide which world labels are P1.",
    ),
    AlgorithmCoverageEntry(
        algorithm="UniWorldVLA",
        family="interleaved world modeling VLA for planning and generation",
        first_public_date="2026-04",
        primary_reference="https://github.com/LogosRoboticsGroup/UniWorldVLA",
        coverage_status="implemented compatibility skeleton after public clone audit",
        starvla_target="UniWorldVLACompat with latent/world tokens and NAVSIM trajectory head",
        implementation_gate=(
            "map interleaved video/world/action tokens into optional canonical world labels",
            "train on NAVSIM/OpenScene canonical windows with finite loss",
            "run official NAVSIM PDMS/EPDMS before any planning-performance claim",
        ),
        review_decision="Promote as P1 WMA because public NAVSIM training/eval surfaces are cloned.",
    ),
    AlgorithmCoverageEntry(
        algorithm="CoWVLA",
        family="latent-motion chain-of-world VLA reference",
        first_public_date="2026-03",
        primary_reference="https://github.com/fx-hit/CoWVLA",
        coverage_status="implemented compatibility skeleton with source-boundary warning",
        starvla_target="CoWVLACompat with latent/world tokens over canonical trajectory windows",
        implementation_gate=(
            "map latent motion-chain ideas into optional canonical world tokens",
            "train on NAVSIM/OpenScene canonical windows with finite loss",
            "do not transfer LIBERO/SimplerEnv robot metrics into autonomous-driving claims",
        ),
        review_decision="Track as an open VLA source, but keep driving claims blocked until a driving recipe exists.",
    ),
    AlgorithmCoverageEntry(
        algorithm="LVDrive",
        family="latent visual representation enhanced VLA",
        first_public_date="2026-05",
        primary_reference="https://arxiv.org/abs/2605.22089",
        coverage_status="newly tracked planning candidate",
        starvla_target="LVDriveCompat with high-level future-scene latent supervision",
        implementation_gate=(
            "define future-scene latent targets under canonical world labels",
            "train a two-stage trajectory decoder smoke on Bench2Drive canonical route windows",
            "run Bench2Drive closed-loop bridge before closed-loop improvement claims",
        ),
        review_decision="Approve whether LVDrive joins the P1 WMA/latent-visual branch.",
    ),
    AlgorithmCoverageEntry(
        algorithm="MindVLA-U1",
        family="unified streaming VLA architecture",
        first_public_date="2026-05",
        primary_reference="https://arxiv.org/abs/2605.12624",
        coverage_status="newly tracked planning candidate",
        starvla_target="MindVLAU1Compat with streaming camera/context cache and latency gate",
        implementation_gate=(
            "extend CanonicalDrivingWindow batches with streaming chunk metadata",
            "add recurrent or cache-aware scene encoder smoke",
            "measure latency along with finite action_loss",
        ),
        review_decision="Approve whether streaming VLA becomes P1.3 or remains post-review backlog.",
    ),
    AlgorithmCoverageEntry(
        algorithm="SAMoE-VLA",
        family="scene-adaptive mixture-of-experts VLA",
        first_public_date="2026-03",
        primary_reference="https://github.com/ZihanYou/SAMoE-VLA",
        coverage_status="implemented compatibility skeleton from public stub repo",
        starvla_target="SAMoEVLACompat with BEV/scene router tokens",
        implementation_gate=(
            "add scene-level router input from map, route, agents, or BEV context",
            "verify expert routing is stable on canonical manifest batches",
            "benchmark on nuScenes open-loop and LangAuto-style closed-loop only after executable code/assets exist",
        ),
        review_decision="Keep as public contract/stub source until executable training and evaluation code is released.",
    ),
    AlgorithmCoverageEntry(
        algorithm="AutoMoT",
        family="asynchronous mixture-of-transformers VLA",
        first_public_date="2026-03",
        primary_reference="https://arxiv.org/abs/2603.14851",
        coverage_status="newly tracked planning candidate",
        starvla_target="AutoMoTCompat with asynchronous expert/context scheduling",
        implementation_gate=(
            "define async expert timing contract over CanonicalDrivingWindow",
            "prove deterministic collate and finite loss before adding scheduler complexity",
            "add latency and missed-frame tests",
        ),
        review_decision="Keep as post-MoE candidate unless review promotes it.",
    ),
    AlgorithmCoverageEntry(
        algorithm="Reasoning-VLA / Alpamayo-style reasoning",
        family="fast/general reasoning VLA with explanations and trajectory planning",
        first_public_date="2025-11",
        primary_reference="https://arxiv.org/abs/2511.19912",
        coverage_status="partially covered by AlpamayoReasoningCompat",
        starvla_target="ReasoningVLACompat or expanded AlpamayoReasoningCompat",
        implementation_gate=(
            "separate public reasoning text from private chain-of-thought artifacts",
            "map explanation targets into language metadata without requiring them for action loss",
            "add NAVSIM transfer and explanation-quality audit",
        ),
        review_decision="Approve whether to split ReasoningVLACompat from AlpamayoReasoningCompat.",
    ),
    AlgorithmCoverageEntry(
        algorithm="LatentVLA",
        family="latent-action prediction and distillation",
        first_public_date="2026-01",
        primary_reference="https://arxiv.org/abs/2601.05611",
        coverage_status="tracked backlog",
        starvla_target="LatentVLACompat with latent action codebook and distillation hooks",
        implementation_gate=(
            "define latent action codebook fields in canonical metadata",
            "add self-supervised latent action prediction smoke before distillation",
            "report as latent-action ablation until NAVSIM metrics justify promotion",
        ),
        review_decision="Keep as P2 algorithm backlog unless review promotes latent-action studies.",
    ),
    AlgorithmCoverageEntry(
        algorithm="StyleVLA",
        family="style-conditioned and physics-informed trajectory VLA",
        first_public_date="2026-03",
        primary_reference="https://github.com/anonymous-paper-2026/StyleVLA",
        coverage_status="implemented compatibility skeleton from filtered project-page mirror",
        starvla_target="StyleVLACompat with driving-style metadata and kinematic feasibility loss",
        implementation_gate=(
            "define driving-style labels and style instructions in canonical metadata",
            "add kinematic feasibility metric/loss smoke",
            "report as personalization ablation until executable public training/eval code is available",
        ),
        review_decision="Keep as P2 style-conditioning backlog unless review promotes personalization.",
    ),
    AlgorithmCoverageEntry(
        algorithm="SparseOccVLA",
        family="sparse-query occupancy VLA for 4D scene understanding and planning",
        first_public_date="2026-01",
        primary_reference="https://github.com/MSunDYY/SparseOccVLA",
        coverage_status="implemented compatibility skeleton from public source mirror",
        starvla_target="SparseOccVLACompat with occupancy/world tokens and trajectory head",
        implementation_gate=(
            "map sparse occupancy and scene-query outputs into optional canonical world labels",
            "train on nuScenes canonical windows with finite loss",
            "separate occupancy/world metrics from trajectory planning metrics",
        ),
        review_decision="Promote as P1.5 world/occupancy VLA reference after nuScenes DWC smoke.",
    ),
    AlgorithmCoverageEntry(
        algorithm="ResWorld",
        family="temporal residual world model for end-to-end autonomous driving",
        first_public_date="2026-02",
        primary_reference="https://github.com/mengtan00/ResWorld",
        coverage_status="implemented compatibility skeleton from public source mirror",
        starvla_target="ResWorldCompat with residual world tokens and diffusion trajectory head",
        implementation_gate=(
            "map temporal residual BEV/world states into optional canonical world labels",
            "run nuScenes and NAVSIM trainability smokes",
            "require official metric artifacts before world-model planning claims",
        ),
        review_decision="Track as WMA/planning reference with separate world-label readiness.",
    ),
    AlgorithmCoverageEntry(
        algorithm="VectorWorld",
        family="streaming vector-graph world model for driving rollout",
        first_public_date="2026-03",
        primary_reference="https://github.com/jiangchaokang/VectorWorld",
        coverage_status="implemented compatibility skeleton from public source mirror",
        starvla_target="VectorWorldCompat with vector-graph world tokens",
        implementation_gate=(
            "map lane-agent vector graph tiles into canonical map/agent/world metadata",
            "run NAVSIM transfer smoke on canonical route windows",
            "keep simulator-rollout realism separate from planner ADE/PDMS metrics",
        ),
        review_decision="Track as WMA simulator/planning component, not a direct VLA SOTA row.",
    ),
    AlgorithmCoverageEntry(
        algorithm="WorldDrive",
        family="unified scene generation and planning world model",
        first_public_date="2026-03",
        primary_reference="https://github.com/TabGuigui/WorldDrive",
        coverage_status="implemented compatibility skeleton from public source mirror",
        starvla_target="WorldDriveCompat with trajectory-aware world tokens",
        implementation_gate=(
            "map future scene generation targets into optional canonical world labels",
            "run nuScenes trainability smoke before metric claims",
            "record future-scene and trajectory metrics separately",
        ),
        review_decision="Track as P1.5 WMA/planning bridge after source recipe conversion.",
    ),
    AlgorithmCoverageEntry(
        algorithm="SNG-VLA",
        family="sequential navigation guidance VLA",
        first_public_date="2026-04",
        primary_reference="https://github.com/Zhihua-Hua/SNG-VLA",
        coverage_status="implemented compatibility skeleton from public stub repo",
        starvla_target="SNGVLACompat with route/navigation guidance metadata",
        implementation_gate=(
            "map turn-by-turn navigation guidance into canonical route/language metadata",
            "run NAVSIM finite-loss smoke",
            "block reproduction claims until executable upstream training/eval code is released",
        ),
        review_decision="Track as latest navigation-conditioned VLA source with no faithful claim yet.",
    ),
    AlgorithmCoverageEntry(
        algorithm="ELF-VLA",
        family="failure-feedback post-training VLA",
        first_public_date="2026-03",
        primary_reference="https://github.com/luo-yc17/ELF-VLA",
        coverage_status="implemented compatibility skeleton from public stub repo",
        starvla_target="ELFVLACompat with failure feedback metadata and diffusion action head",
        implementation_gate=(
            "map explicit failure feedback into optional canonical language metadata",
            "run NAVSIM trainability smoke before failure-learning ablations",
            "do not claim explicit-failure gains until upstream code and official metrics exist",
        ),
        review_decision="Track as latest LaST-VLA-lineage failure learning candidate.",
    ),
    AlgorithmCoverageEntry(
        algorithm="VECTOR-Drive",
        family="tightly coupled VLA with semantic-aware experts and flow action decoding",
        first_public_date="2026-05",
        primary_reference="https://github.com/InfiniDrive/VECTOR-Drive",
        coverage_status="implemented compatibility skeleton from public stub repo",
        starvla_target="VECTORDriveCompat with coupled reasoning/action tokens",
        implementation_gate=(
            "map semantic expert routing metadata into optional canonical language/world fields",
            "run Bench2Drive route-window trainability smoke",
            "block Bench2Drive score claims until released code/checkpoints and closed-loop artifacts exist",
        ),
        review_decision="Track as latest Bench2Drive VLA source; promote only after executable upstream release.",
    ),
    AlgorithmCoverageEntry(
        algorithm="DriveMoE / CoReVLA / ColaVLA",
        family="latest university VLA planning, latent reasoning, and long-tail refinement",
        first_public_date="2025-05 to 2026-03",
        primary_reference="https://github.com/Thinklab-SJTU/DriveMoE",
        coverage_status="implemented compatibility skeletons after public clone audit",
        starvla_target="DriveMoECompat, CoReVLACompat, ColaVLACompat",
        implementation_gate=(
            "map DriveMoE Bench2Drive labels and CoReVLA preference data into canonical metadata",
            "run Bench2Drive/nuScenes public fixture trainability for every registered framework",
            "require closed-loop Bench2Drive or nuScenes metric artifacts before performance claims",
        ),
        review_decision="Keep first-class because public repos expose executable training/eval surfaces.",
    ),
    AlgorithmCoverageEntry(
        algorithm="SimLingo",
        family="language-action alignment VLA for closed-loop CARLA/Bench2Drive",
        first_public_date="2025-06",
        primary_reference="https://github.com/RenzKa/simlingo",
        coverage_status="implemented compatibility skeleton after public clone audit",
        starvla_target="SimLingoCompat over Bench2Drive canonical route/action windows",
        implementation_gate=(
            "map SimLingo commentary and VQA labels into canonical language metadata",
            "train on Bench2Drive canonical route windows with finite loss",
            "run CARLA/Bench2Drive closed-loop score before any reproduction claim",
        ),
        review_decision="Keep as first-class Bench2Drive/CARLA language-action baseline.",
    ),
    AlgorithmCoverageEntry(
        algorithm="WAM-Flow / WAM-Diff / ReflectDrive",
        family="diffusion and flow-matching VLA planners for NAVSIM",
        first_public_date="2025-12 to 2026-03",
        primary_reference="https://github.com/fudan-generative-vision/WAM-Flow",
        coverage_status="implemented compatibility skeletons with upstream-code caveats",
        starvla_target="WAMFlowPlanner, WAMDiffPlanner, ReflectDriveCompat",
        implementation_gate=(
            "map 8-waypoint/4-second flow and masked-diffusion targets into canonical trajectories",
            "run NAVSIM finite-loss and official PDMS/EPDMS gates separately",
            "treat ReflectDrive as paper-contract only until upstream training/NAVSIM code is released",
        ),
        review_decision=(
            "Promote WAM-Flow and WAM-Diff as first-class NAVSIM planner references; ReflectDrive "
            "stays no-faithful-claim."
        ),
    ),
    AlgorithmCoverageEntry(
        algorithm="DriveFine",
        family="refining-augmented masked diffusion VLA for NAVSIM/NavHard",
        first_public_date="2026-02",
        primary_reference="https://github.com/MSunDYY/DriveFine",
        coverage_status="cloned public paper stub; code release pending",
        starvla_target="source-audit only until upstream training/eval code is released",
        implementation_gate=(
            "keep the public repo cloned under third_party/drivefine with revision audit evidence",
            "do not add DriveFineCompat or trainability claims while the upstream checkout has only README/images",
            "when code is released, map its refinement expert and masked-diffusion targets into canonical trajectories",
        ),
        review_decision=(
            "Track DriveFine as the latest Xiaomi EV/HUST/AIR Tsinghua NAVSIM diffusion VLA, but keep it "
            "out of the trainable framework count until executable code exists."
        ),
    ),
    AlgorithmCoverageEntry(
        algorithm="DriveLaW / DriveMRP / WorldSplat / Genesis / DGGT",
        family="Xiaomi latent world, risk reasoning, scene generation, and 4D reconstruction for driving",
        first_public_date="2026-01 to 2026-05",
        primary_reference="https://github.com/xiaomi-research/drivelaw",
        coverage_status="implemented compatibility skeletons from cloned public repos",
        starvla_target=(
            "DriveLaWCompat, DriveMRPCompat, WorldSplatCompat, GenesisWorldModelCompat, DGGTCompat"
        ),
        implementation_gate=(
            "map DriveLaW, WorldSplat, Genesis, and DGGT world labels into optional canonical world targets",
            "map DriveMRP risk labels into language/world metadata without conflating risk accuracy with planning",
            "run NAVSIM, nuPlan, and nuScenes trainability rows before real-data expansion claims",
        ),
        review_decision="Keep as company-source WMA/reasoning expansion with separate metric surfaces.",
    ),
    AlgorithmCoverageEntry(
        algorithm="Li Auto DriveVLM / LightVLA / DIVE / ReconDreamer / DriveDreamer4D / GaussianAD / GeoDrive",
        family="Li Auto VLM, token-pruning, project-page WMA, and world-model driving references",
        first_public_date="2024-02 to 2025-05",
        primary_reference="https://github.com/LiAutoAD/DriveVLM",
        coverage_status="cloned and compatibility-mapped with project-page/stub boundaries",
        starvla_target=(
            "LiDriveVLMCompat, LightVLACompat, LiReconDreamerCompat, LiDriveDreamer4DCompat, "
            "LiGaussianADCompat, LiGeoDriveCompat; DIVE remains source-only"
        ),
        implementation_gate=(
            "map DriveVLM language tasks and Li Auto world-model labels into optional canonical metadata",
            "map LightVLA pruning to driving camera-token reduction without importing LIBERO-only claims",
            "run nuScenes/Waymo trainability smokes for compatibility only",
            "block faithful claims for project-page or release-pending repos such as DIVE until executable code/checkpoints exist",
        ),
        review_decision=(
            "Track Li Auto open repos as references; only code-bearing repos can become faithful "
            "reproduction candidates."
        ),
    ),
    AlgorithmCoverageEntry(
        algorithm="StateTransformer-2",
        family="MoE motion-planner SOTA baseline for autonomous driving",
        first_public_date="2024-10 to 2026-04",
        primary_reference="https://github.com/Tsinghua-MARS-Lab/StateTransformer",
        coverage_status="cloned and compatibility-mapped as a non-VLA planning baseline",
        starvla_target="StateTransformerPlanner",
        implementation_gate=(
            "convert StateTransformer NuPlan rows into CanonicalDrivingWindow manifests",
            "run nuPlan open-loop and closed-loop artifacts before any planner-SOTA claim",
            "keep private Li Auto dataset claims outside public defaults",
        ),
        review_decision="Include as a standard planning baseline for horizontal comparison with VLA/WMA rows.",
    ),
    AlgorithmCoverageEntry(
        algorithm="OpenREAD / AlphaDrive",
        family="open-ended reasoning and GRPO planning-reasoning for autonomous driving",
        first_public_date="2025-03 to 2026-05",
        primary_reference="https://github.com/wyddmw/OpenREAD",
        coverage_status="implemented compatibility skeletons from cloned public repos",
        starvla_target="OpenREADCompat, AlphaDriveCompat",
        implementation_gate=(
            "map critic/reasoning and meta-action planning outputs into canonical language metadata",
            "prove supervised trajectory smoke before any GRPO or LLM-as-critic training claim",
            "report reasoning metrics separately from open-loop trajectory metrics",
        ),
        review_decision="Keep as reasoning VLA expansion with strict metric separation.",
    ),
    AlgorithmCoverageEntry(
        algorithm="ORION",
        family="vision-language instructed action generation for Bench2Drive",
        first_public_date="2025-03",
        primary_reference="https://github.com/xiaomi-mlab/Orion",
        coverage_status="implemented compatibility skeleton from cloned public training/eval repo",
        starvla_target="OrionCompat over Bench2Drive canonical route/action windows",
        implementation_gate=(
            "map Chat-B2D VQA and generated-planner targets into canonical language/action metadata",
            "run Bench2Drive public fixture and DWC route trainability before real-data claims",
            "require CARLA closed-loop DS/SR artifact before ORION reproduction claims",
        ),
        review_decision="Promote as first-class Xiaomi/HUST Bench2Drive VLA compatibility row.",
    ),
    AlgorithmCoverageEntry(
        algorithm="Senna",
        family="large VLM plus end-to-end autonomous driving planner",
        first_public_date="2024-10",
        primary_reference="https://github.com/hustvl/Senna",
        coverage_status="implemented compatibility skeleton from cloned public repo",
        starvla_target="SennaCompat over nuScenes canonical windows",
        implementation_gate=(
            "map Senna driving QA, scene descriptions, and planning explanations into language metadata",
            "run nuScenes fixture and real-data trainability smokes before metric claims",
            "keep meta-action planning accuracy separate from open-loop trajectory metrics",
        ),
        review_decision="Track as HUST/Horizon VLM-driving compatibility row, not SOTA reproduction yet.",
    ),
    AlgorithmCoverageEntry(
        algorithm="WiseAD",
        family="knowledge-augmented VLM planning and driving QA",
        first_public_date="2024-12",
        primary_reference="https://github.com/wyddmw/WiseAD",
        coverage_status="implemented compatibility skeleton from cloned public repo",
        starvla_target="WiseADCompat over Bench2Drive/Carla-compatible canonical windows",
        implementation_gate=(
            "map LingoQA/DRAMA/Carla QA and target-waypoint planning fields into canonical language metadata",
            "run Bench2Drive fixture trainability before closed-loop claims",
            "keep Lingo-Judge/QA metrics separate from trajectory and CARLA metrics",
        ),
        review_decision="Track as knowledge-augmented university VLM row with metric separation.",
    ),
    AlgorithmCoverageEntry(
        algorithm="Drive-JEPA",
        family="video-JEPA pretraining plus multimodal trajectory distillation adapted to nuScenes",
        first_public_date="2026-01",
        primary_reference="https://github.com/linhanwang/Drive-JEPA",
        coverage_status="implemented nuScenes canonical planner using cloned public Drive-JEPA core structure",
        starvla_target="DriveJEPAPlanner over nuScenes canonical windows",
        implementation_gate=(
            "map cached video-JEPA scene tokens and proposal trajectories into optional canonical world targets",
            "run nuScenes fixture trainability before any planner-quality claim",
            "keep NAVSIM PDMS/EPDMS as a separate transfer/faithful-reproduction gate",
        ),
        review_decision="Promote as Drive-JEPA method-transfer row; no NAVSIM score claim without official scorer artifacts.",
    ),
    AlgorithmCoverageEntry(
        algorithm=(
            "DeepSight / GSDrive / OneDrive / AutoDrive-P3 / Drive My Way / DynFlowDrive / "
            "MindDriver / MeanFuser / doScenes / HERMES++ / R3DPA / SimScale / RAD-2 / DVGT-2"
        ),
        family="2026 public planning, RL, geometry, and driving-world-model sweep",
        first_public_date="2026-02 to 2026-05",
        primary_reference="https://github.com/Thinklab-SJTU/Awesome-LLM4AD",
        coverage_status="cloned and compatibility-mapped from public Code rows",
        starvla_target=(
            "DeepSightCompat, GSDriveCompat, OneDriveCompat, AutoDriveP3Compat, DriveMyWayCompat, "
            "DynFlowDriveCompat, MindDriverCompat, MeanFuserCompat, DoScenesVLMPlanningCompat, "
            "HermesV2Compat, R3DPACompat, SimScalePlanner, RAD2Compat, DVGT2Compat"
        ),
        implementation_gate=(
            "keep every repo cloned or mirrored under third_party with revision audit rows",
            "train each compatibility skeleton on its dataset-native public fixture",
            "run DWC/PPU rows before claiming real-data trainability for the new batch",
        ),
        review_decision=(
            "Treat this as source coverage and StarVLA compatibility; official SOTA claims require "
            "per-repo recipe/checkpoint and metric artifacts."
        ),
    ),
)


def algorithm_names(entries: Iterable[AlgorithmCoverageEntry] = ALGORITHM_COVERAGE_PLAN) -> tuple[str, ...]:
    return tuple(entry.algorithm for entry in entries)


def markdown_table(entries: Iterable[AlgorithmCoverageEntry] = ALGORITHM_COVERAGE_PLAN) -> str:
    rows = [
        "| Algorithm | Family | Reference | Coverage Status | StarVLA Target | Gate | Review Decision |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        gate = "<br>".join(entry.implementation_gate)
        rows.append(
            "| "
            f"{entry.algorithm} | "
            f"{entry.family} | "
            f"{entry.primary_reference} | "
            f"{entry.coverage_status} | "
            f"`{entry.starvla_target}` | "
            f"{gate} | "
            f"{entry.review_decision} |"
        )
    return "\n".join(rows)
