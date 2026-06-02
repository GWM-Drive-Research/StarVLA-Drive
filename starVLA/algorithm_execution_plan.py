"""Concrete execution queue for StarVLA-Drive algorithm implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class AlgorithmExecutionStep:
    step_id: str
    algorithm_scope: str
    priority: str
    framework_names: tuple[str, ...]
    covered_algorithms: tuple[str, ...]
    first_dataset_gate: str
    implementation_tasks: tuple[str, ...]
    command_template: tuple[str, ...]
    expected_artifacts: tuple[str, ...]
    done_check: tuple[str, ...]
    claim_boundary: str
    status: str


ALGORITHM_EXECUTION_QUEUE: tuple[AlgorithmExecutionStep, ...] = (
    AlgorithmExecutionStep(
        step_id="A0-navsim-baselines",
        algorithm_scope="PDM-style and TransFuser-style planning baselines",
        priority="P0",
        framework_names=("DrivingPDMPlanner", "DrivingTransFuserPlanner"),
        covered_algorithms=(),
        first_dataset_gate="dwc-navsim-official",
        implementation_tasks=(
            "keep both baselines as native framework.name entries",
            "preserve image, route, ego-history, and trajectory tensor shape tests",
            "run NAVSIM official PDMS/EPDMS before any baseline performance claim",
        ),
        command_template=(
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.model.test_algorithm_registry",
            "python3 -m starVLA.tools.install_navsim_agent_config --devkit-root \"$NAVSIM_DEVKIT_ROOT\" "
            "--source-config examples/NAVSIM/eval_files/starvla_navsim_agent.yaml --overwrite",
            "\"$NAVSIM_EVAL_PYTHON\" navsim/planning/script/run_pdm_score.py agent=starvla_navsim_agent "
            "experiment_name=starvla_navsim_eval train_test_split=<split> metric_cache_path=\"$NAVSIM_METRIC_CACHE\"",
        ),
        expected_artifacts=(
            "framework registry build smoke for DrivingPDMPlanner and DrivingTransFuserPlanner",
            "NAVSIM official metrics artifact with PDMS/EPDMS fields",
            "baseline parity notes against the selected NAVSIM/PDM-style reference",
        ),
        done_check=(
            "fixture losses are finite",
            "official NAVSIM run exits successfully",
            "metric artifact path is recorded before any reproduction claim",
        ),
        claim_boundary=(
            "NAVSIM official scorer is wired; each baseline performance claim still needs a "
            "checkpoint/config-specific official metric artifact."
        ),
        status="smoke_passed_reference_official_metric_gate_passed",
    ),
    AlgorithmExecutionStep(
        step_id="A1-direct-vla-opendrive-autovla",
        algorithm_scope=(
            "Direct driving VLA with Qwen/OpenDriveVLA/AutoVLA/EvoDriveVLA/Impromptu/ChainFlow-compatible heads"
        ),
        priority="P1",
        framework_names=(
            "QwenDrivingTrajectory",
            "OpenDriveVLACompat",
            "AutoVLACompat",
            "EvoDriveVLACompat",
            "ImpromptuVLACompat",
            "ChainFlowVLACompat",
        ),
        covered_algorithms=("OpenDriveVLA", "AutoVLA", "EvoDriveVLA", "Impromptu-VLA", "ChainFlow-VLA"),
        first_dataset_gate="dwc-nuscenes-mini-raw",
        implementation_tasks=(
            "start with Qwen-compatible trajectory heads unless review changes the backbone decision",
            "map OpenDriveVLA 2D/3D visual tokens into DrivingSceneEncoder inputs",
            "keep AutoVLA RL/reasoning fine-tuning behind a supervised finite-loss gate",
            "map EvoDriveVLA distillation metadata and Impromptu instruction data into canonical records",
            "track ChainFlow public-stub release and map world-grounded CoT into public metadata only",
        ),
        command_template=(
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.training.test_manifest_train_smoke",
            "run one nuScenes-mini raw-table batch through QwenDrivingTrajectory on CPU and CUDA",
            "add OpenDriveVLACompat public smoke config before first-class promotion",
        ),
        expected_artifacts=(
            "QwenDrivingTrajectory finite-loss evidence on public and DWC nuScenes manifests",
            "OpenDriveVLA field-mapping note from released input/output contract to CanonicalDrivingWindow",
            "AutoVLA supervised contract note before any RL fine-tuning work",
            "ChainFlow public-stub audit and nuScenes finite-loss smoke",
        ),
        done_check=(
            "direct VLA build does not import private checkpoints by default",
            "trajectory output shape is [batch, horizon, action_dim]",
            "OpenDriveVLA/AutoVLA promotion matches the approved review lock",
        ),
        claim_boundary="OpenDriveVLA and AutoVLA remain compatibility/planning claims until approved and metric-backed.",
        status="qwen_smoke_passed_opendrive_autovla_review_pending",
    ),
    AlgorithmExecutionStep(
        step_id="A2-waymo-diffusion-open-x-av",
        algorithm_scope="DiffusionLTF/Open X-AV-style trajectory diffusion planning",
        priority="P1",
        framework_names=("DiffusionLTFPlanner",),
        covered_algorithms=("Open X-AV / DiffusionLTF",),
        first_dataset_gate="dwc-waymo-e2e-shard",
        implementation_tasks=(
            "keep diffusion loss and sampler separate so training can smoke before export exists",
            "convert one Waymo E2E shard into canonical trajectory windows",
            "write challenge-shaped prediction rows before any Waymo RFS claim",
        ),
        command_template=(
            "python3 -m starVLA.tools.probe_tfrecord \"$DWC_WAYMO_E2E_ROOT/<shard>.tfrecord-*\" --limit 2",
            "python3 -m starVLA.tools.build_waymo_e2e_manifest "
            "--tfrecord \"$DWC_WAYMO_E2E_ROOT/<train-shard>.tfrecord-*\" "
            "--output-dir \"$STARVLA_DWC_WORKDIR/waymo-e2e/manifest\" --overwrite",
            "run CPU and CUDA forward with DiffusionLTFPlanner",
            "python3 -m starVLA.eval.waymo_e2e_export "
            "--manifest \"$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl\" "
            "--output \"$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_predictions.jsonl\" "
            "--format jsonl --method-name starvla_waymo_e2e_smoke --overwrite",
            "python3 -m starVLA.eval.waymo_e2e_export "
            "--manifest \"$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl\" "
            "--output \"$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.bin\" "
            "--format pb --sdk-path \"$WAYMO_OPEN_DATASET_SDK_PATH\" "
            "--method-name starvla_waymo_e2e_smoke --overwrite",
        ),
        expected_artifacts=(
            "Waymo TFRecord framing probe JSON",
            "validated Waymo canonical manifest",
            "finite DiffusionLTFPlanner action_loss log",
            "Waymo prediction/export smoke artifact",
            "optional Waymo official protobuf artifact when SDK is available",
        ),
        done_check=(
            "Waymo semantic proto conversion produces at least one canonical window",
            "diffusion train path returns finite loss on CPU and CUDA",
            "prediction export schema is validated before RFS/challenge claims",
            "protobuf writer is implemented and validates in an SDK runtime before any official submission claim",
        ),
        claim_boundary=(
            "No Waymo RFS or challenge result claim until official protobuf packaging and challenge "
            "tooling validation pass."
        ),
        status="diffusion_tiny_waymo_gate_passed_export_smoke_passed_proto_writer_implemented",
    ),
    AlgorithmExecutionStep(
        step_id="A3-bench2drive-unidrive",
        algorithm_scope="UniDriveVLA, SimLingo, and MindDrive-compatible closed-loop route/action planning",
        priority="P1",
        framework_names=("UniDriveVLACompat", "SimLingoCompat", "MindDriveCompat"),
        covered_algorithms=("UniDriveVLA", "SimLingo", "MindDrive"),
        first_dataset_gate="dwc-bench2drive-route",
        implementation_tasks=(
            "map Bench2Drive camera, annotation, and route-command fields into canonical records",
            "export bounded control/action rows from canonical trajectory predictions for the CARLA bridge",
            "map SimLingo language-action and commentary targets into optional canonical language metadata",
            "document released UniDriveVLA config/checkpoint conversion separately from native variants",
            "keep CARLA closed-loop scoring as the official metric boundary",
            "keep MindDrive online-RL rollout behind a closed-loop artifact gate",
        ),
        command_template=(
            "python3 -m starVLA.tools.probe_archive \"$DWC_BENCH2DRIVE_PACKAGE_ROOT/<route-package>.tar*\"",
            "python3 -m starVLA.tools.build_manifest_from_records --dataset bench2drive "
            "--input-jsonl \"$STARVLA_DWC_WORKDIR/bench2drive/records.jsonl\" "
            "--output-dir \"$STARVLA_DWC_WORKDIR/bench2drive/manifest\" --overwrite",
            "run CPU and CUDA forward with UniDriveVLACompat",
            "python3 -m starVLA.eval.bench2drive_eval export-control-jsonl "
            "\"$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl\" "
            "--output \"$STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl\"",
        ),
        expected_artifacts=(
            "Bench2Drive archive probe JSON",
            "validated Bench2Drive route manifest",
            "finite UniDriveVLACompat and SimLingoCompat action_loss logs",
            "validated Bench2Drive control export JSONL before closed-loop score claims",
        ),
        done_check=(
            "route command survives adapter, collate, and framework metadata",
            "UniDriveVLACompat trains on a real route subset",
            "bounded steer/throttle/brake rows are exported from the shared trajectory contract",
            "closed-loop score is not claimed until CARLA benchmark artifact exists",
        ),
        claim_boundary=(
            "UniDriveVLA remains compatibility until released recipe conversion and "
            "Bench2Drive scoring are documented."
        ),
        status="compat_smoke_passed_archive_probe_passed_conversion_pending",
    ),
    AlgorithmExecutionStep(
        step_id="A4-last-vla-latent-reasoning",
        algorithm_scope="LaST-VLA, OneVL, and ReCogDrive latent/cognitive reasoning",
        priority="P1",
        framework_names=("LaSTVLACompat", "OneVLCompat", "ReCogDriveCompat"),
        covered_algorithms=("LaST-VLA", "OneVL", "ReCogDrive"),
        first_dataset_gate="dwc-navsim-official",
        implementation_tasks=(
            "represent latent spatio-temporal CoT as optional world/reasoning tokens",
            "add ablations for latent token count and insertion point",
            "run NAVSIM metric gate before reasoning-performance claims",
            "track OneVL latency and ReCogDrive diffusion-planner artifacts separately from smoke loss",
        ),
        command_template=(
            "run fixture finite-loss smoke with examples/NAVSIM/train_files/last_vla_compat_smoke.yaml",
            "run NAVSIM official evaluator with LaSTVLACompat config after the NAVSIM gate is green",
        ),
        expected_artifacts=(
            "latent token field-mapping note",
            "finite LaSTVLACompat action_loss log",
            "NAVSIM PDMS/EPDMS artifact or explicit no-claim status",
        ),
        done_check=(
            "latent tokens are optional and do not change the shared trajectory target",
            "ablation config imports and trains through manifest_dataset",
            "NAVSIM metric evidence exists before performance claims",
        ),
        claim_boundary="No LaST-VLA reasoning-gain claim until latent ablation and NAVSIM artifact exist.",
        status="compat_smoke_passed_reference_navsim_metric_gate_passed",
    ),
    AlgorithmExecutionStep(
        step_id="A5-wma-world-token-family",
        algorithm_scope="DriveWorld-VLA, UniWorldVLA, CoWorld-VLA, DriveVLA-W0, VGGDrive, VLA-World, and LVDrive",
        priority="P1",
        framework_names=(
            "DriveWorldVLACompat",
            "UniWorldVLACompat",
            "CoWorldVLACompat",
            "DriveVLAW0Compat",
            "VGGDriveCompat",
            "VLAWorldCompat",
            "LVDriveCompat",
        ),
        covered_algorithms=(
            "DriveWorld-VLA / CoWorld-VLA / VLA-World",
            "DriveWorld-VLA / UniWorldVLA / CoWorld-VLA / VLA-World",
            "DriveVLA-W0",
            "VGGDrive",
            "LVDrive",
        ),
        first_dataset_gate="dwc-nuscenes-mini-raw",
        implementation_tasks=(
            "map future BEV, occupancy, agent futures, or latent scene targets into optional world labels",
            "train one WMA variant on real canonical nuScenes/Waymo/Bench2Drive manifests",
            "keep world-token supervision optional so direct trajectory heads remain compatible",
            "map UniWorldVLA interleaved video/world/action tokens into optional canonical world labels",
            "map DriveVLA-W0 future-image supervision and VGGDrive geometry features as optional world tokens",
        ),
        command_template=(
            "run CPU and CUDA forward with DriveWorldVLACompat on the DWC nuScenes-mini manifest",
            "run UniWorldVLACompat on NAVSIM/OpenScene canonical windows before NAVSIM PDMS claims",
            "run CoWorldVLACompat after Waymo E2E manifest conversion is green",
            "run VLAWorldCompat after Bench2Drive route conversion is green",
        ),
        expected_artifacts=(
            "finite DriveWorldVLACompat loss on a real nuScenes manifest",
            "finite UniWorldVLACompat loss on a real NAVSIM/OpenScene manifest",
            "world-label availability notes per dataset",
            "CoWorld/VLAWorld finite-loss evidence after their dataset gates are green",
        ),
        done_check=(
            "world labels are optional canonical fields with explicit availability flags",
            "at least one WMA variant trains on real data before first-class WMA claim",
            "official NAVSIM, Waymo, or Bench2Drive artifacts exist before performance claims",
        ),
        claim_boundary=(
            "World-model compatibility is not a faithful WMA reproduction until world labels "
            "and official metrics exist."
        ),
        status="driveworld_realdata_smoke_passed_coworld_vlaworld_pending",
    ),
    AlgorithmExecutionStep(
        step_id="A6-reasoning-vla-alpamayo",
        algorithm_scope="Reasoning-VLA and Alpamayo-style prompt/explanation planning",
        priority="P1",
        framework_names=("AlpamayoReasoningCompat", "ReasoningVLACompat"),
        covered_algorithms=("Reasoning-VLA / Alpamayo-style reasoning",),
        first_dataset_gate="dwc-navsim-official",
        implementation_tasks=(
            "map public navigation text, scenario prompts, and explanations into language metadata",
            "do not require private chain-of-thought for action loss",
            "define explanation audit separately from planning metrics",
        ),
        command_template=(
            "run fixture finite-loss smoke with examples/NAVSIM/train_files/alpamayo_reasoning_compat_smoke.yaml",
            "run NAVSIM transfer after official metric gate is green",
        ),
        expected_artifacts=(
            "reasoning field contract note",
            "finite AlpamayoReasoningCompat action_loss log",
            "explanation audit rubric and NAVSIM transfer artifact",
        ),
        done_check=(
            "reasoning text is optional metadata for public fixtures",
            "trajectory target remains the same ego-frame [T, D] contract",
            "explanation quality is not conflated with PDMS/EPDMS",
        ),
        claim_boundary="Reasoning gains require separate explanation audit plus official planning metrics.",
        status="contract_smoke_passed_reasoning_data_pending",
    ),
    AlgorithmExecutionStep(
        step_id="A7-emerging-2026-review-backlog",
        algorithm_scope="MindVLA-U1, SAMoE-VLA, AutoMoT, LatentVLA, and StyleVLA tracked backlog",
        priority="P2",
        framework_names=("MindVLAU1Compat", "SAMoEVLACompat", "AutoMoTCompat", "LatentVLACompat", "StyleVLACompat"),
        covered_algorithms=("MindVLA-U1", "SAMoE-VLA", "AutoMoT", "LatentVLA", "StyleVLA"),
        first_dataset_gate="review-lock",
        implementation_tasks=(
            "keep each method in the coverage audit until review promotes it",
            "require one public smoke config and one finite-loss test before first-class status",
            "add latency, router, latent-codebook, or style-field tests only after the P0/P1 gates are green",
        ),
        command_template=(
            "python3 -m starVLA.tools.validate_review_plan --require-lock",
            "add one framework.name, public fixture config, and CPU-safe loss smoke per promoted method",
        ),
        expected_artifacts=(
            "approved review lock naming which emerging algorithms move first-class",
            "public fixture config for every promoted method",
            "finite-loss smoke and field-mapping note per promoted method",
        ),
        done_check=(
            "unapproved methods remain tracked backlog",
            "promoted methods have explicit dataset and metric gates",
            "no emerging method is described as reproduced before its official gate is green",
        ),
        claim_boundary="Tracked backlog is coverage, not implementation or reproduction.",
        status="review_scoped_backlog",
    ),
    AlgorithmExecutionStep(
        step_id="A8-latest-open-vla-wma-expansion",
        algorithm_scope=(
            "Latest cloned company/university open VLA/WMA sources: Xiaomi, Li Auto, DriveMoE, WAM, ColaVLA, "
            "CoReVLA, OpenREAD, AlphaDrive, ReflectDrive, Alpamayo, AutoDrive-R2, FSDrive, KnowVal, "
            "Senna, WiseAD, ExploreVLA, World4Drive, Drive-JEPA, UniWorldVLA, SimLingo, ORION, OpenTau, "
            "DriveFine, DriveDreamer-Policy, SparseOccVLA, ResWorld, VectorWorld, SNG-VLA, ELF-VLA, "
            "VECTOR-Drive, SAMoE-VLA, StyleVLA, DrivePI, and GenieDrive"
            ", plus the May 2026 DeepSight/GSDrive/OneDrive/AutoDrive-P3/Drive My Way/DynFlowDrive/"
            "MindDriver/MeanFuser/doScenes/HERMES++/R3DPA sweep"
            ", plus the 2026 SimScale/RAD-2/DVGT-2 open-source sweep"
            ", plus the CoWVLA latent world-motion source boundary"
            ", plus Li Auto LightVLA token-pruning transfer and StateTransformer-2 planner baseline"
        ),
        priority="P1",
        framework_names=(
            "AutoDriveR2Compat",
            "FSDriveCompat",
            "KnowValCompat",
            "SennaCompat",
            "WiseADCompat",
            "ExploreVLACompat",
            "World4DriveCompat",
            "DriveJEPAPlanner",
            "UniWorldVLACompat",
            "SimLingoCompat",
            "OrionCompat",
            "DriveMoECompat",
            "WAMFlowPlanner",
            "WAMDiffPlanner",
            "CoReVLACompat",
            "ColaVLACompat",
            "OpenREADCompat",
            "AlphaDriveCompat",
            "ReflectDriveCompat",
            "DriveLaWCompat",
            "DriveMRPCompat",
            "WorldSplatCompat",
            "GenesisWorldModelCompat",
            "DGGTCompat",
            "DrivePICompat",
            "GenieDriveCompat",
            "LiDriveVLMCompat",
            "LightVLACompat",
            "LiReconDreamerCompat",
            "LiDriveDreamer4DCompat",
            "LiGaussianADCompat",
            "LiGeoDriveCompat",
            "StateTransformerPlanner",
            "SparseOccVLACompat",
            "ResWorldCompat",
            "VectorWorldCompat",
            "WorldDriveCompat",
            "SNGVLACompat",
            "ELFVLACompat",
            "VECTORDriveCompat",
            "DeepSightCompat",
            "GSDriveCompat",
            "OneDriveCompat",
            "AutoDriveP3Compat",
            "DriveMyWayCompat",
            "DynFlowDriveCompat",
            "MindDriverCompat",
            "MeanFuserCompat",
            "CoWVLACompat",
            "DoScenesVLMPlanningCompat",
            "HermesV2Compat",
            "R3DPACompat",
            "SimScalePlanner",
            "RAD2Compat",
            "DVGT2Compat",
        ),
        covered_algorithms=(
            "DriveMoE / CoReVLA / ColaVLA",
            "WAM-Flow / WAM-Diff / ReflectDrive",
            "DriveFine",
            "UniWorldVLA",
            "SimLingo",
            "DriveDreamer-Policy",
            "DriveLaW / DriveMRP / WorldSplat / Genesis / DGGT",
            "Li Auto DriveVLM / LightVLA / DIVE / ReconDreamer / DriveDreamer4D / GaussianAD / GeoDrive",
            "StateTransformer-2",
            "OpenREAD / AlphaDrive",
            "DriveMoE",
            "WAM-Flow",
            "WAM-Diff",
            "AutoDrive-R2",
            "FSDrive",
            "KnowVal",
            "Senna",
            "WiseAD",
            "ExploreVLA",
            "World4Drive",
            "Drive-JEPA",
            "UniWorldVLA",
            "SimLingo",
            "ORION",
            "CoReVLA",
            "ColaVLA",
            "OpenREAD",
            "AlphaDrive",
            "ReflectDrive",
            "DriveFine",
            "DriveLaW",
            "DriveMRP",
            "WorldSplat",
            "Genesis",
            "DGGT",
            "DrivePI",
            "GenieDrive",
            "Li Auto DriveVLM/LightVLA/ReconDreamer/DriveDreamer4D/GaussianAD/GeoDrive",
            "StateTransformer-2",
            "DriveDreamer-Policy",
            "SparseOccVLA",
            "ResWorld",
            "VectorWorld",
            "WorldDrive",
            "SNG-VLA",
            "ELF-VLA",
            "VECTOR-Drive",
            "SAMoE-VLA",
            "StyleVLA",
            (
                "DeepSight / GSDrive / OneDrive / AutoDrive-P3 / Drive My Way / DynFlowDrive / "
                "MindDriver / MeanFuser / doScenes / HERMES++ / R3DPA"
            ),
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
            "DeepSight / GSDrive / OneDrive / AutoDrive-P3 / Drive My Way / DynFlowDrive / "
            "MindDriver / MeanFuser / doScenes / HERMES++ / R3DPA / SimScale / RAD-2 / DVGT-2",
            "SimScale",
            "RAD-2",
            "DVGT-2",
            "CoWVLA",
        ),
        first_dataset_gate="dwc-company-university-open-source-expansion",
        implementation_tasks=(
            "keep all new sources cloned under ignored third_party paths with revision audit rows",
            "register one StarVLA compatibility framework and public smoke config per source that affects "
            "driving VLA/WMA",
            "map VLA reasoning, diffusion, world-model, Gaussian, and risk fields into optional canonical metadata",
            "run DWC/PPU trainability rows before marking the new expansion real-trainable",
            "separate source-reference/stub repos from faithful SOTA reproduction claims",
            "keep OpenTau as VLA training-toolchain reference only and DriveFine/DriveDreamer-Policy as "
            "paper-stub pending code",
            "keep CoWVLA as a latent-motion source boundary because its public metrics are robot benchmarks, "
            "not autonomous-driving SOTA metrics",
        ),
        command_template=(
            "python3 -m starVLA.tools.audit_external_vla_sources --require-clones "
            "--output-json docs/third_party_vla_sources.json --output-md docs/third_party_vla_sources.md",
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --include-p2 "
            "--device cpu --output \"$STARVLA_OUTPUT_ROOT/latest_open_vla_trainability.json\"",
            "run the same selected framework set on DWC CPU and PPU/CUDA manifests before public real-data claims",
        ),
        expected_artifacts=(
            "third-party clone audit with all newly cloned repositories and revisions",
            "finite public fixture action_loss for each new framework",
            "DWC CPU/PPU trainability artifact for the expanded framework set",
            "upstream-readiness report separating faithful candidates from project-page and release-stub repos",
            "explicit source-only rows for OpenTau, DriveFine, and DriveDreamer-Policy so they cannot be mistaken "
            "for trainable frameworks",
        ),
        done_check=(
            "each new framework name builds through the native StarVLA registry",
            "each new public config uses manifest_dataset and a dataset-native fixture",
            "real-data trainability is reported only when DWC artifact rows exist",
            "official metric and faithful SOTA claims remain blocked without upstream recipe/checkpoint/"
            "benchmark artifacts",
            "source-only toolchain or paper-stub repos do not increase the StarVLA trainable-framework denominator",
        ),
        claim_boundary=(
            "This expansion proves StarVLA compatibility and trainability, not faithful SOTA reproduction, until "
            "upstream recipes and official benchmark artifacts are reviewed."
        ),
        status="cloned_registered_public_fixture_passed_dwc_refresh_required",
    ),
)


def execution_step_ids(entries: Iterable[AlgorithmExecutionStep] = ALGORITHM_EXECUTION_QUEUE) -> tuple[str, ...]:
    return tuple(entry.step_id for entry in entries)


def covered_framework_names(entries: Iterable[AlgorithmExecutionStep] = ALGORITHM_EXECUTION_QUEUE) -> tuple[str, ...]:
    return tuple(framework for entry in entries for framework in entry.framework_names)


def covered_algorithm_names(entries: Iterable[AlgorithmExecutionStep] = ALGORITHM_EXECUTION_QUEUE) -> tuple[str, ...]:
    return tuple(algorithm for entry in entries for algorithm in entry.covered_algorithms)


def markdown_table(entries: Iterable[AlgorithmExecutionStep] = ALGORITHM_EXECUTION_QUEUE) -> str:
    rows = [
        "| Step | Scope | Priority | Frameworks | Dataset Gate | Status | Done Check | Claim Boundary |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        frameworks = "<br>".join(f"`{name}`" for name in entry.framework_names)
        done_check = "<br>".join(entry.done_check)
        rows.append(
            "| "
            f"`{entry.step_id}` | "
            f"{entry.algorithm_scope} | "
            f"{entry.priority} | "
            f"{frameworks} | "
            f"`{entry.first_dataset_gate}` | "
            f"{entry.status} | "
            f"{done_check} | "
            f"{entry.claim_boundary} |"
        )
    return "\n".join(rows)
