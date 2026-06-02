# StarVLA-Drive Execution Runbook

Status: implementation-locked

This runbook is generated from the current locked review decisions.

## Queue Summary

- Active dataset gates: 5
- Active algorithm steps: 7
- Completed algorithm steps outside active/backlog: 1
- Active evidence contracts: 12
- Completed evidence contracts outside active/backlog: 1
- Backlog dataset gates: 2
- Backlog algorithm steps: 1
- Backlog evidence contracts: 3

## Decision Notes

- official_metric_order=navsim_first
- first_heavy_direct_vla_backbone=qwen
- opendrivevla_autovla_scope=opendrive_first_auto_backlog
- post_nuscenes_dwc_gate_order=waymo_first
- emerging_2026_algorithm_scope=tracked_backlog
- p2_py123d_scope=fixture_only

## Active Dataset Gates

### `G0-public-fixture-trainability`

Prove every public non-private autonomous-driving fixture is trainable without DWC.

Commands:
- python3 -m starVLA.tools.validate_manifest examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl examples/Argoverse2/fixtures/manifest_smoke/manifest.jsonl examples/nuPlan/fixtures/manifest_smoke/manifest.jsonl examples/KITTI360/fixtures/manifest_smoke/manifest.jsonl examples/PandaSet/fixtures/manifest_smoke/manifest.jsonl
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.training.test_manifest_train_smoke
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.model.test_algorithm_registry
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --include-p2 --device cpu --output "$STARVLA_DWC_WORKDIR/public-fixture-trainability.json"
- python3 -m starVLA.eval.unified_leaderboard --output-dir "$STARVLA_DWC_WORKDIR/public-fixture-eval"
- python3 -m starVLA.eval.official_benchmark_gates --output-json "$STARVLA_DWC_WORKDIR/official-benchmark-gates.json" --output-md "$STARVLA_DWC_WORKDIR/official-benchmark-gates.md"
- python3 -m starVLA.tools.audit_training_eval_coverage --trainability-artifact "$STARVLA_DWC_WORKDIR/public-fixture-trainability.json" --leaderboard-artifact "$STARVLA_DWC_WORKDIR/public-fixture-eval/leaderboard.json" --official-gates-artifact "$STARVLA_DWC_WORKDIR/official-benchmark-gates.json" --output-json "$STARVLA_DWC_WORKDIR/training_eval_coverage.json" --output-md "$STARVLA_DWC_WORKDIR/training_eval_coverage.md"

Expected artifacts:
- manifest validation JSON with no issues for every public P0/P1/P2 fixture
- finite action_loss evidence for each fixture smoke config
- framework registry build evidence for every reproduction smoke entry
- standard trainability JSON with finite loss, backward, and parameter-update rows for P0/P1/P2 fixtures
- unified leaderboard JSON/Markdown for NAVSIM, nuScenes, Waymo E2E, and Bench2Drive smoke gates
- official benchmark gate JSON/Markdown marking official metrics as pending until benchmark artifacts exist
- training/eval coverage JSON/Markdown proving every planned reproduction framework has trainability evidence

Done check:
- all public fixture manifests validate
- manifest_dataset returns one batch per fixture
- registered baseline, VLA, diffusion, WMA, and reasoning frameworks return finite loss
- standard trainability smoke reports loss/backward/parameter update for P0/P1/P2 public fixture rows
- cross-dataset eval rows share one schema and preserve smoke-vs-official claim levels
- official metric claim gates are explicit and cannot be promoted by fixture-only artifacts
- coverage report has no missing_reproduction_frameworks and keeps official metrics pending unless artifacts exist

### `G1-nuscenes-mini-raw-ppu`

Use mounted nuScenes mini tables to prove the canonical contract trains on real data.

Commands:
- python3 -m starVLA.tools.build_nuscenes_manifest --data-root "$DWC_NUSCENES_ROOT" --output-dir "$STARVLA_DWC_WORKDIR/nuscenes-mini" --version v1.0-mini --split mini_train --camera-channel CAM_FRONT --action-horizon 3 --action-dim 6 --limit 2 --overwrite
- python3 -m starVLA.tools.validate_manifest "$STARVLA_DWC_WORKDIR/nuscenes-mini/manifest.jsonl"
- python3 -m starVLA.tools.run_trainability_smoke --device auto --case nuscenes_fixture --framework QwenDrivingTrajectory --framework DriveWorldVLACompat --nuscenes-manifest "$STARVLA_DWC_WORKDIR/nuscenes-mini/manifest.jsonl" --nuscenes-root "$STARVLA_DWC_WORKDIR/nuscenes-mini" --output "$STARVLA_DWC_WORKDIR/nuscenes-mini/trainability_smoke.json"

Expected artifacts:
- $STARVLA_DWC_WORKDIR/nuscenes-mini/manifest.jsonl
- $STARVLA_DWC_WORKDIR/nuscenes-mini/windows/*.json
- finite CPU/CUDA trainability JSON for QwenDrivingTrajectory and DriveWorldVLACompat

Done check:
- manifest has no missing images or private committed paths
- generated windows have ego-frame [T, 6] trajectory targets
- CPU and PPU/CUDA losses, backward pass, and parameter updates are finite

### `G2-navsim-official-metric`

Run the first official planning metric gate before any NAVSIM reproduction claim.

Commands:
- python3 -m starVLA.tools.prepare_navsim_openscene_layout --source-root "$DWC_OPENSCENE_ROOT" --output-root "$DWC_OPENSCENE_LAYOUT_ROOT" --overwrite --output "$STARVLA_DWC_WORKDIR/navsim-official/openscene_layout.json"
- python3 -m starVLA.tools.navsim_eval_env_preflight --devkit-root "$NAVSIM_DEVKIT_ROOT" --env-root "$NAVSIM_EVAL_ENV_ROOT" --env-python "$NAVSIM_EVAL_PYTHON" --micromamba "$MICROMAMBA" --output "$STARVLA_DWC_WORKDIR/navsim-official/eval_env_preflight.json"
- python3 -m starVLA.tools.navsim_official_preflight --dataset-root "$DWC_OPENSCENE_LAYOUT_ROOT" --devkit-root "$NAVSIM_DEVKIT_ROOT" --eval-python "$NAVSIM_EVAL_PYTHON" --package-root "$STARVLA_REPO" --metric-cache "$NAVSIM_METRIC_CACHE" --nuplan-maps-root "$NUPLAN_MAPS_ROOT" --output-dir "$STARVLA_DWC_WORKDIR/navsim-official" --starvla-agent-config "$STARVLA_REPO/examples/NAVSIM/train_files/pdm_style_smoke.yaml" --install-agent-config --overwrite-agent-config --output "$STARVLA_DWC_WORKDIR/navsim-official/preflight.json"
- cd "$NAVSIM_DEVKIT_ROOT" && OPENSCENE_DATA_ROOT="$DWC_OPENSCENE_LAYOUT_ROOT" NAVSIM_DEVKIT_ROOT="$NAVSIM_DEVKIT_ROOT" NUPLAN_MAPS_ROOT="$NUPLAN_MAPS_ROOT" PYTHONPATH="$NAVSIM_DEVKIT_ROOT" "$NAVSIM_EVAL_PYTHON" navsim/planning/script/run_metric_caching.py train_test_split=navhard_two_stage train_test_split.scene_filter.max_scenes=2 metric_cache_path="$STARVLA_DWC_WORKDIR/navsim/metric_cache_smoke" worker=single_machine_thread_pool worker.use_process_pool=true worker.max_workers="${NAVSIM_METRIC_CACHE_WORKERS:-8}" force_feature_computation=false
- cd "$NAVSIM_DEVKIT_ROOT" && OPENSCENE_DATA_ROOT="$DWC_OPENSCENE_LAYOUT_ROOT" NAVSIM_DEVKIT_ROOT="$NAVSIM_DEVKIT_ROOT" NUPLAN_MAPS_ROOT="$NUPLAN_MAPS_ROOT" PYTHONPATH="$NAVSIM_DEVKIT_ROOT" "$NAVSIM_EVAL_PYTHON" navsim/planning/script/run_metric_caching.py train_test_split=navhard_two_stage metric_cache_path="$NAVSIM_METRIC_CACHE" worker=single_machine_thread_pool worker.use_process_pool=true worker.max_workers="${NAVSIM_METRIC_CACHE_WORKERS:-8}" force_feature_computation=false
- python3 -m starVLA.tools.install_navsim_agent_config --devkit-root "$NAVSIM_DEVKIT_ROOT" --source-config examples/NAVSIM/eval_files/starvla_navsim_agent.yaml --overwrite
- cd "$NAVSIM_DEVKIT_ROOT" && OPENSCENE_DATA_ROOT="$DWC_OPENSCENE_LAYOUT_ROOT" NAVSIM_DEVKIT_ROOT="$NAVSIM_DEVKIT_ROOT" NUPLAN_MAPS_ROOT="$NUPLAN_MAPS_ROOT" PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$STARVLA_REPO" STARVLA_NAVSIM_AGENT_CONFIG="$STARVLA_REPO/examples/NAVSIM/train_files/pdm_style_smoke.yaml" "$NAVSIM_EVAL_PYTHON" navsim/planning/script/run_pdm_score.py agent=starvla_navsim_agent experiment_name=starvla_navsim_eval train_test_split=navhard_two_stage metric_cache_path="$NAVSIM_METRIC_CACHE" worker=sequential
- cd "$STARVLA_REPO" && "${STARVLA_PYTHON}" -m starVLA.eval.navsim_score_artifact "$NAVSIM_SCORE_CSV" --split navhard_two_stage --claim-scope official --output "$NAVSIM_METRICS_ARTIFACT"
- cd "$STARVLA_REPO" && "${STARVLA_PYTHON}" -m starVLA.eval.official_benchmark_gates --navsim-metrics "$NAVSIM_METRICS_ARTIFACT" --output-json "$STARVLA_DWC_WORKDIR/navsim-official-gate.json" --output-md "$STARVLA_DWC_WORKDIR/navsim-official-gate.md"

Expected artifacts:
- NAVSIM official OpenScene symlink-layout JSON with OPENSCENE_DATA_ROOT pointing at scratch output
- NAVSIM eval-environment preflight JSON with Python 3.9 and nuplan dependency status
- NAVSIM official preflight JSON with extracted-layout, devkit, metric-cache, runtime-dependency, and command-template status
- NAVSIM metric-cache smoke metadata for a capped navhard_two_stage cache
- NAVSIM full metric-cache build command and metadata artifact when metadata is missing
- installed Hydra agent config in the NAVSIM devkit
- NAVSIM scorer CSV converted into a StarVLA metrics artifact
- NAVSIM metrics artifact containing PDMS/EPDMS fields
- official benchmark gate JSON with NAVSIM official_claim_ready=true
- recorded command log with dataset split and checkpoint/config metadata

Done check:
- OpenScene layout shim maps unpacked trainval/test/private folders to official navsim_logs and sensor_blobs
- NAVSIM eval environment has Python 3.9 and imports hydra, omegaconf, nuplan, and navsim
- preflight status is ready before run_pdm_score.py is launched
- blocked preflight issues identify the exact missing prerequisite
- missing metric-cache metadata produces a run_metric_caching.py command with explicit cache path
- metric-cache commands use a local process pool and force_feature_computation=false for resumable runs
- capped official metric-cache smoke completes before launching full cache or scoring
- missing NAVSIM runtime modules are reported before metric caching or scoring is launched
- official devkit imports StarVLANAVSIMAgent
- run_pdm_score.py exits successfully
- score CSV is converted with claim_scope=official only for full split scoring
- NAVSIM official score conversion rejects tiny/capped CSVs with fewer than 100 valid rows
- PDMS/EPDMS artifact path is documented before any metric claim
- official benchmark gate promotes only the NAVSIM row to official_reproduction

### `G3-waymo-e2e-shard-conversion`

Convert one mounted Waymo E2E shard into canonical records and train diffusion/world-token smoke models.

Commands:
- python3 -m starVLA.tools.probe_tfrecord "$DWC_WAYMO_E2E_ROOT/<shard>.tfrecord-*" --limit 2
- python3 -m starVLA.tools.audit_dwc_gate_inputs --waymo-root "$DWC_WAYMO_E2E_ROOT"
- python3 -m starVLA.tools.build_waymo_e2e_manifest --tfrecord "$DWC_WAYMO_E2E_ROOT/<train-shard>.tfrecord-*" --output-dir "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest" --action-horizon 3 --action-dim 6 --limit 2 --overwrite
- python3 -m starVLA.tools.run_trainability_smoke --device auto --case waymo_e2e_fixture --framework DiffusionLTFPlanner --framework CoWorldVLACompat --waymo-e2e-manifest "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl" --waymo-e2e-root "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest" --output "$STARVLA_DWC_WORKDIR/waymo-e2e/trainability_smoke.json"
- python3 -m starVLA.eval.waymo_e2e_export --manifest "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_predictions.jsonl" --format jsonl --method-name starvla_waymo_e2e_smoke --overwrite
- python3 -m starVLA.eval.waymo_e2e_export --manifest "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.bin" --format pb --sdk-path "$WAYMO_OPEN_DATASET_SDK_PATH" --method-name starvla_waymo_e2e_smoke --overwrite
- cd "$STARVLA_REPO" && "${STARVLA_PYTHON}" -m starVLA.eval.official_benchmark_gates --waymo-submission "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.json" --output-json "$STARVLA_DWC_WORKDIR/waymo-e2e/official-benchmark-gates.json" --output-md "$STARVLA_DWC_WORKDIR/waymo-e2e/official-benchmark-gates.md"

Expected artifacts:
- TFRecord framing probe JSON
- $STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl
- finite trainability JSON for DiffusionLTFPlanner and CoWorldVLACompat
- Waymo challenge-shaped prediction/export smoke artifact
- optional Waymo official protobuf artifact when SDK is available
- official benchmark gate artifact marking Waymo submission-ready but RFS-pending

Done check:
- one mounted shard converts into at least one canonical window
- audit reports train/val shards and Waymo parser dependencies before conversion claims
- scenario id, camera paths, ego history, route/language metadata, and trajectory targets are present when available
- manifest validates and DiffusionLTFPlanner returns finite CPU/CUDA action_loss with parameter updates
- prediction export schema is challenge-shaped before any RFS claim
- protobuf writer validates in an SDK runtime before any official submission claim
- official benchmark gate stays pending until an RFS score artifact is supplied

### `G4-bench2drive-route-conversion`

Extract one small Bench2Drive route package and prove route/measurement fields train.

Commands:
- python3 -m starVLA.tools.probe_archive "$DWC_BENCH2DRIVE_PACKAGE_ROOT/<route-package>.tar*" --limit 80
- python3 -m starVLA.tools.build_bench2drive_manifest --archive "$DWC_BENCH2DRIVE_ROUTE_ARCHIVE" --output-dir "$STARVLA_DWC_WORKDIR/bench2drive/manifest" --camera-folder rgb_front --camera-name front --action-horizon 3 --action-dim 6 --limit 2 --overwrite
- python3 -m starVLA.tools.validate_manifest "$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl"
- python3 -m starVLA.tools.run_trainability_smoke --device auto --case bench2drive_fixture --framework UniDriveVLACompat --framework VLAWorldCompat --bench2drive-manifest "$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl" --bench2drive-root "$STARVLA_DWC_WORKDIR/bench2drive/manifest" --output "$STARVLA_DWC_WORKDIR/bench2drive/manifest/trainability_smoke.json"
- python3 -m starVLA.eval.bench2drive_eval export-control-jsonl "$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl" --model-name starvla_bench2drive_bridge
- python3 -m starVLA.eval.bench2drive_eval validate-control-jsonl "$STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl"

Expected artifacts:
- archive member probe JSON
- $STARVLA_DWC_WORKDIR/bench2drive/records.jsonl
- $STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl
- finite trainability JSON for UniDriveVLACompat and VLAWorldCompat
- $STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl

Done check:
- route command survives adapter, collate, and framework input metadata
- manifest validates with camera paths and ego-frame trajectory targets
- UniDriveVLACompat returns finite CPU/CUDA action_loss with backward pass and parameter update
- control export JSONL validates bounded steer/throttle/brake rows for the CARLA bridge
- official Bench2Drive score remains separate from control-export validation

## Active Algorithm Steps

### `A0-navsim-baselines`

PDM-style and TransFuser-style planning baselines

Commands:
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.model.test_algorithm_registry
- python3 -m starVLA.tools.install_navsim_agent_config --devkit-root "$NAVSIM_DEVKIT_ROOT" --source-config examples/NAVSIM/eval_files/starvla_navsim_agent.yaml --overwrite
- "$NAVSIM_EVAL_PYTHON" navsim/planning/script/run_pdm_score.py agent=starvla_navsim_agent experiment_name=starvla_navsim_eval train_test_split=<split> metric_cache_path="$NAVSIM_METRIC_CACHE"

Expected artifacts:
- framework registry build smoke for DrivingPDMPlanner and DrivingTransFuserPlanner
- NAVSIM official metrics artifact with PDMS/EPDMS fields
- baseline parity notes against the selected NAVSIM/PDM-style reference

Done check:
- fixture losses are finite
- official NAVSIM run exits successfully
- metric artifact path is recorded before any reproduction claim

### `A1-direct-vla-opendrive-autovla`

Direct driving VLA with Qwen/OpenDriveVLA/AutoVLA/EvoDriveVLA/Impromptu/ChainFlow-compatible heads

Commands:
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.training.test_manifest_train_smoke
- run one nuScenes-mini raw-table batch through QwenDrivingTrajectory on CPU and CUDA
- add OpenDriveVLACompat public smoke config before first-class promotion

Expected artifacts:
- QwenDrivingTrajectory finite-loss evidence on public and DWC nuScenes manifests
- OpenDriveVLA field-mapping note from released input/output contract to CanonicalDrivingWindow
- AutoVLA supervised contract note before any RL fine-tuning work
- ChainFlow public-stub audit and nuScenes finite-loss smoke

Done check:
- direct VLA build does not import private checkpoints by default
- trajectory output shape is [batch, horizon, action_dim]
- OpenDriveVLA/AutoVLA promotion matches the approved review lock

### `A2-waymo-diffusion-open-x-av`

DiffusionLTF/Open X-AV-style trajectory diffusion planning

Commands:
- python3 -m starVLA.tools.probe_tfrecord "$DWC_WAYMO_E2E_ROOT/<shard>.tfrecord-*" --limit 2
- python3 -m starVLA.tools.build_waymo_e2e_manifest --tfrecord "$DWC_WAYMO_E2E_ROOT/<train-shard>.tfrecord-*" --output-dir "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest" --overwrite
- run CPU and CUDA forward with DiffusionLTFPlanner
- python3 -m starVLA.eval.waymo_e2e_export --manifest "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_predictions.jsonl" --format jsonl --method-name starvla_waymo_e2e_smoke --overwrite
- python3 -m starVLA.eval.waymo_e2e_export --manifest "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.bin" --format pb --sdk-path "$WAYMO_OPEN_DATASET_SDK_PATH" --method-name starvla_waymo_e2e_smoke --overwrite

Expected artifacts:
- Waymo TFRecord framing probe JSON
- validated Waymo canonical manifest
- finite DiffusionLTFPlanner action_loss log
- Waymo prediction/export smoke artifact
- optional Waymo official protobuf artifact when SDK is available

Done check:
- Waymo semantic proto conversion produces at least one canonical window
- diffusion train path returns finite loss on CPU and CUDA
- prediction export schema is validated before RFS/challenge claims
- protobuf writer is implemented and validates in an SDK runtime before any official submission claim

### `A3-bench2drive-unidrive`

UniDriveVLA, SimLingo, and MindDrive-compatible closed-loop route/action planning

Commands:
- python3 -m starVLA.tools.probe_archive "$DWC_BENCH2DRIVE_PACKAGE_ROOT/<route-package>.tar*"
- python3 -m starVLA.tools.build_manifest_from_records --dataset bench2drive --input-jsonl "$STARVLA_DWC_WORKDIR/bench2drive/records.jsonl" --output-dir "$STARVLA_DWC_WORKDIR/bench2drive/manifest" --overwrite
- run CPU and CUDA forward with UniDriveVLACompat
- python3 -m starVLA.eval.bench2drive_eval export-control-jsonl "$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl"

Expected artifacts:
- Bench2Drive archive probe JSON
- validated Bench2Drive route manifest
- finite UniDriveVLACompat and SimLingoCompat action_loss logs
- validated Bench2Drive control export JSONL before closed-loop score claims

Done check:
- route command survives adapter, collate, and framework metadata
- UniDriveVLACompat trains on a real route subset
- bounded steer/throttle/brake rows are exported from the shared trajectory contract
- closed-loop score is not claimed until CARLA benchmark artifact exists

### `A4-last-vla-latent-reasoning`

LaST-VLA, OneVL, and ReCogDrive latent/cognitive reasoning

Commands:
- run fixture finite-loss smoke with examples/NAVSIM/train_files/last_vla_compat_smoke.yaml
- run NAVSIM official evaluator with LaSTVLACompat config after the NAVSIM gate is green

Expected artifacts:
- latent token field-mapping note
- finite LaSTVLACompat action_loss log
- NAVSIM PDMS/EPDMS artifact or explicit no-claim status

Done check:
- latent tokens are optional and do not change the shared trajectory target
- ablation config imports and trains through manifest_dataset
- NAVSIM metric evidence exists before performance claims

### `A5-wma-world-token-family`

DriveWorld-VLA, UniWorldVLA, CoWorld-VLA, DriveVLA-W0, VGGDrive, VLA-World, and LVDrive

Commands:
- run CPU and CUDA forward with DriveWorldVLACompat on the DWC nuScenes-mini manifest
- run UniWorldVLACompat on NAVSIM/OpenScene canonical windows before NAVSIM PDMS claims
- run CoWorldVLACompat after Waymo E2E manifest conversion is green
- run VLAWorldCompat after Bench2Drive route conversion is green

Expected artifacts:
- finite DriveWorldVLACompat loss on a real nuScenes manifest
- finite UniWorldVLACompat loss on a real NAVSIM/OpenScene manifest
- world-label availability notes per dataset
- CoWorld/VLAWorld finite-loss evidence after their dataset gates are green

Done check:
- world labels are optional canonical fields with explicit availability flags
- at least one WMA variant trains on real data before first-class WMA claim
- official NAVSIM, Waymo, or Bench2Drive artifacts exist before performance claims

### `A6-reasoning-vla-alpamayo`

Reasoning-VLA and Alpamayo-style prompt/explanation planning

Commands:
- run fixture finite-loss smoke with examples/NAVSIM/train_files/alpamayo_reasoning_compat_smoke.yaml
- run NAVSIM transfer after official metric gate is green

Expected artifacts:
- reasoning field contract note
- finite AlpamayoReasoningCompat action_loss log
- explanation audit rubric and NAVSIM transfer artifact

Done check:
- reasoning text is optional metadata for public fixtures
- trajectory target remains the same ego-frame [T, D] contract
- explanation quality is not conflated with PDMS/EPDMS

## Completed Algorithm Steps

### `A8-latest-open-vla-wma-expansion`

Latest cloned company/university open VLA/WMA sources: Xiaomi, Li Auto, DriveMoE, WAM, ColaVLA, CoReVLA, OpenREAD, AlphaDrive, ReflectDrive, Alpamayo, AutoDrive-R2, FSDrive, KnowVal, Senna, WiseAD, ExploreVLA, World4Drive, Drive-JEPA, UniWorldVLA, SimLingo, ORION, OpenTau, DriveFine, DriveDreamer-Policy, SparseOccVLA, ResWorld, VectorWorld, SNG-VLA, ELF-VLA, VECTOR-Drive, SAMoE-VLA, StyleVLA, DrivePI, and GenieDrive, plus the May 2026 DeepSight/GSDrive/OneDrive/AutoDrive-P3/Drive My Way/DynFlowDrive/MindDriver/MeanFuser/doScenes/HERMES++/R3DPA sweep, plus the 2026 SimScale/RAD-2/DVGT-2 open-source sweep, plus the CoWVLA latent world-motion source boundary, plus Li Auto LightVLA token-pruning transfer and StateTransformer-2 planner baseline

Commands:
- python3 -m starVLA.tools.audit_external_vla_sources --require-clones --output-json docs/third_party_vla_sources.json --output-md docs/third_party_vla_sources.md
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --include-p2 --device cpu --output "$STARVLA_OUTPUT_ROOT/latest_open_vla_trainability.json"
- run the same selected framework set on DWC CPU and PPU/CUDA manifests before public real-data claims

Expected artifacts:
- third-party clone audit with all newly cloned repositories and revisions
- finite public fixture action_loss for each new framework
- DWC CPU/PPU trainability artifact for the expanded framework set
- upstream-readiness report separating faithful candidates from project-page and release-stub repos
- explicit source-only rows for OpenTau, DriveFine, and DriveDreamer-Policy so they cannot be mistaken for trainable frameworks

Done check:
- each new framework name builds through the native StarVLA registry
- each new public config uses manifest_dataset and a dataset-native fixture
- real-data trainability is reported only when DWC artifact rows exist
- official metric and faithful SOTA claims remain blocked without upstream recipe/checkpoint/benchmark artifacts
- source-only toolchain or paper-stub repos do not increase the StarVLA trainable-framework denominator

## Active Evidence Contracts

### `evidence:G0-public-fixture-trainability`

Source step: `G0-public-fixture-trainability`

Required artifacts:
- manifest validation JSON with no issues for every public P0/P1/P2 fixture
- finite action_loss evidence for each fixture smoke config
- framework registry build evidence for every reproduction smoke entry
- standard trainability JSON with finite loss, backward, and parameter-update rows for P0/P1/P2 fixtures
- unified leaderboard JSON/Markdown for NAVSIM, nuScenes, Waymo E2E, and Bench2Drive smoke gates
- official benchmark gate JSON/Markdown marking official metrics as pending until benchmark artifacts exist
- training/eval coverage JSON/Markdown proving every planned reproduction framework has trainability evidence

Validation commands:
- python3 -m starVLA.tools.validate_manifest examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl examples/Argoverse2/fixtures/manifest_smoke/manifest.jsonl examples/nuPlan/fixtures/manifest_smoke/manifest.jsonl examples/KITTI360/fixtures/manifest_smoke/manifest.jsonl examples/PandaSet/fixtures/manifest_smoke/manifest.jsonl
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.training.test_manifest_train_smoke
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.model.test_algorithm_registry
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --include-p2 --device cpu --output "$STARVLA_DWC_WORKDIR/public-fixture-trainability.json"
- python3 -m starVLA.eval.unified_leaderboard --output-dir "$STARVLA_DWC_WORKDIR/public-fixture-eval"
- python3 -m starVLA.eval.official_benchmark_gates --output-json "$STARVLA_DWC_WORKDIR/official-benchmark-gates.json" --output-md "$STARVLA_DWC_WORKDIR/official-benchmark-gates.md"
- python3 -m starVLA.tools.audit_training_eval_coverage --trainability-artifact "$STARVLA_DWC_WORKDIR/public-fixture-trainability.json" --leaderboard-artifact "$STARVLA_DWC_WORKDIR/public-fixture-eval/leaderboard.json" --official-gates-artifact "$STARVLA_DWC_WORKDIR/official-benchmark-gates.json" --output-json "$STARVLA_DWC_WORKDIR/training_eval_coverage.json" --output-md "$STARVLA_DWC_WORKDIR/training_eval_coverage.md"

Success criteria:
- all public fixture manifests validate
- manifest_dataset returns one batch per fixture
- registered baseline, VLA, diffusion, WMA, and reasoning frameworks return finite loss
- standard trainability smoke reports loss/backward/parameter update for P0/P1/P2 public fixture rows
- cross-dataset eval rows share one schema and preserve smoke-vs-official claim levels
- official metric claim gates are explicit and cannot be promoted by fixture-only artifacts
- coverage report has no missing_reproduction_frameworks and keeps official metrics pending unless artifacts exist

Claim unlocked:
- dwc-nuscenes-mini-raw
- dwc-navsim-official
- dwc-waymo-e2e-shard

Storage policy: Public fixture validation logs may be committed when small; generated artifacts stay reproducible.

### `evidence:G1-nuscenes-mini-raw-ppu`

Source step: `G1-nuscenes-mini-raw-ppu`

Required artifacts:
- $STARVLA_DWC_WORKDIR/nuscenes-mini/manifest.jsonl
- $STARVLA_DWC_WORKDIR/nuscenes-mini/windows/*.json
- finite CPU/CUDA trainability JSON for QwenDrivingTrajectory and DriveWorldVLACompat

Validation commands:
- python3 -m starVLA.tools.build_nuscenes_manifest --data-root "$DWC_NUSCENES_ROOT" --output-dir "$STARVLA_DWC_WORKDIR/nuscenes-mini" --version v1.0-mini --split mini_train --camera-channel CAM_FRONT --action-horizon 3 --action-dim 6 --limit 2 --overwrite
- python3 -m starVLA.tools.validate_manifest "$STARVLA_DWC_WORKDIR/nuscenes-mini/manifest.jsonl"
- python3 -m starVLA.tools.run_trainability_smoke --device auto --case nuscenes_fixture --framework QwenDrivingTrajectory --framework DriveWorldVLACompat --nuscenes-manifest "$STARVLA_DWC_WORKDIR/nuscenes-mini/manifest.jsonl" --nuscenes-root "$STARVLA_DWC_WORKDIR/nuscenes-mini" --output "$STARVLA_DWC_WORKDIR/nuscenes-mini/trainability_smoke.json"

Success criteria:
- manifest has no missing images or private committed paths
- generated windows have ego-frame [T, 6] trajectory targets
- CPU and PPU/CUDA losses, backward pass, and parameter updates are finite

Claim unlocked:
- dwc-waymo-e2e-shard
- baseline-direct-vla
- wma-reasoning-vla

Storage policy: DWC/PPU outputs stay under STARVLA_DWC_WORKDIR or private scratch; commit only commands, summaries, and public-safe fixtures.

### `evidence:G2-navsim-official-metric`

Source step: `G2-navsim-official-metric`

Required artifacts:
- NAVSIM official OpenScene symlink-layout JSON with OPENSCENE_DATA_ROOT pointing at scratch output
- NAVSIM eval-environment preflight JSON with Python 3.9 and nuplan dependency status
- NAVSIM official preflight JSON with extracted-layout, devkit, metric-cache, runtime-dependency, and command-template status
- NAVSIM metric-cache smoke metadata for a capped navhard_two_stage cache
- NAVSIM full metric-cache build command and metadata artifact when metadata is missing
- installed Hydra agent config in the NAVSIM devkit
- NAVSIM scorer CSV converted into a StarVLA metrics artifact
- NAVSIM metrics artifact containing PDMS/EPDMS fields
- official benchmark gate JSON with NAVSIM official_claim_ready=true
- recorded command log with dataset split and checkpoint/config metadata

Validation commands:
- python3 -m starVLA.tools.prepare_navsim_openscene_layout --source-root "$DWC_OPENSCENE_ROOT" --output-root "$DWC_OPENSCENE_LAYOUT_ROOT" --overwrite --output "$STARVLA_DWC_WORKDIR/navsim-official/openscene_layout.json"
- python3 -m starVLA.tools.navsim_eval_env_preflight --devkit-root "$NAVSIM_DEVKIT_ROOT" --env-root "$NAVSIM_EVAL_ENV_ROOT" --env-python "$NAVSIM_EVAL_PYTHON" --micromamba "$MICROMAMBA" --output "$STARVLA_DWC_WORKDIR/navsim-official/eval_env_preflight.json"
- python3 -m starVLA.tools.navsim_official_preflight --dataset-root "$DWC_OPENSCENE_LAYOUT_ROOT" --devkit-root "$NAVSIM_DEVKIT_ROOT" --eval-python "$NAVSIM_EVAL_PYTHON" --package-root "$STARVLA_REPO" --metric-cache "$NAVSIM_METRIC_CACHE" --nuplan-maps-root "$NUPLAN_MAPS_ROOT" --output-dir "$STARVLA_DWC_WORKDIR/navsim-official" --starvla-agent-config "$STARVLA_REPO/examples/NAVSIM/train_files/pdm_style_smoke.yaml" --install-agent-config --overwrite-agent-config --output "$STARVLA_DWC_WORKDIR/navsim-official/preflight.json"
- cd "$NAVSIM_DEVKIT_ROOT" && OPENSCENE_DATA_ROOT="$DWC_OPENSCENE_LAYOUT_ROOT" NAVSIM_DEVKIT_ROOT="$NAVSIM_DEVKIT_ROOT" NUPLAN_MAPS_ROOT="$NUPLAN_MAPS_ROOT" PYTHONPATH="$NAVSIM_DEVKIT_ROOT" "$NAVSIM_EVAL_PYTHON" navsim/planning/script/run_metric_caching.py train_test_split=navhard_two_stage train_test_split.scene_filter.max_scenes=2 metric_cache_path="$STARVLA_DWC_WORKDIR/navsim/metric_cache_smoke" worker=single_machine_thread_pool worker.use_process_pool=true worker.max_workers="${NAVSIM_METRIC_CACHE_WORKERS:-8}" force_feature_computation=false
- cd "$NAVSIM_DEVKIT_ROOT" && OPENSCENE_DATA_ROOT="$DWC_OPENSCENE_LAYOUT_ROOT" NAVSIM_DEVKIT_ROOT="$NAVSIM_DEVKIT_ROOT" NUPLAN_MAPS_ROOT="$NUPLAN_MAPS_ROOT" PYTHONPATH="$NAVSIM_DEVKIT_ROOT" "$NAVSIM_EVAL_PYTHON" navsim/planning/script/run_metric_caching.py train_test_split=navhard_two_stage metric_cache_path="$NAVSIM_METRIC_CACHE" worker=single_machine_thread_pool worker.use_process_pool=true worker.max_workers="${NAVSIM_METRIC_CACHE_WORKERS:-8}" force_feature_computation=false
- python3 -m starVLA.tools.install_navsim_agent_config --devkit-root "$NAVSIM_DEVKIT_ROOT" --source-config examples/NAVSIM/eval_files/starvla_navsim_agent.yaml --overwrite
- cd "$NAVSIM_DEVKIT_ROOT" && OPENSCENE_DATA_ROOT="$DWC_OPENSCENE_LAYOUT_ROOT" NAVSIM_DEVKIT_ROOT="$NAVSIM_DEVKIT_ROOT" NUPLAN_MAPS_ROOT="$NUPLAN_MAPS_ROOT" PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$STARVLA_REPO" STARVLA_NAVSIM_AGENT_CONFIG="$STARVLA_REPO/examples/NAVSIM/train_files/pdm_style_smoke.yaml" "$NAVSIM_EVAL_PYTHON" navsim/planning/script/run_pdm_score.py agent=starvla_navsim_agent experiment_name=starvla_navsim_eval train_test_split=navhard_two_stage metric_cache_path="$NAVSIM_METRIC_CACHE" worker=sequential
- cd "$STARVLA_REPO" && "${STARVLA_PYTHON}" -m starVLA.eval.navsim_score_artifact "$NAVSIM_SCORE_CSV" --split navhard_two_stage --claim-scope official --output "$NAVSIM_METRICS_ARTIFACT"
- cd "$STARVLA_REPO" && "${STARVLA_PYTHON}" -m starVLA.eval.official_benchmark_gates --navsim-metrics "$NAVSIM_METRICS_ARTIFACT" --output-json "$STARVLA_DWC_WORKDIR/navsim-official-gate.json" --output-md "$STARVLA_DWC_WORKDIR/navsim-official-gate.md"

Success criteria:
- OpenScene layout shim maps unpacked trainval/test/private folders to official navsim_logs and sensor_blobs
- NAVSIM eval environment has Python 3.9 and imports hydra, omegaconf, nuplan, and navsim
- preflight status is ready before run_pdm_score.py is launched
- blocked preflight issues identify the exact missing prerequisite
- missing metric-cache metadata produces a run_metric_caching.py command with explicit cache path
- metric-cache commands use a local process pool and force_feature_computation=false for resumable runs
- capped official metric-cache smoke completes before launching full cache or scoring
- missing NAVSIM runtime modules are reported before metric caching or scoring is launched
- official devkit imports StarVLANAVSIMAgent
- run_pdm_score.py exits successfully
- score CSV is converted with claim_scope=official only for full split scoring
- NAVSIM official score conversion rejects tiny/capped CSVs with fewer than 100 valid rows
- PDMS/EPDMS artifact path is documented before any metric claim
- official benchmark gate promotes only the NAVSIM row to official_reproduction

Claim unlocked:
- DrivingPDMPlanner official claim
- DrivingTransFuserPlanner official claim
- LaSTVLACompat NAVSIM gate

Storage policy: DWC/PPU outputs stay under STARVLA_DWC_WORKDIR or private scratch; commit only commands, summaries, and public-safe fixtures.

### `evidence:G3-waymo-e2e-shard-conversion`

Source step: `G3-waymo-e2e-shard-conversion`

Required artifacts:
- TFRecord framing probe JSON
- $STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl
- finite trainability JSON for DiffusionLTFPlanner and CoWorldVLACompat
- Waymo challenge-shaped prediction/export smoke artifact
- optional Waymo official protobuf artifact when SDK is available
- official benchmark gate artifact marking Waymo submission-ready but RFS-pending

Validation commands:
- python3 -m starVLA.tools.probe_tfrecord "$DWC_WAYMO_E2E_ROOT/<shard>.tfrecord-*" --limit 2
- python3 -m starVLA.tools.audit_dwc_gate_inputs --waymo-root "$DWC_WAYMO_E2E_ROOT"
- python3 -m starVLA.tools.build_waymo_e2e_manifest --tfrecord "$DWC_WAYMO_E2E_ROOT/<train-shard>.tfrecord-*" --output-dir "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest" --action-horizon 3 --action-dim 6 --limit 2 --overwrite
- python3 -m starVLA.tools.run_trainability_smoke --device auto --case waymo_e2e_fixture --framework DiffusionLTFPlanner --framework CoWorldVLACompat --waymo-e2e-manifest "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl" --waymo-e2e-root "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest" --output "$STARVLA_DWC_WORKDIR/waymo-e2e/trainability_smoke.json"
- python3 -m starVLA.eval.waymo_e2e_export --manifest "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_predictions.jsonl" --format jsonl --method-name starvla_waymo_e2e_smoke --overwrite
- python3 -m starVLA.eval.waymo_e2e_export --manifest "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.bin" --format pb --sdk-path "$WAYMO_OPEN_DATASET_SDK_PATH" --method-name starvla_waymo_e2e_smoke --overwrite
- cd "$STARVLA_REPO" && "${STARVLA_PYTHON}" -m starVLA.eval.official_benchmark_gates --waymo-submission "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.json" --output-json "$STARVLA_DWC_WORKDIR/waymo-e2e/official-benchmark-gates.json" --output-md "$STARVLA_DWC_WORKDIR/waymo-e2e/official-benchmark-gates.md"

Success criteria:
- one mounted shard converts into at least one canonical window
- audit reports train/val shards and Waymo parser dependencies before conversion claims
- scenario id, camera paths, ego history, route/language metadata, and trajectory targets are present when available
- manifest validates and DiffusionLTFPlanner returns finite CPU/CUDA action_loss with parameter updates
- prediction export schema is challenge-shaped before any RFS claim
- protobuf writer validates in an SDK runtime before any official submission claim
- official benchmark gate stays pending until an RFS score artifact is supplied

Claim unlocked:
- waymo-diffusion-export
- CoWorldVLACompat Waymo trainability
- Waymo RFS packaging

Storage policy: DWC/PPU outputs stay under STARVLA_DWC_WORKDIR or private scratch; commit only commands, summaries, and public-safe fixtures.

### `evidence:G4-bench2drive-route-conversion`

Source step: `G4-bench2drive-route-conversion`

Required artifacts:
- archive member probe JSON
- $STARVLA_DWC_WORKDIR/bench2drive/records.jsonl
- $STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl
- finite trainability JSON for UniDriveVLACompat and VLAWorldCompat
- $STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl

Validation commands:
- python3 -m starVLA.tools.probe_archive "$DWC_BENCH2DRIVE_PACKAGE_ROOT/<route-package>.tar*" --limit 80
- python3 -m starVLA.tools.build_bench2drive_manifest --archive "$DWC_BENCH2DRIVE_ROUTE_ARCHIVE" --output-dir "$STARVLA_DWC_WORKDIR/bench2drive/manifest" --camera-folder rgb_front --camera-name front --action-horizon 3 --action-dim 6 --limit 2 --overwrite
- python3 -m starVLA.tools.validate_manifest "$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl"
- python3 -m starVLA.tools.run_trainability_smoke --device auto --case bench2drive_fixture --framework UniDriveVLACompat --framework VLAWorldCompat --bench2drive-manifest "$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl" --bench2drive-root "$STARVLA_DWC_WORKDIR/bench2drive/manifest" --output "$STARVLA_DWC_WORKDIR/bench2drive/manifest/trainability_smoke.json"
- python3 -m starVLA.eval.bench2drive_eval export-control-jsonl "$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl" --model-name starvla_bench2drive_bridge
- python3 -m starVLA.eval.bench2drive_eval validate-control-jsonl "$STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl"

Success criteria:
- route command survives adapter, collate, and framework input metadata
- manifest validates with camera paths and ego-frame trajectory targets
- UniDriveVLACompat returns finite CPU/CUDA action_loss with backward pass and parameter update
- control export JSONL validates bounded steer/throttle/brake rows for the CARLA bridge
- official Bench2Drive score remains separate from control-export validation

Claim unlocked:
- bench2drive-closed-loop
- UniDriveVLACompat trainability
- VLAWorldCompat trainability

Storage policy: DWC/PPU outputs stay under STARVLA_DWC_WORKDIR or private scratch; commit only commands, summaries, and public-safe fixtures.

### `evidence:A0-navsim-baselines`

Source step: `A0-navsim-baselines`

Required artifacts:
- framework registry build smoke for DrivingPDMPlanner and DrivingTransFuserPlanner
- NAVSIM official metrics artifact with PDMS/EPDMS fields
- baseline parity notes against the selected NAVSIM/PDM-style reference

Validation commands:
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.model.test_algorithm_registry
- python3 -m starVLA.tools.install_navsim_agent_config --devkit-root "$NAVSIM_DEVKIT_ROOT" --source-config examples/NAVSIM/eval_files/starvla_navsim_agent.yaml --overwrite
- "$NAVSIM_EVAL_PYTHON" navsim/planning/script/run_pdm_score.py agent=starvla_navsim_agent experiment_name=starvla_navsim_eval train_test_split=<split> metric_cache_path="$NAVSIM_METRIC_CACHE"

Success criteria:
- fixture losses are finite
- official NAVSIM run exits successfully
- metric artifact path is recorded before any reproduction claim

Claim unlocked:
- NAVSIM official scorer is wired; each baseline performance claim still needs a checkpoint/config-specific official metric artifact.

Storage policy: Public configs and field-mapping notes may be committed; checkpoints, private manifests, and metric outputs stay referenced by artifact path.

### `evidence:A1-direct-vla-opendrive-autovla`

Source step: `A1-direct-vla-opendrive-autovla`

Required artifacts:
- QwenDrivingTrajectory finite-loss evidence on public and DWC nuScenes manifests
- OpenDriveVLA field-mapping note from released input/output contract to CanonicalDrivingWindow
- AutoVLA supervised contract note before any RL fine-tuning work
- ChainFlow public-stub audit and nuScenes finite-loss smoke

Validation commands:
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.training.test_manifest_train_smoke
- run one nuScenes-mini raw-table batch through QwenDrivingTrajectory on CPU and CUDA
- add OpenDriveVLACompat public smoke config before first-class promotion

Success criteria:
- direct VLA build does not import private checkpoints by default
- trajectory output shape is [batch, horizon, action_dim]
- OpenDriveVLA/AutoVLA promotion matches the approved review lock

Claim unlocked:
- OpenDriveVLA and AutoVLA remain compatibility/planning claims until approved and metric-backed.

Storage policy: Public configs and field-mapping notes may be committed; checkpoints, private manifests, and metric outputs stay referenced by artifact path.

### `evidence:A2-waymo-diffusion-open-x-av`

Source step: `A2-waymo-diffusion-open-x-av`

Required artifacts:
- Waymo TFRecord framing probe JSON
- validated Waymo canonical manifest
- finite DiffusionLTFPlanner action_loss log
- Waymo prediction/export smoke artifact
- optional Waymo official protobuf artifact when SDK is available

Validation commands:
- python3 -m starVLA.tools.probe_tfrecord "$DWC_WAYMO_E2E_ROOT/<shard>.tfrecord-*" --limit 2
- python3 -m starVLA.tools.build_waymo_e2e_manifest --tfrecord "$DWC_WAYMO_E2E_ROOT/<train-shard>.tfrecord-*" --output-dir "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest" --overwrite
- run CPU and CUDA forward with DiffusionLTFPlanner
- python3 -m starVLA.eval.waymo_e2e_export --manifest "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_predictions.jsonl" --format jsonl --method-name starvla_waymo_e2e_smoke --overwrite
- python3 -m starVLA.eval.waymo_e2e_export --manifest "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.bin" --format pb --sdk-path "$WAYMO_OPEN_DATASET_SDK_PATH" --method-name starvla_waymo_e2e_smoke --overwrite

Success criteria:
- Waymo semantic proto conversion produces at least one canonical window
- diffusion train path returns finite loss on CPU and CUDA
- prediction export schema is validated before RFS/challenge claims
- protobuf writer is implemented and validates in an SDK runtime before any official submission claim

Claim unlocked:
- No Waymo RFS or challenge result claim until official protobuf packaging and challenge tooling validation pass.

Storage policy: Public configs and field-mapping notes may be committed; checkpoints, private manifests, and metric outputs stay referenced by artifact path.

### `evidence:A3-bench2drive-unidrive`

Source step: `A3-bench2drive-unidrive`

Required artifacts:
- Bench2Drive archive probe JSON
- validated Bench2Drive route manifest
- finite UniDriveVLACompat and SimLingoCompat action_loss logs
- validated Bench2Drive control export JSONL before closed-loop score claims

Validation commands:
- python3 -m starVLA.tools.probe_archive "$DWC_BENCH2DRIVE_PACKAGE_ROOT/<route-package>.tar*"
- python3 -m starVLA.tools.build_manifest_from_records --dataset bench2drive --input-jsonl "$STARVLA_DWC_WORKDIR/bench2drive/records.jsonl" --output-dir "$STARVLA_DWC_WORKDIR/bench2drive/manifest" --overwrite
- run CPU and CUDA forward with UniDriveVLACompat
- python3 -m starVLA.eval.bench2drive_eval export-control-jsonl "$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl" --output "$STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl"

Success criteria:
- route command survives adapter, collate, and framework metadata
- UniDriveVLACompat trains on a real route subset
- bounded steer/throttle/brake rows are exported from the shared trajectory contract
- closed-loop score is not claimed until CARLA benchmark artifact exists

Claim unlocked:
- UniDriveVLA remains compatibility until released recipe conversion and Bench2Drive scoring are documented.

Storage policy: Public configs and field-mapping notes may be committed; checkpoints, private manifests, and metric outputs stay referenced by artifact path.

### `evidence:A4-last-vla-latent-reasoning`

Source step: `A4-last-vla-latent-reasoning`

Required artifacts:
- latent token field-mapping note
- finite LaSTVLACompat action_loss log
- NAVSIM PDMS/EPDMS artifact or explicit no-claim status

Validation commands:
- run fixture finite-loss smoke with examples/NAVSIM/train_files/last_vla_compat_smoke.yaml
- run NAVSIM official evaluator with LaSTVLACompat config after the NAVSIM gate is green

Success criteria:
- latent tokens are optional and do not change the shared trajectory target
- ablation config imports and trains through manifest_dataset
- NAVSIM metric evidence exists before performance claims

Claim unlocked:
- No LaST-VLA reasoning-gain claim until latent ablation and NAVSIM artifact exist.

Storage policy: Public configs and field-mapping notes may be committed; checkpoints, private manifests, and metric outputs stay referenced by artifact path.

### `evidence:A5-wma-world-token-family`

Source step: `A5-wma-world-token-family`

Required artifacts:
- finite DriveWorldVLACompat loss on a real nuScenes manifest
- finite UniWorldVLACompat loss on a real NAVSIM/OpenScene manifest
- world-label availability notes per dataset
- CoWorld/VLAWorld finite-loss evidence after their dataset gates are green

Validation commands:
- run CPU and CUDA forward with DriveWorldVLACompat on the DWC nuScenes-mini manifest
- run UniWorldVLACompat on NAVSIM/OpenScene canonical windows before NAVSIM PDMS claims
- run CoWorldVLACompat after Waymo E2E manifest conversion is green
- run VLAWorldCompat after Bench2Drive route conversion is green

Success criteria:
- world labels are optional canonical fields with explicit availability flags
- at least one WMA variant trains on real data before first-class WMA claim
- official NAVSIM, Waymo, or Bench2Drive artifacts exist before performance claims

Claim unlocked:
- World-model compatibility is not a faithful WMA reproduction until world labels and official metrics exist.

Storage policy: Public configs and field-mapping notes may be committed; checkpoints, private manifests, and metric outputs stay referenced by artifact path.

### `evidence:A6-reasoning-vla-alpamayo`

Source step: `A6-reasoning-vla-alpamayo`

Required artifacts:
- reasoning field contract note
- finite AlpamayoReasoningCompat action_loss log
- explanation audit rubric and NAVSIM transfer artifact

Validation commands:
- run fixture finite-loss smoke with examples/NAVSIM/train_files/alpamayo_reasoning_compat_smoke.yaml
- run NAVSIM transfer after official metric gate is green

Success criteria:
- reasoning text is optional metadata for public fixtures
- trajectory target remains the same ego-frame [T, D] contract
- explanation quality is not conflated with PDMS/EPDMS

Claim unlocked:
- Reasoning gains require separate explanation audit plus official planning metrics.

Storage policy: Public configs and field-mapping notes may be committed; checkpoints, private manifests, and metric outputs stay referenced by artifact path.

## Completed Evidence Contracts

### `evidence:A8-latest-open-vla-wma-expansion`

Source step: `A8-latest-open-vla-wma-expansion`

Required artifacts:
- third-party clone audit with all newly cloned repositories and revisions
- finite public fixture action_loss for each new framework
- DWC CPU/PPU trainability artifact for the expanded framework set
- upstream-readiness report separating faithful candidates from project-page and release-stub repos
- explicit source-only rows for OpenTau, DriveFine, and DriveDreamer-Policy so they cannot be mistaken for trainable frameworks

Validation commands:
- python3 -m starVLA.tools.audit_external_vla_sources --require-clones --output-json docs/third_party_vla_sources.json --output-md docs/third_party_vla_sources.md
- KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --include-p2 --device cpu --output "$STARVLA_OUTPUT_ROOT/latest_open_vla_trainability.json"
- run the same selected framework set on DWC CPU and PPU/CUDA manifests before public real-data claims

Success criteria:
- each new framework name builds through the native StarVLA registry
- each new public config uses manifest_dataset and a dataset-native fixture
- real-data trainability is reported only when DWC artifact rows exist
- official metric and faithful SOTA claims remain blocked without upstream recipe/checkpoint/benchmark artifacts
- source-only toolchain or paper-stub repos do not increase the StarVLA trainable-framework denominator

Claim unlocked:
- This expansion proves StarVLA compatibility and trainability, not faithful SOTA reproduction, until upstream recipes and official benchmark artifacts are reviewed.

Storage policy: Public configs and field-mapping notes may be committed; checkpoints, private manifests, and metric outputs stay referenced by artifact path.

## Implementation Evidence Ledger

For local public review evidence, run the one-command bundle first:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.build_review_evidence_bundle \
  --output-dir outputs/review_evidence
```

To refresh only the algorithm-to-dataset traceability table, run:

```bash
python3 -m starVLA.tools.audit_algorithm_dataset_traceability \
  --output-json outputs/review_evidence/algorithm_dataset_traceability.json \
  --output-md outputs/review_evidence/algorithm_dataset_traceability.md
```

To refresh the runnable dataset/framework launch matrix, run:

```bash
python3 -m starVLA.tools.export_training_launch_matrix \
  --output-json outputs/review_evidence/training_launch_matrix.json \
  --output-md outputs/review_evidence/training_launch_matrix.md
```

Before interpreting the newest public-source rows as real-data trainable, run their strict DWC/PPU gate. This command covers the current 27-row latest-source slice across NAVSIM/OpenScene, nuScenes mini, Bench2Drive, nuPlan, and KITTI-360:

```bash
python3 -m starVLA.tools.run_latest_public_source_dwc_gate \
  --device auto \
  --navsim-manifest "$STARVLA_DWC_NAVSIM_MANIFEST" \
  --navsim-root "$STARVLA_DWC_NAVSIM_ROOT" \
  --nuscenes-manifest "$STARVLA_DWC_NUSCENES_MANIFEST" \
  --nuscenes-root "$STARVLA_DWC_NUSCENES_ROOT" \
  --bench2drive-manifest "$STARVLA_DWC_BENCH2DRIVE_MANIFEST" \
  --bench2drive-root "$STARVLA_DWC_BENCH2DRIVE_ROOT" \
  --nuplan-manifest "$STARVLA_DWC_NUPLAN_MANIFEST" \
  --nuplan-root "$STARVLA_DWC_NUPLAN_ROOT" \
  --kitti360-manifest "$STARVLA_DWC_KITTI360_MANIFEST" \
  --kitti360-root "$STARVLA_DWC_KITTI360_ROOT" \
  --output "$STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE"
```

For local review only, the same gate can be run on public fixtures. That artifact must not be counted as DWC real trainability:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_latest_public_source_dwc_gate \
  --allow-public-fixtures \
  --device cpu \
  --output outputs/review_evidence/latest_public_source_fixture_gate.json
```

After DWC trainability artifacts exist, resolve their manifest paths into launch-matrix env exports:

```bash
python3 -m starVLA.tools.resolve_dwc_launch_environment \
  --trainability-artifact "$STARVLA_TRAINABILITY_ARTIFACT" \
  --readiness-artifact "$STARVLA_DWC_SOTA_READINESS_JSON" \
  --dwc-audit-artifact "$STARVLA_DWC_AUDIT_ARTIFACT" \
  --output-json outputs/review_evidence/dwc_launch_environment.json \
  --output-sh outputs/review_evidence/dwc_launch_environment.sh
```

Run this after each DWC/PPU gate or official benchmark artifact is produced:

```bash
python3 -m starVLA.tools.implementation_evidence_ledger \
  --trainability-artifact "$STARVLA_TRAINABILITY_ARTIFACT" \
  --leaderboard-artifact "$STARVLA_LEADERBOARD_ARTIFACT" \
  --official-gates-artifact "$STARVLA_OFFICIAL_GATES_ARTIFACT" \
  --required-trainability-scope real_or_private_scratch \
  --output-json "$STARVLA_IMPLEMENTATION_LEDGER_JSON" \
  --output-md "$STARVLA_IMPLEMENTATION_LEDGER_MD"
```

Normalize official Waymo RFS scorer JSON before passing it to gates:

```bash
python3 -m starVLA.eval.waymo_rfs_artifact "$WAYMO_RFS_RAW_JSON" \
  --split "${WAYMO_E2E_SPLIT:-unknown}" \
  --claim-scope official \
  --output "$WAYMO_RFS_ARTIFACT"
```

Before interpreting missing SOTA rows, refresh the external official-blocker preflight:

```bash
python3 -m starVLA.tools.audit_official_blockers \
  --navsim-metrics "$NAVSIM_METRICS_ARTIFACT" \
  --waymo-rfs "$WAYMO_RFS_ARTIFACT" \
  --waymo-submission "$WAYMO_SUBMISSION_ARTIFACT" \
  --bench2drive-score "$BENCH2DRIVE_SCORE_ARTIFACT" \
  --bench2drive-control-export "$BENCH2DRIVE_CONTROL_EXPORT" \
  --output-json "$STARVLA_OFFICIAL_BLOCKERS_JSON" \
  --output-md "$STARVLA_OFFICIAL_BLOCKERS_MD"
```

Turn those blocker rows into an ordered remediation queue:

```bash
python3 -m starVLA.tools.export_official_remediation_plan \
  --official-blockers "$STARVLA_OFFICIAL_BLOCKERS_JSON" \
  --output-json "$STARVLA_OFFICIAL_REMEDIATION_JSON" \
  --output-md "$STARVLA_OFFICIAL_REMEDIATION_MD"
```

For AV2/KITTI-360 specifically, export the P2 raw-root remediation plan:

```bash
python3 -m starVLA.tools.export_p2_dataset_remediation_plan \
  --dwc-audit "$STARVLA_DWC_AUDIT_ARTIFACT" \
  --output-json "$STARVLA_P2_REMEDIATION_JSON" \
  --output-md "$STARVLA_P2_REMEDIATION_MD"
```

If the real-data proof spans multiple dataset or third-party expansion artifacts, group them into one trainability index before running the readiness audits:

```bash
python3 -m starVLA.tools.build_trainability_artifact_index \
  --trainability-artifact "$STARVLA_REAL_P0_P1_TRAINABILITY" \
  --trainability-artifact "$STARVLA_REAL_NAVSIM_TRAINABILITY" \
  --trainability-artifact "$STARVLA_REAL_NUPLAN_TRAINABILITY" \
  --trainability-artifact "$STARVLA_REAL_PANDASET_TRAINABILITY" \
  --trainability-artifact "$STARVLA_THIRD_PARTY_NAVSIM_CPU_TRAINABILITY" \
  --trainability-artifact "$STARVLA_THIRD_PARTY_NAVSIM_CUDA_TRAINABILITY" \
  --trainability-artifact "$STARVLA_THIRD_PARTY_NUSCENES_CPU_TRAINABILITY" \
  --trainability-artifact "$STARVLA_THIRD_PARTY_NUSCENES_CUDA_TRAINABILITY" \
  --trainability-artifact "$STARVLA_THIRD_PARTY_BENCH2DRIVE_CPU_TRAINABILITY" \
  --trainability-artifact "$STARVLA_THIRD_PARTY_BENCH2DRIVE_CUDA_TRAINABILITY" \
  --trainability-artifact "$STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE" \
  --require-exists \
  --description "strict DWC real-manifest plus third-party VLA expansion artifacts" \
  --output "$STARVLA_TRAINABILITY_ARTIFACT"
```

Then build the dataset x algorithm x metric SOTA-readiness matrix:

```bash
python3 -m starVLA.tools.audit_dwc_sota_readiness \
  --trainability-artifact "$STARVLA_TRAINABILITY_ARTIFACT" \
  --leaderboard-artifact "$STARVLA_LEADERBOARD_ARTIFACT" \
  --official-gates-artifact "$STARVLA_OFFICIAL_GATES_ARTIFACT" \
  --dwc-audit-artifact "$STARVLA_DWC_AUDIT_ARTIFACT" \
  --official-blockers-artifact "$STARVLA_OFFICIAL_BLOCKERS_JSON" \
  --required-trainability-scope real_or_private_scratch \
  --output-json "$STARVLA_DWC_SOTA_READINESS_JSON" \
  --output-md "$STARVLA_DWC_SOTA_READINESS_MD"
```

Finally bind the readiness/remediation evidence back to each algorithm entry:

```bash
python3 -m starVLA.tools.export_algorithm_promotion_plan \
  --sota-readiness "$STARVLA_DWC_SOTA_READINESS_JSON" \
  --official-remediation "$STARVLA_OFFICIAL_REMEDIATION_JSON" \
  --output-json "$STARVLA_ALGORITHM_PROMOTION_JSON" \
  --output-md "$STARVLA_ALGORITHM_PROMOTION_MD"
```

Export per-framework reproduction review dossiers before filling any artifact overrides. The generated template is conservative and must remain planned/pending until a reviewer has verified the upstream recipe, metric artifact, license note, and claim level:

```bash
python3 -m starVLA.tools.export_reproduction_review_dossier \
  --output-dir "${STARVLA_REPRODUCTION_DOSSIER_DIR:-docs/reproductions}" \
  --output-json "${STARVLA_REPRODUCTION_DOSSIER_JSON:-docs/reproductions/reproduction_review_dossier.json}"
```

After one framework has a reviewed upstream revision, recipe doc, official metric artifact, and license note, build a single-row verified candidate bundle. This writes the verified recipe, override, validation, registry, strict matrix, fidelity audit, and optional DWC confirmation without promoting unrelated algorithms:

```bash
python3 -m starVLA.tools.build_reproduction_candidate_bundle \
  --framework "$STARVLA_REPRODUCTION_FRAMEWORK" \
  --output-dir "$STARVLA_REPRODUCTION_CANDIDATE_DIR" \
  --repo-root "$STARVLA_REPO" \
  --upstream-revision "$STARVLA_UPSTREAM_REVISION" \
  --recipe-doc "$STARVLA_REPRODUCTION_RECIPE_DOC" \
  --official-metric-artifact "$STARVLA_OFFICIAL_METRIC_ARTIFACT" \
  --license-note "$STARVLA_LICENSE_NOTE" \
  --config-mapping "$STARVLA_REPRODUCTION_CONFIG" \
  --sota-readiness "$STARVLA_DWC_SOTA_READINESS_JSON" \
  --launch-environment "$STARVLA_DWC_LAUNCH_ENV_JSON" \
  --algorithm-promotion "$STARVLA_ALGORITHM_PROMOTION_JSON" \
  --official-gates "$STARVLA_OFFICIAL_GATES_ARTIFACT" \
  --leaderboard "$STARVLA_LEADERBOARD_ARTIFACT" \
  --goal-readiness "$STARVLA_GOAL_READINESS_JSON" \
  --p2-pretraining-trainability "$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY"
```

Validate reproduction artifact overrides before feeding them into the registry. Use `--require-ready` only when every row in the supplied overrides must be fully verified for a release claim:

```bash
python3 -m starVLA.tools.validate_reproduction_artifact_overrides \
  --overrides "$STARVLA_REPRODUCTION_ARTIFACT_OVERRIDES_JSON" \
  --output-json "$STARVLA_REPRODUCTION_ARTIFACT_OVERRIDES_VALIDATION_JSON" \
  --output-md "$STARVLA_REPRODUCTION_ARTIFACT_OVERRIDES_VALIDATION_MD"
```

Export the reproduction artifact registry. The default registry is planned/pending only; use overrides only for framework rows whose upstream revision, recipe, checkpoint/metric artifact, license note, and claim review are actually verified:

```bash
python3 -m starVLA.tools.export_reproduction_artifact_registry \
  --overrides "$STARVLA_REPRODUCTION_ARTIFACT_OVERRIDES_JSON" \
  --output-json "$STARVLA_REPRODUCTION_ARTIFACT_REGISTRY_JSON" \
  --output-md "$STARVLA_REPRODUCTION_ARTIFACT_REGISTRY_MD"
```

Then export the strict standard-SOTA training matrix. This is the surface to inspect before claiming that a trainable compatibility row is a faithful SOTA reproduction:

```bash
python3 -m starVLA.tools.export_sota_training_matrix \
  --sota-readiness "$STARVLA_DWC_SOTA_READINESS_JSON" \
  --launch-environment "$STARVLA_DWC_LAUNCH_ENV_JSON" \
  --algorithm-promotion "$STARVLA_ALGORITHM_PROMOTION_JSON" \
  --artifact-registry "$STARVLA_REPRODUCTION_ARTIFACT_REGISTRY_JSON" \
  --output-json "$STARVLA_SOTA_TRAINING_MATRIX_JSON" \
  --output-md "$STARVLA_SOTA_TRAINING_MATRIX_MD"
```

Audit faithful reproduction evidence before changing any compatibility row into a SOTA claim:

```bash
python3 -m starVLA.tools.audit_reproduction_fidelity \
  --sota-training-matrix "$STARVLA_SOTA_TRAINING_MATRIX_JSON" \
  --official-gates "$STARVLA_OFFICIAL_GATES_ARTIFACT" \
  --artifact-registry "$STARVLA_REPRODUCTION_ARTIFACT_REGISTRY_JSON" \
  --output-json "$STARVLA_REPRODUCTION_FIDELITY_JSON" \
  --output-md "$STARVLA_REPRODUCTION_FIDELITY_MD"
```

Use the ledger, SOTA-readiness matrix, and strict SOTA training matrix as the cross-dataset readiness surfaces. They keep finite-loss trainability, algorithm traceability, official metric readiness, horizontal comparison status, and pending SOTA claim boundaries separate.

Refresh the objective-level audit with all current review evidence before asking for final review:

```bash
python3 -m starVLA.tools.audit_drive_goal_readiness \
  --review-state "$STARVLA_REVIEW_STATE_JSON" \
  --sota-training-matrix "$STARVLA_SOTA_TRAINING_MATRIX_JSON" \
  --implementation-ledger "$STARVLA_IMPLEMENTATION_LEDGER_JSON" \
  --p2-pretraining-trainability "$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY" \
  --output "$STARVLA_GOAL_READINESS_JSON"
```

Run the final DWC confirmation gate before any public claim that every standard SOTA row is trainable and horizontally comparable:

```bash
python3 -m starVLA.tools.confirm_dwc_sota_suite \
  --sota-training-matrix "$STARVLA_SOTA_TRAINING_MATRIX_JSON" \
  --leaderboard "$STARVLA_LEADERBOARD_ARTIFACT" \
  --official-gates "$STARVLA_OFFICIAL_GATES_ARTIFACT" \
  --reproduction-fidelity "$STARVLA_REPRODUCTION_FIDELITY_JSON" \
  --goal-readiness "$STARVLA_GOAL_READINESS_JSON" \
  --p2-pretraining-trainability "$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY" \
  --output-json "$STARVLA_DWC_SOTA_SUITE_CONFIRMATION_JSON" \
  --output-md "$STARVLA_DWC_SOTA_SUITE_CONFIRMATION_MD"
```

## Backlog

Dataset gates:
- G5-pandaset-py123d-one-scene
- G6-py123d-p2-batch-fixtures

Algorithm steps:
- A7-emerging-2026-review-backlog

Evidence contracts:
- evidence:G5-pandaset-py123d-one-scene
- evidence:G6-py123d-p2-batch-fixtures
- evidence:A7-emerging-2026-review-backlog
