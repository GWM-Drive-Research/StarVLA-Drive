"""Concrete execution queue for StarVLA-Drive trainability gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class GateExecutionStep:
    step_id: str
    gate_id: str
    priority: str
    purpose: str
    command_template: tuple[str, ...]
    expected_artifacts: tuple[str, ...]
    done_check: tuple[str, ...]
    unblock_next: tuple[str, ...]
    status: str


GATE_EXECUTION_QUEUE: tuple[GateExecutionStep, ...] = (
    GateExecutionStep(
        step_id="G0-public-fixture-trainability",
        gate_id="public-fixture-trainability",
        priority="P0",
        purpose="Prove every public non-private autonomous-driving fixture is trainable without DWC.",
        command_template=(
            "python3 -m starVLA.tools.validate_manifest examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl "
            "examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl "
            "examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl "
            "examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl "
            "examples/Argoverse2/fixtures/manifest_smoke/manifest.jsonl "
            "examples/nuPlan/fixtures/manifest_smoke/manifest.jsonl "
            "examples/KITTI360/fixtures/manifest_smoke/manifest.jsonl "
            "examples/PandaSet/fixtures/manifest_smoke/manifest.jsonl",
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.training.test_manifest_train_smoke",
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest tests.model.test_algorithm_registry",
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke "
            "--include-p2 --device cpu --output \"$STARVLA_DWC_WORKDIR/public-fixture-trainability.json\"",
            "python3 -m starVLA.eval.unified_leaderboard "
            "--output-dir \"$STARVLA_DWC_WORKDIR/public-fixture-eval\"",
            "python3 -m starVLA.eval.official_benchmark_gates "
            "--output-json \"$STARVLA_DWC_WORKDIR/official-benchmark-gates.json\" "
            "--output-md \"$STARVLA_DWC_WORKDIR/official-benchmark-gates.md\"",
            "python3 -m starVLA.tools.audit_training_eval_coverage "
            "--trainability-artifact \"$STARVLA_DWC_WORKDIR/public-fixture-trainability.json\" "
            "--leaderboard-artifact \"$STARVLA_DWC_WORKDIR/public-fixture-eval/leaderboard.json\" "
            "--official-gates-artifact \"$STARVLA_DWC_WORKDIR/official-benchmark-gates.json\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/training_eval_coverage.json\" "
            "--output-md \"$STARVLA_DWC_WORKDIR/training_eval_coverage.md\"",
        ),
        expected_artifacts=(
            "manifest validation JSON with no issues for every public P0/P1/P2 fixture",
            "finite action_loss evidence for each fixture smoke config",
            "framework registry build evidence for every reproduction smoke entry",
            "standard trainability JSON with finite loss, backward, and parameter-update rows for P0/P1/P2 fixtures",
            "unified leaderboard JSON/Markdown for NAVSIM, nuScenes, Waymo E2E, and Bench2Drive smoke gates",
            "official benchmark gate JSON/Markdown marking official metrics as pending until benchmark artifacts exist",
            "training/eval coverage JSON/Markdown proving every planned reproduction framework "
            "has trainability evidence",
        ),
        done_check=(
            "all public fixture manifests validate",
            "manifest_dataset returns one batch per fixture",
            "registered baseline, VLA, diffusion, WMA, and reasoning frameworks return finite loss",
            "standard trainability smoke reports loss/backward/parameter update for P0/P1/P2 public fixture rows",
            "cross-dataset eval rows share one schema and preserve smoke-vs-official claim levels",
            "official metric claim gates are explicit and cannot be promoted by fixture-only artifacts",
            "coverage report has no missing_reproduction_frameworks and keeps official metrics "
            "pending unless artifacts exist",
        ),
        unblock_next=("dwc-nuscenes-mini-raw", "dwc-navsim-official", "dwc-waymo-e2e-shard"),
        status="implemented_dwc_cpu_cuda_smoke_passed",
    ),
    GateExecutionStep(
        step_id="G1-nuscenes-mini-raw-ppu",
        gate_id="dwc-nuscenes-mini-raw",
        priority="P0",
        purpose="Use mounted nuScenes mini tables to prove the canonical contract trains on real data.",
        command_template=(
            "python3 -m starVLA.tools.build_nuscenes_manifest --data-root \"$DWC_NUSCENES_ROOT\" "
            "--output-dir \"$STARVLA_DWC_WORKDIR/nuscenes-mini\" --version v1.0-mini --split mini_train "
            "--camera-channel CAM_FRONT --action-horizon 3 --action-dim 6 --limit 2 --overwrite",
            "python3 -m starVLA.tools.validate_manifest \"$STARVLA_DWC_WORKDIR/nuscenes-mini/manifest.jsonl\"",
            "python3 -m starVLA.tools.run_trainability_smoke --device auto "
            "--case nuscenes_fixture --framework QwenDrivingTrajectory --framework DriveWorldVLACompat "
            "--nuscenes-manifest \"$STARVLA_DWC_WORKDIR/nuscenes-mini/manifest.jsonl\" "
            "--nuscenes-root \"$STARVLA_DWC_WORKDIR/nuscenes-mini\" "
            "--output \"$STARVLA_DWC_WORKDIR/nuscenes-mini/trainability_smoke.json\"",
        ),
        expected_artifacts=(
            "$STARVLA_DWC_WORKDIR/nuscenes-mini/manifest.jsonl",
            "$STARVLA_DWC_WORKDIR/nuscenes-mini/windows/*.json",
            "finite CPU/CUDA trainability JSON for QwenDrivingTrajectory and DriveWorldVLACompat",
        ),
        done_check=(
            "manifest has no missing images or private committed paths",
            "generated windows have ego-frame [T, 6] trajectory targets",
            "CPU and PPU/CUDA losses, backward pass, and parameter updates are finite",
        ),
        unblock_next=("dwc-waymo-e2e-shard", "baseline-direct-vla", "wma-reasoning-vla"),
        status="passed_tiny_gate",
    ),
    GateExecutionStep(
        step_id="G2-navsim-official-metric",
        gate_id="dwc-navsim-official",
        priority="P0",
        purpose="Run the first official planning metric gate before any NAVSIM reproduction claim.",
        command_template=(
            "python3 -m starVLA.tools.prepare_navsim_openscene_layout "
            "--source-root \"$DWC_OPENSCENE_ROOT\" "
            "--output-root \"$DWC_OPENSCENE_LAYOUT_ROOT\" "
            "--overwrite "
            "--output \"$STARVLA_DWC_WORKDIR/navsim-official/openscene_layout.json\"",
            "python3 -m starVLA.tools.navsim_eval_env_preflight "
            "--devkit-root \"$NAVSIM_DEVKIT_ROOT\" "
            "--env-root \"$NAVSIM_EVAL_ENV_ROOT\" "
            "--env-python \"$NAVSIM_EVAL_PYTHON\" "
            "--micromamba \"$MICROMAMBA\" "
            "--output \"$STARVLA_DWC_WORKDIR/navsim-official/eval_env_preflight.json\"",
            "python3 -m starVLA.tools.navsim_official_preflight "
            "--dataset-root \"$DWC_OPENSCENE_LAYOUT_ROOT\" "
            "--devkit-root \"$NAVSIM_DEVKIT_ROOT\" "
            "--eval-python \"$NAVSIM_EVAL_PYTHON\" "
            "--package-root \"$STARVLA_REPO\" "
            "--metric-cache \"$NAVSIM_METRIC_CACHE\" "
            "--nuplan-maps-root \"$NUPLAN_MAPS_ROOT\" "
            "--output-dir \"$STARVLA_DWC_WORKDIR/navsim-official\" "
            "--starvla-agent-config \"$STARVLA_REPO/examples/NAVSIM/train_files/pdm_style_smoke.yaml\" "
            "--install-agent-config --overwrite-agent-config "
            "--output \"$STARVLA_DWC_WORKDIR/navsim-official/preflight.json\"",
            "cd \"$NAVSIM_DEVKIT_ROOT\" && OPENSCENE_DATA_ROOT=\"$DWC_OPENSCENE_LAYOUT_ROOT\" "
            "NAVSIM_DEVKIT_ROOT=\"$NAVSIM_DEVKIT_ROOT\" NUPLAN_MAPS_ROOT=\"$NUPLAN_MAPS_ROOT\" "
            "PYTHONPATH=\"$NAVSIM_DEVKIT_ROOT\" \"$NAVSIM_EVAL_PYTHON\" "
            "navsim/planning/script/run_metric_caching.py train_test_split=navhard_two_stage "
            "train_test_split.scene_filter.max_scenes=2 "
            "metric_cache_path=\"$STARVLA_DWC_WORKDIR/navsim/metric_cache_smoke\" "
            "worker=single_machine_thread_pool worker.use_process_pool=true "
            "worker.max_workers=\"${NAVSIM_METRIC_CACHE_WORKERS:-8}\" force_feature_computation=false",
            "cd \"$NAVSIM_DEVKIT_ROOT\" && OPENSCENE_DATA_ROOT=\"$DWC_OPENSCENE_LAYOUT_ROOT\" "
            "NAVSIM_DEVKIT_ROOT=\"$NAVSIM_DEVKIT_ROOT\" NUPLAN_MAPS_ROOT=\"$NUPLAN_MAPS_ROOT\" "
            "PYTHONPATH=\"$NAVSIM_DEVKIT_ROOT\" \"$NAVSIM_EVAL_PYTHON\" "
            "navsim/planning/script/run_metric_caching.py train_test_split=navhard_two_stage "
            "metric_cache_path=\"$NAVSIM_METRIC_CACHE\" "
            "worker=single_machine_thread_pool worker.use_process_pool=true "
            "worker.max_workers=\"${NAVSIM_METRIC_CACHE_WORKERS:-8}\" force_feature_computation=false",
            "python3 -m starVLA.tools.install_navsim_agent_config --devkit-root \"$NAVSIM_DEVKIT_ROOT\" "
            "--source-config examples/NAVSIM/eval_files/starvla_navsim_agent.yaml --overwrite",
            "cd \"$NAVSIM_DEVKIT_ROOT\" && OPENSCENE_DATA_ROOT=\"$DWC_OPENSCENE_LAYOUT_ROOT\" "
            "NAVSIM_DEVKIT_ROOT=\"$NAVSIM_DEVKIT_ROOT\" NUPLAN_MAPS_ROOT=\"$NUPLAN_MAPS_ROOT\" "
            "PYTHONPATH=\"$NAVSIM_DEVKIT_ROOT:$STARVLA_REPO\" "
            "STARVLA_NAVSIM_AGENT_CONFIG=\"$STARVLA_REPO/examples/NAVSIM/train_files/pdm_style_smoke.yaml\" "
            "\"$NAVSIM_EVAL_PYTHON\" navsim/planning/script/run_pdm_score.py agent=starvla_navsim_agent "
            "experiment_name=starvla_navsim_eval train_test_split=navhard_two_stage "
            "metric_cache_path=\"$NAVSIM_METRIC_CACHE\" worker=sequential",
            "cd \"$STARVLA_REPO\" && \"${STARVLA_PYTHON}\" -m starVLA.eval.navsim_score_artifact "
            "\"$NAVSIM_SCORE_CSV\" --split navhard_two_stage --claim-scope official "
            "--output \"$NAVSIM_METRICS_ARTIFACT\"",
            "cd \"$STARVLA_REPO\" && \"${STARVLA_PYTHON}\" -m starVLA.eval.official_benchmark_gates "
            "--navsim-metrics \"$NAVSIM_METRICS_ARTIFACT\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/navsim-official-gate.json\" "
            "--output-md \"$STARVLA_DWC_WORKDIR/navsim-official-gate.md\"",
        ),
        expected_artifacts=(
            "NAVSIM official OpenScene symlink-layout JSON with OPENSCENE_DATA_ROOT pointing at scratch output",
            "NAVSIM eval-environment preflight JSON with Python 3.9 and nuplan dependency status",
            "NAVSIM official preflight JSON with extracted-layout, devkit, metric-cache, "
            "runtime-dependency, and command-template status",
            "NAVSIM metric-cache smoke metadata for a capped navhard_two_stage cache",
            "NAVSIM full metric-cache build command and metadata artifact when metadata is missing",
            "installed Hydra agent config in the NAVSIM devkit",
            "NAVSIM scorer CSV converted into a StarVLA metrics artifact",
            "NAVSIM metrics artifact containing PDMS/EPDMS fields",
            "official benchmark gate JSON with NAVSIM official_claim_ready=true",
            "recorded command log with dataset split and checkpoint/config metadata",
        ),
        done_check=(
            "OpenScene layout shim maps unpacked trainval/test/private folders to official navsim_logs and sensor_blobs",
            "NAVSIM eval environment has Python 3.9 and imports hydra, omegaconf, nuplan, and navsim",
            "preflight status is ready before run_pdm_score.py is launched",
            "blocked preflight issues identify the exact missing prerequisite",
            "missing metric-cache metadata produces a run_metric_caching.py command with explicit cache path",
            "metric-cache commands use a local process pool and force_feature_computation=false for resumable runs",
            "capped official metric-cache smoke completes before launching full cache or scoring",
            "missing NAVSIM runtime modules are reported before metric caching or scoring is launched",
            "official devkit imports StarVLANAVSIMAgent",
            "run_pdm_score.py exits successfully",
            "score CSV is converted with claim_scope=official only for full split scoring",
            "NAVSIM official score conversion rejects tiny/capped CSVs with fewer than 100 valid rows",
            "PDMS/EPDMS artifact path is documented before any metric claim",
            "official benchmark gate promotes only the NAVSIM row to official_reproduction",
        ),
        unblock_next=(
            "DrivingPDMPlanner official claim",
            "DrivingTransFuserPlanner official claim",
            "LaSTVLACompat NAVSIM gate",
        ),
        status="official_metric_gate_passed_for_dwc_reference_run",
    ),
    GateExecutionStep(
        step_id="G3-waymo-e2e-shard-conversion",
        gate_id="dwc-waymo-e2e-shard",
        priority="P1",
        purpose=(
            "Convert one mounted Waymo E2E shard into canonical records and train "
            "diffusion/world-token smoke models."
        ),
        command_template=(
            "python3 -m starVLA.tools.probe_tfrecord \"$DWC_WAYMO_E2E_ROOT/<shard>.tfrecord-*\" --limit 2",
            "python3 -m starVLA.tools.audit_dwc_gate_inputs --waymo-root \"$DWC_WAYMO_E2E_ROOT\"",
            "python3 -m starVLA.tools.build_waymo_e2e_manifest "
            "--tfrecord \"$DWC_WAYMO_E2E_ROOT/<train-shard>.tfrecord-*\" "
            "--output-dir \"$STARVLA_DWC_WORKDIR/waymo-e2e/manifest\" "
            "--action-horizon 3 --action-dim 6 --limit 2 --overwrite",
            "python3 -m starVLA.tools.run_trainability_smoke --device auto "
            "--case waymo_e2e_fixture --framework DiffusionLTFPlanner --framework CoWorldVLACompat "
            "--waymo-e2e-manifest \"$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl\" "
            "--waymo-e2e-root \"$STARVLA_DWC_WORKDIR/waymo-e2e/manifest\" "
            "--output \"$STARVLA_DWC_WORKDIR/waymo-e2e/trainability_smoke.json\"",
            "python3 -m starVLA.eval.waymo_e2e_export "
            "--manifest \"$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl\" "
            "--output \"$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_predictions.jsonl\" "
            "--format jsonl --method-name starvla_waymo_e2e_smoke --overwrite",
            "python3 -m starVLA.eval.waymo_e2e_export "
            "--manifest \"$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl\" "
            "--output \"$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.bin\" "
            "--format pb --sdk-path \"$WAYMO_OPEN_DATASET_SDK_PATH\" "
            "--method-name starvla_waymo_e2e_smoke --overwrite",
            "cd \"$STARVLA_REPO\" && \"${STARVLA_PYTHON}\" -m starVLA.eval.official_benchmark_gates "
            "--waymo-submission \"$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.json\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/waymo-e2e/official-benchmark-gates.json\" "
            "--output-md \"$STARVLA_DWC_WORKDIR/waymo-e2e/official-benchmark-gates.md\"",
        ),
        expected_artifacts=(
            "TFRecord framing probe JSON",
            "$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl",
            "finite trainability JSON for DiffusionLTFPlanner and CoWorldVLACompat",
            "Waymo challenge-shaped prediction/export smoke artifact",
            "optional Waymo official protobuf artifact when SDK is available",
            "official benchmark gate artifact marking Waymo submission-ready but RFS-pending",
        ),
        done_check=(
            "one mounted shard converts into at least one canonical window",
            "audit reports train/val shards and Waymo parser dependencies before conversion claims",
            "scenario id, camera paths, ego history, route/language metadata, and trajectory targets "
            "are present when available",
            "manifest validates and DiffusionLTFPlanner returns finite CPU/CUDA action_loss with parameter updates",
            "prediction export schema is challenge-shaped before any RFS claim",
            "protobuf writer validates in an SDK runtime before any official submission claim",
            "official benchmark gate stays pending until an RFS score artifact is supplied",
        ),
        unblock_next=("waymo-diffusion-export", "CoWorldVLACompat Waymo trainability", "Waymo RFS packaging"),
        status="passed_tiny_gate_export_smoke_passed_proto_writer_implemented",
    ),
    GateExecutionStep(
        step_id="G4-bench2drive-route-conversion",
        gate_id="dwc-bench2drive-route",
        priority="P1",
        purpose="Extract one small Bench2Drive route package and prove route/measurement fields train.",
        command_template=(
            "python3 -m starVLA.tools.probe_archive \"$DWC_BENCH2DRIVE_PACKAGE_ROOT/<route-package>.tar*\" --limit 80",
            "python3 -m starVLA.tools.build_bench2drive_manifest --archive \"$DWC_BENCH2DRIVE_ROUTE_ARCHIVE\" "
            "--output-dir \"$STARVLA_DWC_WORKDIR/bench2drive/manifest\" --camera-folder rgb_front "
            "--camera-name front --action-horizon 3 --action-dim 6 --limit 2 --overwrite",
            "python3 -m starVLA.tools.validate_manifest \"$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl\"",
            "python3 -m starVLA.tools.run_trainability_smoke --device auto "
            "--case bench2drive_fixture --framework UniDriveVLACompat --framework VLAWorldCompat "
            "--bench2drive-manifest \"$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl\" "
            "--bench2drive-root \"$STARVLA_DWC_WORKDIR/bench2drive/manifest\" "
            "--output \"$STARVLA_DWC_WORKDIR/bench2drive/manifest/trainability_smoke.json\"",
            "python3 -m starVLA.eval.bench2drive_eval export-control-jsonl "
            "\"$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl\" "
            "--output \"$STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl\" "
            "--model-name starvla_bench2drive_bridge",
            "python3 -m starVLA.eval.bench2drive_eval validate-control-jsonl "
            "\"$STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl\"",
        ),
        expected_artifacts=(
            "archive member probe JSON",
            "$STARVLA_DWC_WORKDIR/bench2drive/records.jsonl",
            "$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl",
            "finite trainability JSON for UniDriveVLACompat and VLAWorldCompat",
            "$STARVLA_DWC_WORKDIR/bench2drive/manifest/control_export.jsonl",
        ),
        done_check=(
            "route command survives adapter, collate, and framework input metadata",
            "manifest validates with camera paths and ego-frame trajectory targets",
            "UniDriveVLACompat returns finite CPU/CUDA action_loss with backward pass and parameter update",
            "control export JSONL validates bounded steer/throttle/brake rows for the CARLA bridge",
            "official Bench2Drive score remains separate from control-export validation",
        ),
        unblock_next=("bench2drive-closed-loop", "UniDriveVLACompat trainability", "VLAWorldCompat trainability"),
        status="passed_tiny_gate",
    ),
    GateExecutionStep(
        step_id="G5-pandaset-py123d-one-scene",
        gate_id="dwc-pandaset-py123d",
        priority="P2",
        purpose="Probe one PandaSet scene through py123d or a native row export without importing py123d in training.",
        command_template=(
            "PYTHONPATH=\"$STARVLA_REPO\" \"$PY123D_PYTHON\" -m starVLA.tools.build_py123d_manifest "
            "--dataset pandaset --data-root \"$DWC_PANDASET_ROOT\" "
            "--output-dir \"$STARVLA_DWC_WORKDIR/pandaset\" --split pandaset_train "
            "--log-name <log> --limit 2 --action-horizon 3 --action-dim 6 --overwrite",
            "python3 -m starVLA.tools.validate_manifest \"$STARVLA_DWC_WORKDIR/pandaset/manifest/manifest.jsonl\"",
            "run CPU and CUDA forward with DrivingTrajectorySmoke and DriveWorldVLACompat",
        ),
        expected_artifacts=(
            "$STARVLA_DWC_WORKDIR/pandaset/manifest/manifest.jsonl",
            "$STARVLA_DWC_WORKDIR/pandaset/build_summary.json",
            "availability notes for camera, lidar, annotations, and optional world targets",
            "finite loss log for DrivingTrajectorySmoke or DriveWorldVLACompat",
        ),
        done_check=(
            "one PandaSet scene produces canonical camera and trajectory records",
            "optional lidar/world fields are represented through availability flags instead of required fields",
            "training runtime imports no py123d module",
            "finite action_loss proves manifest_dataset trainability",
        ),
        unblock_next=("p2-py123d-expansion", "DriveWorldVLACompat world-target pretraining fixtures"),
        status="passed_py123d_tiny_gate",
    ),
    GateExecutionStep(
        step_id="G6-py123d-p2-batch-fixtures",
        gate_id="dwc-p2-py123d-batch",
        priority="P2",
        purpose="Keep P2 datasets visible while py123d remains outside the training runtime.",
        command_template=(
            "PY123D_PYTHON=<python-with-py123d> export one StarVLA record JSONL per selected P2 dataset",
            "python3 -m starVLA.tools.build_manifest_from_records --dataset <dataset> --input-jsonl <records.jsonl> "
            "--output-dir \"$STARVLA_DWC_WORKDIR/<dataset>/manifest\" --action-horizon 3 --action-dim 6 --overwrite",
            "python3 -m starVLA.tools.validate_manifest \"$STARVLA_DWC_WORKDIR/<dataset>/manifest/manifest.jsonl\"",
        ),
        expected_artifacts=(
            "one tiny row fixture or private scratch record JSONL for each approved P2 dataset",
            "validated manifest per approved P2 dataset",
            "availability-flag notes for missing map, lidar, language, or world labels",
        ),
        done_check=(
            "py123d imports only in the selected conversion environment",
            "training imports no py123d module",
            "every promoted P2 dataset has finite action_loss or stays explicit backlog",
        ),
        unblock_next=("p2-py123d-expansion",),
        status="review_scoped_backlog",
    ),
)


def execution_step_ids(entries: Iterable[GateExecutionStep] = GATE_EXECUTION_QUEUE) -> tuple[str, ...]:
    return tuple(entry.step_id for entry in entries)


def gate_ids(entries: Iterable[GateExecutionStep] = GATE_EXECUTION_QUEUE) -> tuple[str, ...]:
    return tuple(entry.gate_id for entry in entries)


def markdown_table(entries: Iterable[GateExecutionStep] = GATE_EXECUTION_QUEUE) -> str:
    rows = [
        "| Step | Gate | Priority | Purpose | Status | Done Check | Unblocks |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        done_check = "<br>".join(entry.done_check)
        unblock_next = "<br>".join(f"`{item}`" for item in entry.unblock_next)
        rows.append(
            "| "
            f"`{entry.step_id}` | "
            f"`{entry.gate_id}` | "
            f"{entry.priority} | "
            f"{entry.purpose} | "
            f"{entry.status} | "
            f"{done_check} | "
            f"{unblock_next} |"
        )
    return "\n".join(rows)
