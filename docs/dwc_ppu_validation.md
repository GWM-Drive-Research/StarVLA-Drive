# DWC And PPU Validation Runbook

This runbook defines the private-environment gate for StarVLA native
autonomous-driving work. Public fixtures remain the default path for community
users. DWC and PPU are used only to prove the same canonical contract works on
real mounted datasets and real accelerators.

## Boundary

- Do not commit concrete DWC, CPFS, NFS, or personal paths in configs,
  manifests, fixtures, or reusable code.
- Inject private roots through environment variables or ignored local override
  files.
- Convert every raw dataset into `CanonicalDrivingWindow + manifest` before
  training or evaluation.
- Keep `py123d` optional. Training code must run without importing it.
- Probe fixed small roots and tiny sample counts. Do not scan broad shared
  mounts.

## Current Evidence Snapshot

The latest public-source expansion now includes Xiaomi, Li Auto, university,
and broader open VLA/WMA sources. Current status is:

- Public fixture smokes cover all 82 planned reproduction frameworks.
- The existing combined DWC/PPU artifacts cover 81/82 planned frameworks.
- The latest public-source strict DWC gate is the canonical gate for 27
  framework rows across NAVSIM/OpenScene, nuScenes mini, Bench2Drive, and
  KITTI-360. Public fixture execution is green, but it is not real DWC
  trainability evidence.
- Verified DWC/PPU CPU+accelerator artifacts now cover the latest real-data
  slices for nuScenes mini, NAVSIM trainval, and Bench2Drive route archives.
  Those artifacts include 20 nuScenes framework-device rows, 16 NAVSIM rows,
  and 10 Bench2Drive rows, all with status `pass`.
- The newest SimScale/RAD-2/DVGT-2 DWC refresh is recorded as the private
  scratch artifact `simscale_rad2_dvgt2_trainability_cpu_cuda.json`, with 6/6
  CPU+PPU rows passing on NAVSIM trainval and nuScenes mini.
- The CoWVLA source-boundary refresh is recorded as the private scratch
  artifact `cowvla_trainability_cpu_cuda.json`, with 2/2 CPU+PPU rows passing
  on the NAVSIM trainval canonical manifest.
- The P2 raw-root audit artifact `dwc_gate_inputs_p2_20260526_v2.json` records
  the current DWC blocker for AV2 and KITTI-360 without committing private
  paths: AV2 has 3 candidate roots and KITTI-360 has 8 candidate roots, but
  both report `standard_root_found=false`,
  `trajectory_action_ready_candidates=0`, and
  `blocked_reason=only_pretraining_or_nonstandard_candidates_found`.
- A second targeted DWC structure probe,
  `dwc_known_candidate_structure_probe_20260526.json`, inspected the 6 known
  AV2/KITTI-360 candidate roots directly. All 6 roots exist, but it found
  0 AV2 standard sensor roots, 0 KITTI-360 standard raw roots, and 0 KITTI-360
  partial raw roots. This confirms the remaining blocker is missing standard
  raw-layout data, not a StarVLA manifest or model wiring issue.
- The current DWC-pending subset is only `R3DPACompat`. DWC currently exposes
  KITTI-360 fallback/pretraining data, and that pretraining-only smoke passes,
  but it does not count as a standard trajectory-action KITTI-360/R3DPA gate.
- The newly cloned DeepSight/GSDrive/OneDrive/AutoDrive-P3/Drive My Way/
  DynFlowDrive/MindDriver/MeanFuser/doScenes/HERMES++ batch has passed real DWC
  CPU+PPU/CUDA trainability on canonical manifests. R3DPA still requires the
  strict KITTI-360 row below with a standard private manifest path before a
  real trajectory-action trainability claim.
- OpenTau, DriveFine, and DriveDreamer-Policy remain source-audit-only rows and
  do not change the trainable-framework denominator.

## Required Environment Variables

```bash
export STARVLA_PPU_HOST=<ssh-host-with-dwc-and-ppu>
export DWC_DATA_ROOT=<mounted-dwc-dataset-root>
export DWC_NUSCENES_ROOT=<mounted-nuscenes-root>
export DWC_OPENSCENE_ROOT=<mounted-openscene-or-navsim-root>
export DWC_NAVSIM_TRAINVAL_LOG_ROOT=<mounted-navsim-trainval-log-root>
export DWC_NAVSIM_TRAINVAL_SENSOR_ROOT=<mounted-navsim-trainval-sensor-root>
export DWC_OPENSCENE_LAYOUT_ROOT=<scratch-official-openscene-layout-root>
export DWC_OPENSCENE_PACKAGE_ROOT=<mounted-openscene-package-root>
export DWC_WAYMO_E2E_ROOT=<mounted-waymo-e2e-root>
export DWC_WAYMO_E2E_TRAIN_SHARD=<one-waymo-e2e-train-tfrecord-shard>
export DWC_BENCH2DRIVE_PACKAGE_ROOT=<mounted-bench2drive-package-root>
export DWC_BENCH2DRIVE_ROUTE_ARCHIVE=<one-bench2drive-route-tarball>
export DWC_PANDASET_ROOT=<mounted-pandaset-root>
export DWC_AV2_ROOT=<mounted-argoverse2-root>
export DWC_AV2_SEARCH_ROOT=<bounded-root-to-search-for-av2-candidates>
export DWC_AV2_PRETRAINING_CANDIDATE_ROOT=<optional-av2-pretraining-only-candidate-root>
export DWC_NUPLAN_ROOT=<mounted-nuplan-root>
export DWC_KITTI360_ROOT=<mounted-kitti360-root>
export DWC_KITTI360_SEARCH_ROOT=<bounded-root-to-search-for-kitti360-candidates>
export DWC_KITTI360_PRETRAINING_CANDIDATE_ROOT=<optional-kitti360-pretraining-only-candidate-root>
export NAVSIM_DEVKIT_ROOT=<official-navsim-devkit-root>
export NAVSIM_EVAL_ENV_ROOT=<isolated-navsim-python39-eval-env-root>
export NAVSIM_EVAL_PYTHON="${NAVSIM_EVAL_ENV_ROOT}/bin/python"
export NAVSIM_METRIC_CACHE=<official-navsim-metric-cache-path>
export NAVSIM_METRICS_ARTIFACT=<official-navsim-output-metrics-json>
export NAVSIM_SCORE_CSV=<official-navsim-run-pdm-score-output-csv>
export NAVSIM_SMOKE_METRICS_ARTIFACT=<capped-navsim-score-summary-json>
export NUPLAN_MAPS_ROOT=<nuplan-maps-root-required-by-navsim-metric-caching>
export MICROMAMBA=<optional-micromamba-binary-path>
export WAYMO_OPEN_DATASET_SDK_PATH=<optional-waymo-sdk-python-root>
export WAYMO_RFS_ARTIFACT=<official-waymo-rfs-json>
export BENCH2DRIVE_SCORE_JSON=<raw-bench2drive-or-carla-closed-loop-score-json>
export BENCH2DRIVE_SCORE_ARTIFACT=<normalized-starvla-bench2drive-score-artifact-json>
export BENCH2DRIVE_CONTROL_EXPORT=<bench2drive-control-export-jsonl>
export PY123D_PYTHON=<python-with-py123d-installed>
export STARVLA_PYTHON=<python-with-starvla-runtime-and-torch-installed>
export STARVLA_DWC_CODE_ROOT=<mounted-starvla-code-snapshot-root>
export STARVLA_DWC_WORKDIR=<scratch-workdir-for-generated-manifests>
export STARVLA_DWC_RUN_ROOT=<scratch-run-root-for-training-outputs>
export STARVLA_DWC_NAVSIM_MANIFEST=<canonical-navsim-manifest-jsonl>
export STARVLA_DWC_NAVSIM_ROOT=<canonical-navsim-window-root>
export STARVLA_DWC_NUSCENES_MANIFEST=<canonical-nuscenes-manifest-jsonl>
export STARVLA_DWC_NUSCENES_ROOT=<canonical-nuscenes-window-root>
export STARVLA_DWC_NUSCENES_FULL_MANIFEST_ROOT=<canonical-full-nuscenes-root-with-train-val-manifests>
export STARVLA_DWC_NUSCENES_TRAIN_MANIFEST=<canonical-full-nuscenes-train-manifest-jsonl>
export STARVLA_DWC_NUSCENES_TRAIN_ROOT=<canonical-full-nuscenes-train-window-root>
export STARVLA_DWC_NUSCENES_VAL_MANIFEST=<canonical-full-nuscenes-val-manifest-jsonl>
export STARVLA_DWC_NUSCENES_VAL_ROOT=<canonical-full-nuscenes-val-window-root>
export STARVLA_DWC_BENCH2DRIVE_MANIFEST=<canonical-bench2drive-manifest-jsonl>
export STARVLA_DWC_BENCH2DRIVE_ROOT=<canonical-bench2drive-window-root>
export STARVLA_DWC_NUPLAN_MANIFEST=<canonical-nuplan-manifest-jsonl>
export STARVLA_DWC_NUPLAN_ROOT=<canonical-nuplan-window-root>
export STARVLA_DWC_NUPLAN_WINDOW_ROOT=<canonical-nuplan-window-root>
export STARVLA_DWC_KITTI360_MANIFEST=<canonical-kitti360-manifest-jsonl>
export STARVLA_DWC_KITTI360_ROOT=<canonical-kitti360-window-root>
export STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE=<latest-public-source-dwc-gate-json>
```

Keep local values in an ignored shell snippet, local YAML override, remote
profile, or scheduler wrapper.

`DWC_OPENSCENE_PACKAGE_ROOT` may point at a read-only folder containing NAVSIM
`.tar.gz` or `.tgz` packages. `DWC_OPENSCENE_ROOT` may point at the extracted
dataset as mounted by DWC, including layouts such as `test_navsim_logs`,
`test_sensor_blobs`, `trainval_navsim_logs`, and `navhard_two_stage`.
`DWC_OPENSCENE_LAYOUT_ROOT` is a scratch symlink layout created by
`starVLA.tools.prepare_navsim_openscene_layout`; pass that layout root to
the official evaluator. Do not pass a package-only folder to the official
evaluator.

## Gate F: Real DWC/PPU Probe

Run this after Gate B public fixtures pass and before claiming dataset intake is
real-data ready.

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
test -d "${DWC_DATA_ROOT}"
test -d "${DWC_NUSCENES_ROOT}"
"${PY123D_PYTHON}" - <<'"'"'PY'"'"'
import importlib

py123d = importlib.import_module("py123d")
print("py123d", getattr(py123d, "__version__", "unknown"))
PY
"${STARVLA_PYTHON}" - <<'"'"'PY'"'"'
import torch

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
PY'
```

Expected result:

- mounted dataset roots exist
- `py123d` imports from the selected Python
- Torch reports CUDA availability and a non-zero device count on the PPU host

The py123d conversion environment and StarVLA/Torch runtime may be
different interpreters. Keep them separate unless one environment cleanly
contains both dependency stacks.

If `nvidia-smi` is unavailable in the shell, use the Torch CUDA probe as the
authoritative smoke and document the scheduler/PPU entrypoint separately.

## Full nuScenes DLC PPU Launch

Use `starVLA.tools.submit_nuscenes_full_dlc` for long-running full nuScenes
jobs. Do not submit ad hoc multiline DLC commands for this gate. The tool keeps
the command POSIX `/bin/sh` compatible, avoids `set -o pipefail`, checks the
PPU/Torch accelerator before manifest validation, and then launches the
50k-step training/eval rows for `OpenDriveVLACompat`, `FSDriveCompat`, and
`ColaVLACompat`.

First render the exact DLC commands:

```bash
python3 -m starVLA.tools.submit_nuscenes_full_dlc \
  --dry-run \
  --code-root "${STARVLA_DWC_CODE_ROOT}" \
  --manifest-root "${STARVLA_DWC_NUSCENES_FULL_MANIFEST_ROOT}" \
  --run-root "${STARVLA_DWC_RUN_ROOT}" \
  --suffix "${STARVLA_DLC_RUN_SUFFIX}" \
  --output-json "${STARVLA_DWC_WORKDIR}/nuscenes-full-dlc-dry-run.json"
```

Then submit after reviewing the JSON:

```bash
python3 -m starVLA.tools.submit_nuscenes_full_dlc \
  --code-root "${STARVLA_DWC_CODE_ROOT}" \
  --manifest-root "${STARVLA_DWC_NUSCENES_FULL_MANIFEST_ROOT}" \
  --run-root "${STARVLA_DWC_RUN_ROOT}" \
  --suffix "${STARVLA_DLC_RUN_SUFFIX}" \
  --output-json "${STARVLA_DWC_WORKDIR}/nuscenes-full-dlc-submitted.json"
```

The expected metric artifact is
`nuscenes_val_planning_metrics.json` under each run directory. Treat it as
StarVLA open-loop L2 evidence only; it is not an official nuScenes collision or
leaderboard claim.

## Latest Public-Source DWC Gate

After building canonical manifests for NAVSIM/OpenScene, nuScenes mini,
Bench2Drive, nuPlan, and KITTI-360, run the strict latest-source gate:

```bash
"${STARVLA_PYTHON}" -m starVLA.tools.run_latest_public_source_dwc_gate \
  --device auto \
  --navsim-manifest "${STARVLA_DWC_NAVSIM_MANIFEST}" \
  --navsim-root "${STARVLA_DWC_NAVSIM_ROOT}" \
  --nuscenes-manifest "${STARVLA_DWC_NUSCENES_MANIFEST}" \
  --nuscenes-root "${STARVLA_DWC_NUSCENES_ROOT}" \
  --bench2drive-manifest "${STARVLA_DWC_BENCH2DRIVE_MANIFEST}" \
  --bench2drive-root "${STARVLA_DWC_BENCH2DRIVE_ROOT}" \
  --nuplan-manifest "${STARVLA_DWC_NUPLAN_MANIFEST}" \
  --nuplan-root "${STARVLA_DWC_NUPLAN_ROOT}" \
  --kitti360-manifest "${STARVLA_DWC_KITTI360_MANIFEST}" \
  --kitti360-root "${STARVLA_DWC_KITTI360_ROOT}" \
  --output "${STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE}"
```

This gate covers 27 framework rows:

- NAVSIM/OpenScene: `UniWorldVLACompat`, `DriveJEPAPlanner`,
  `OneDriveCompat`, `AutoDriveP3Compat`, `DynFlowDriveCompat`,
  `MeanFuserCompat`, `CoWVLACompat`, `SimScalePlanner`, `DVGT2Compat`,
  `LightVLACompat`
- nuScenes mini: `SennaCompat`, `DrivePICompat`, `GenieDriveCompat`,
  `GenesisWorldModelCompat`, `DGGTCompat`, `GSDriveCompat`,
  `MindDriverCompat`, `DoScenesVLMPlanningCompat`, `HermesV2Compat`,
  `RAD2Compat`
- Bench2Drive: `SimLingoCompat`, `OrionCompat`, `WiseADCompat`,
  `DeepSightCompat`, `DriveMyWayCompat`
- nuPlan: `StateTransformerPlanner`
- KITTI-360: `R3DPACompat`

The tool refuses public fixtures by default and validates that rows carry
`real_or_private_scratch` scope. Expected status is `pass` with 27 rows on one
device, or 54 framework-device rows when both CPU and PPU/CUDA are requested.
For local review only, add `--allow-public-fixtures`; that output is not DWC
real-trainability evidence.

## Tiny Real-Data Manifest Gate

The first real-data run should be capped to a small count and write only into
scratch space:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
mkdir -p "${STARVLA_DWC_WORKDIR}/nuscenes-mini"

"${STARVLA_PYTHON}" -m starVLA.tools.build_nuscenes_manifest \
  --data-root "${DWC_NUSCENES_ROOT}" \
  --output-dir "${STARVLA_DWC_WORKDIR}/nuscenes-mini" \
  --version v1.0-mini \
  --split mini_train \
  --camera-channel CAM_FRONT \
  --action-horizon 3 \
  --action-dim 6 \
  --limit 2 \
  --overwrite

"${STARVLA_PYTHON}" -m starVLA.tools.validate_manifest \
  "${STARVLA_DWC_WORKDIR}/nuscenes-mini/manifest.jsonl"
'
```

Then run a tiny real-data trainability forward:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" - <<'"'"'PY'"'"'
from types import SimpleNamespace
import os
import torch

from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework

workdir = os.environ["STARVLA_DWC_WORKDIR"]
cfg = SimpleNamespace(
    framework=SimpleNamespace(name="DrivingPDMPlanner", action_horizon=3, action_dim=6, context_dim=16),
    datasets=SimpleNamespace(vla_data=SimpleNamespace(
        manifest_path=f"{workdir}/nuscenes-mini/manifest.jsonl",
        window_root=f"{workdir}/nuscenes-mini",
        image_size=(8, 8),
        include_state=True,
        per_device_batch_size=1,
        num_workers=0,
    )),
    output_dir=f"{workdir}/train-smoke",
)

batch = next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
model = build_framework(cfg)
out = model.forward(batch)
print(batch[0]["dataset"], batch[0]["action"].shape, float(out["action_loss"].detach()), bool(torch.isfinite(out["action_loss"])))
PY'
```

If py123d and StarVLA runtime dependencies live in different environments,
py123d can still export a tiny JSONL/scene artifact first, then StarVLA can
adapt and validate it from `STARVLA_PYTHON`.

## Dataset-Specific DWC Gate Order

The review packet includes a generated DWC gate matrix from
`starVLA/dwc_gate_plan.py`. The intended private-environment order is:

1. `dwc-nuscenes-mini-raw`: already used as the first raw-table trainability
   proof. Expand sample count only after review.
2. `dwc-navsim-official`: first official metric gate. It requires extracted
   NAVSIM/OpenScene directories and a metric cache before any PDMS/EPDMS claim.
3. `dwc-waymo-e2e-shard`: first Waymo E2E TFRecord shard conversion gate.
   It should produce canonical windows directly from E2EDFrame TFRecords,
   finite `DiffusionLTFPlanner` and `CoWorldVLACompat` losses, and a
   challenge-shaped export smoke.
4. `dwc-bench2drive-route`: first Bench2Drive route package extraction gate.
   It should preserve route/measurement fields and run `UniDriveVLACompat`
   finite-loss smoke before any CARLA closed-loop claim.
5. `dwc-pandaset-py123d` and `dwc-p2-py123d-batch`: py123d-backed expansion
   gates for PandaSet, AV2, and KITTI-360, plus the native nuPlan converted
   pickle gate. PandaSet now has a tiny real py123d gate; AV2 and KITTI-360
   remain optional for the first public release unless review promotes them.

Every gate must write generated manifests under `STARVLA_DWC_WORKDIR`, not into
the repository. A dataset is not considered trainable until its gate has a
validated manifest and at least one finite `action_loss` on CPU or PPU/CUDA,
depending on the gate criteria.

## NAVSIM Trainval Canonical Gate

Use NAVSIM trainval logs for supervised training windows. Do not use
`navhard_two_stage` synthetic scene pickles as action-label training data; they
belong to the official evaluator path.

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.build_navsim_manifest \
  --log-root "${DWC_NAVSIM_TRAINVAL_LOG_ROOT}" \
  --sensor-root "${DWC_NAVSIM_TRAINVAL_SENSOR_ROOT}" \
  --output-dir "${STARVLA_DWC_WORKDIR}/navsim-trainval" \
  --camera-channel CAM_F0 \
  --action-horizon 3 \
  --action-dim 6 \
  --limit 2 \
  --overwrite

"${STARVLA_PYTHON}" -m starVLA.tools.validate_manifest \
  "${STARVLA_DWC_WORKDIR}/navsim-trainval/manifest.jsonl"
'
```

Expected result:

- manifest validator reports `ok: true`
- target shape is `[3, 6]` for the tiny gate
- all selected future trajectory mask steps are valid
- generated windows use relative image paths under scratch

## Standard Trainability Smoke

Use the standard trainability smoke for every dataset/algorithm training claim.
It runs one real optimization step and records loss finiteness, backward
success, gradient norm, and parameter delta. This replaces ad hoc Python
snippets in DWC run logs.

The runnable dataset/framework launch table is generated by:

```bash
python3 -m starVLA.tools.export_training_launch_matrix \
  --output-json "${STARVLA_DWC_WORKDIR}/training_launch_matrix.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/training_launch_matrix.md"
```

The Markdown form is also checked in at
`docs/starvla_drive_training_launch_matrix.md`. It is the public-safe command
source for mapping every dataset and reproduction framework to a trainability
gate, DWC manifest/root environment variables, and unified comparison surface.

After real DWC manifests have passed trainability, resolve the exact manifest
paths back into launch-matrix environment exports:

```bash
python3 -m starVLA.tools.resolve_dwc_launch_environment \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/real-p0-p1-trainability/navsim_trainval_real_manifest_trainability.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/real-p0-p1-trainability/expanded_real_manifest_trainability.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/real-p2-trainability/nuplan_real_manifest_trainability.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/real-p2-trainability/pandaset_py123d_real_manifest_trainability.json" \
  --readiness-artifact "${STARVLA_DWC_WORKDIR}/sota_readiness_real_scope.json" \
  --dwc-audit-artifact "${STARVLA_DWC_WORKDIR}/audits/dwc_gate_inputs_strict_p2_latest.json" \
  --output-json "${STARVLA_DWC_WORKDIR}/dwc_launch_environment.json" \
  --output-sh "${STARVLA_DWC_WORKDIR}/dwc_launch_environment.sh"
```

This resolver intentionally exports env vars only for datasets with passing
real trainability rows. For each ready dataset it writes the canonical manifest
plus both `STARVLA_DWC_<DATASET>_ROOT` and
`STARVLA_DWC_<DATASET>_WINDOW_ROOT` aliases to the same canonical window root.
For example, a future standard KITTI-360 real-data pass would export both
`STARVLA_DWC_KITTI360_ROOT` and `STARVLA_DWC_KITTI360_WINDOW_ROOT`.
That keeps latest-source gates, launch-matrix train commands, and ad hoc DWC
shells on one resolved path. If AV2 or KITTI-360 only have non-standard
candidate roots, their env vars stay absent and their blockers remain explicit.

For the AV2/KITTI-360 raw-root gap, generate a focused remediation artifact:

```bash
python3 -m starVLA.tools.probe_dwc_known_candidate_roots \
  --public-safe \
  --av2-root "${DWC_AV2_ROOT}" \
  --av2-root "${DWC_AV2_SEARCH_ROOT}" \
  --kitti360-root "${DWC_KITTI360_ROOT}" \
  --kitti360-root "${DWC_KITTI360_SEARCH_ROOT}" \
  --output-json "${STARVLA_DWC_WORKDIR}/dwc_known_candidate_structure_probe.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/dwc_known_candidate_structure_probe.md"

python3 -m starVLA.tools.export_p2_dataset_remediation_plan \
  --dwc-audit "${STARVLA_DWC_WORKDIR}/audits/dwc_gate_inputs_strict_p2_latest.json" \
  --output-json "${STARVLA_DWC_WORKDIR}/p2_dataset_remediation_plan.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/p2_dataset_remediation_plan.md"
```

The structure probe must show at least one AV2 standard sensor root or one
KITTI-360 standard raw root before any AV2/KITTI-360 conversion command is
considered valid. The remediation artifact must then show a `standard_root`
candidate before trainability promotion. Current non-standard VQA shards,
SSCBench chunks, preprocessed feature folders, or parquet-only fallbacks are
useful evidence but not sufficient for real py123d trainability.

Public fixture matrix:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke \
  --include-p2 \
  --device cpu \
  --output /tmp/starvla-trainability-smoke.json
```

DWC scratch matrix using generated manifests:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.run_trainability_smoke \
  --device auto \
  --output "${STARVLA_DWC_WORKDIR}/sota_trainability_smoke.json" \
  --nuscenes-manifest "${STARVLA_DWC_WORKDIR}/nuscenes-mini/manifest.jsonl" \
  --nuscenes-root "${STARVLA_DWC_WORKDIR}/nuscenes-mini" \
  --waymo-e2e-manifest "${STARVLA_DWC_WORKDIR}/waymo-e2e/manifest/manifest.jsonl" \
  --waymo-e2e-root "${STARVLA_DWC_WORKDIR}/waymo-e2e/manifest" \
  --bench2drive-manifest "${STARVLA_DWC_WORKDIR}/bench2drive/manifest/manifest.jsonl" \
  --bench2drive-root "${STARVLA_DWC_WORKDIR}/bench2drive/manifest"
'
```

Expanded P0/P1 real-manifest matrix using generated manifests:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.run_trainability_smoke \
  --device auto \
  --case navsim_fixture \
  --case nuscenes_fixture \
  --case waymo_e2e_fixture \
  --case bench2drive_fixture \
  --navsim-manifest "${STARVLA_DWC_WORKDIR}/navsim-trainval/manifest.jsonl" \
  --navsim-root "${STARVLA_DWC_WORKDIR}/navsim-trainval" \
  --nuscenes-manifest "${STARVLA_DWC_WORKDIR}/nuscenes-mini/manifest.jsonl" \
  --nuscenes-root "${STARVLA_DWC_WORKDIR}/nuscenes-mini" \
  --waymo-e2e-manifest "${STARVLA_DWC_WORKDIR}/waymo-e2e/manifest/manifest.jsonl" \
  --waymo-e2e-root "${STARVLA_DWC_WORKDIR}/waymo-e2e/manifest" \
  --bench2drive-manifest "${STARVLA_DWC_WORKDIR}/bench2drive/manifest/manifest.jsonl" \
  --bench2drive-root "${STARVLA_DWC_WORKDIR}/bench2drive/manifest" \
  --output "${STARVLA_DWC_WORKDIR}/real-p0-p1-trainability/expanded_real_manifest_trainability.json"
'
```

Expected result:

- the output JSON uses `starvla_trainability_smoke_v1`
- every selected row reports `status: pass`
- every row has finite `action_loss`, `backward_ok: true`, and positive
  `parameter_delta`
- public fixture mode with `--include-p2` includes NAVSIM, nuScenes, Waymo E2E,
  Bench2Drive, Argoverse 2, nuPlan, KITTI-360, and PandaSet fixtures
- DWC real-manifest rows should include both `cpu` and `cuda` when the PPU
  runtime exposes CUDA through Torch
- the previous strict DWC evidence after the open VLA/WMA expansion covers
  48/48 planned reproduction frameworks as real-trainable; the current public
  matrix has 50 trainable reproduction frameworks, with UniWorldVLACompat and
  SimLingoCompat still requiring fresh DWC CPU/PPU rows before a real-data
  50/50 claim
- NAVSIM trainval real manifest evidence covers 10 passing framework/device
  rows across five NAVSIM planner/reasoning frameworks on CPU and PPU/CUDA
- nuPlan and PandaSet P2 real-manifest evidence each covers CPU and PPU/CUDA
  trainability for `DrivingTrajectorySmoke` and `DriveWorldVLACompat`
- this still proves tiny trainability only; official SOTA claims require the
  benchmark metrics in the unified eval board

## Unified Cross-Dataset Eval Board

Use the unified eval board for every public fixture, DWC scratch, or official
benchmark result. The schema is intentionally the same for smoke rows and
official rows; the difference must be visible in `claim_level` and
`metric_scope`.

Public fixture smoke:

```bash
python3 -m starVLA.eval.unified_leaderboard \
  --output-dir /tmp/starvla-unified-eval \
  --output-json /tmp/starvla-unified-eval/leaderboard.json \
  --output-md /tmp/starvla-unified-eval/leaderboard.md
```

Normalize a Bench2Drive/CARLA closed-loop score before passing it to official
gates. A bare JSON with only `driving_score` is intentionally not enough to
promote an official claim.

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.eval.bench2drive_score_artifact \
  "${BENCH2DRIVE_SCORE_JSON}" \
  --split bench2drive \
  --claim-scope official \
  --output "${BENCH2DRIVE_SCORE_ARTIFACT}"
'
```

DWC scratch smoke with generated manifests:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.eval.unified_leaderboard \
  --output-dir "${STARVLA_DWC_WORKDIR}/unified-eval-smoke" \
  --output-json "${STARVLA_DWC_WORKDIR}/unified_eval_smoke.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/unified_eval_smoke.md" \
  --navsim-score-artifact "${NAVSIM_SMOKE_METRICS_ARTIFACT}" \
  --include-official-gates \
  --navsim-metrics "${NAVSIM_METRICS_ARTIFACT}" \
  --waymo-rfs "${WAYMO_RFS_ARTIFACT}" \
  --waymo-submission "${STARVLA_DWC_WORKDIR}/waymo-e2e/waymo_submission.json" \
  --bench2drive-score "${BENCH2DRIVE_SCORE_ARTIFACT}" \
  --bench2drive-control-export "${BENCH2DRIVE_CONTROL_EXPORT}" \
  --nuscenes-manifest "${STARVLA_DWC_WORKDIR}/nuscenes-mini/manifest.jsonl" \
  --waymo-e2e-manifest "${STARVLA_DWC_WORKDIR}/waymo-e2e/manifest/manifest.jsonl" \
  --bench2drive-manifest "${STARVLA_DWC_WORKDIR}/bench2drive-route/manifest.jsonl"
'
```

Expected result:

- the command writes both JSON and Markdown leaderboard artifacts
- NAVSIM, nuScenes, Waymo E2E, and Bench2Drive rows use the same normalized
  fields
- fixture rows use `smoke_or_compatibility` and a fixture/debug
  `metric_scope`
- a capped NAVSIM official-scorer CSV can be appended with
  `--navsim-score-artifact`; it remains `official_navsim_smoke` and is not a
  PDMS/EPDMS claim
- NAVSIM `--claim-scope official` conversion rejects tiny/capped scorer CSVs
  with fewer than 100 valid rows; use it only after full-split metric cache and
  scorer completion
- Bench2Drive `--claim-scope official` conversion requires the normalized
  `starvla_bench2drive_score_artifact_v1` contract with `driving_score`,
  `route_completion`, `infraction_score`, and route count; capped route smokes
  must stay `official_bench2drive_closed_loop_smoke`
- official NAVSIM PDMS/EPDMS, Waymo RFS, and Bench2Drive closed-loop scores
  must be appended as official metric rows, not mixed into fixture smoke rows
- if `BENCH2DRIVE_CONTROL_EXPORT` validates but `BENCH2DRIVE_SCORE_ARTIFACT`
  is absent, the Bench2Drive official row should be
  `closed_loop_runtime_ready_metric_pending`, not official
- missing official artifact paths keep their rows pending; they should not fail
  fixture smoke collection unless an explicitly supplied artifact is invalid

## Training/Eval Coverage Report

Use the coverage report to review trainability and official metric readiness
from one artifact. This report is the audit surface for "all planned key
frameworks are trainable" and it deliberately does not convert trainability
into a SOTA claim.

```bash
python3 -m starVLA.tools.audit_training_eval_coverage \
  --trainability-artifact /tmp/starvla-trainability-smoke.json \
  --leaderboard-artifact /tmp/starvla-unified-eval/leaderboard.json \
  --output-json /tmp/starvla-training-eval-coverage.json \
  --output-md /tmp/starvla-training-eval-coverage.md
```

DWC scratch example:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.audit_training_eval_coverage \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/public-fixture-trainability/expanded_all_public_p0_p1_p2.json" \
  --leaderboard-artifact "${STARVLA_DWC_WORKDIR}/unified-eval-smoke-navsim-official/unified_eval_navsim_official_smoke.json" \
  --official-gates-artifact "${STARVLA_DWC_WORKDIR}/navsim-official-smoke/official_benchmark_gates_with_navsim_smoke.json" \
  --output-json "${STARVLA_DWC_WORKDIR}/training_eval_coverage_expanded.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/training_eval_coverage_expanded.md"
'
```

Strict DWC real-manifest example:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.audit_training_eval_coverage \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/real-p0-p1-trainability/expanded_real_manifest_trainability.json" \
  --leaderboard-artifact "${STARVLA_DWC_WORKDIR}/unified-eval-smoke-navsim-official/unified_eval_navsim_official_smoke.json" \
  --official-gates-artifact "${STARVLA_DWC_WORKDIR}/navsim-official-smoke/official_benchmark_gates_with_navsim_smoke.json" \
  --required-trainability-scope real_or_private_scratch \
  --output-json "${STARVLA_DWC_WORKDIR}/real-p0-p1-training_eval_coverage_expanded.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/real-p0-p1-training_eval_coverage_expanded.md"
'
```

Strict DWC real-manifest example after P0/P1 plus NAVSIM, nuPlan, PandaSet,
ChainFlow, and the latest open VLA/WMA expansion:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.build_trainability_artifact_index \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/third-party-vla-expanded/combined_strict/trainability_index_26_real.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/chainflow-vla-expanded/nuscenes_chainflow_vla_trainability_cpu_cuda.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/latest_open_vla_real_trainability_cpu_cuda.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/new-48/new_open_vla_trainability_cpu_cuda.json" \
  --require-exists \
  --description "strict DWC real-manifest plus all public VLA/WMA expansion artifacts" \
  --output "${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/combined_strict/trainability_index_48_real.json"

"${STARVLA_PYTHON}" -m starVLA.tools.audit_training_eval_coverage \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/combined_strict/trainability_index_48_real.json" \
  --leaderboard-artifact "${STARVLA_DWC_WORKDIR}/unified_eval_latest.json" \
  --official-gates-artifact "${STARVLA_DWC_WORKDIR}/official_benchmark_gates_latest.json" \
  --required-trainability-scope real_or_private_scratch \
  --output-json "${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/combined_strict/training_eval_coverage_48_real_bench2drive_dual.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/combined_strict/training_eval_coverage_48_real_bench2drive_dual.md"
'
```

Public-plus-real review example:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.audit_training_eval_coverage \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/public-fixture-trainability/expanded_all_public_p0_p1_p2.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/real-p0-p1-trainability/expanded_real_manifest_trainability.json" \
  --leaderboard-artifact "${STARVLA_DWC_WORKDIR}/unified-eval-smoke-navsim-official/unified_eval_navsim_official_smoke.json" \
  --official-gates-artifact "${STARVLA_DWC_WORKDIR}/navsim-official-smoke/official_benchmark_gates_with_navsim_smoke.json" \
  --output-json "${STARVLA_DWC_WORKDIR}/training_eval_coverage_public_plus_real_expanded.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/training_eval_coverage_public_plus_real_expanded.md"
'
```

Combined public-plus-real ledger example:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.implementation_evidence_ledger \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/public-fixture-trainability/expanded_all_public_p0_p1_p2.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/real-p0-p1-trainability/expanded_real_manifest_trainability.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/real-p0-p1-trainability/navsim_trainval_real_manifest_trainability.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/real-p2-trainability/nuplan_real_manifest_trainability.json" \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/real-p2-trainability/pandaset_py123d_real_manifest_trainability.json" \
  --leaderboard-artifact "${STARVLA_DWC_WORKDIR}/unified_eval_latest.json" \
  --official-gates-artifact "${STARVLA_DWC_WORKDIR}/official_benchmark_gates_latest.json" \
  --output-json "${STARVLA_DWC_WORKDIR}/implementation_evidence_ledger_latest_combined.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/implementation_evidence_ledger_latest_combined.md"
'
```

SOTA readiness matrix example:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.eval.waymo_rfs_artifact "${WAYMO_RFS_RAW_JSON}" \
  --split "${WAYMO_E2E_SPLIT:-unknown}" \
  --claim-scope official \
  --output "${WAYMO_RFS_ARTIFACT}"
"${STARVLA_PYTHON}" -m starVLA.tools.audit_official_blockers \
  --navsim-metrics "${STARVLA_DWC_WORKDIR}/navsim-official-full/navsim_score_official_metrics.json" \
  --waymo-rfs "${WAYMO_RFS_ARTIFACT}" \
  --waymo-submission "${STARVLA_DWC_WORKDIR}/waymo-e2e/waymo_submission.json" \
  --bench2drive-score "${BENCH2DRIVE_SCORE_ARTIFACT}" \
  --bench2drive-control-export "${BENCH2DRIVE_CONTROL_EXPORT}" \
  --output-json "${STARVLA_DWC_WORKDIR}/official_blockers_latest.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/official_blockers_latest.md"
"${STARVLA_PYTHON}" -m starVLA.tools.export_official_remediation_plan \
  --official-blockers "${STARVLA_DWC_WORKDIR}/official_blockers_latest.json" \
  --output-json "${STARVLA_DWC_WORKDIR}/official_remediation_plan_latest.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/official_remediation_plan_latest.md"
"${STARVLA_PYTHON}" -m starVLA.tools.audit_dwc_sota_readiness \
  --trainability-artifact "${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/combined_strict/trainability_index_48_real.json" \
  --leaderboard-artifact "${STARVLA_DWC_WORKDIR}/unified_eval_latest.json" \
  --official-gates-artifact "${STARVLA_DWC_WORKDIR}/official_benchmark_gates_latest.json" \
  --dwc-audit-artifact "${STARVLA_DWC_WORKDIR}/audits/dwc_gate_inputs_strict_p2_latest.json" \
  --official-blockers-artifact "${STARVLA_DWC_WORKDIR}/official_blockers_latest.json" \
  --required-trainability-scope real_or_private_scratch \
  --output-json "${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/combined_strict/dwc_sota_readiness_48_real_bench2drive_dual.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/combined_strict/dwc_sota_readiness_48_real_bench2drive_dual.md"
"${STARVLA_PYTHON}" -m starVLA.tools.export_algorithm_promotion_plan \
  --sota-readiness "${STARVLA_DWC_WORKDIR}/dwc_sota_readiness_latest.json" \
  --official-remediation "${STARVLA_DWC_WORKDIR}/official_remediation_plan_latest.json" \
  --output-json "${STARVLA_DWC_WORKDIR}/algorithm_promotion_plan_latest.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/algorithm_promotion_plan_latest.md"
'
```

Expected result:

- every planned framework with DWC finite-loss evidence is marked
  `real_trainable`
- NAVSIM rows are `official_metric_comparable` only when a full official
  PDMS/EPDMS artifact is supplied
- Waymo and Bench2Drive rows remain schema-ready or metric-pending until RFS
  and CARLA closed-loop score artifacts exist
- `official_blockers_latest.json` records why a row is still pending, including
  missing Waymo E2ED submission proto/runtime, missing Waymo RFS, missing CARLA
  runtime, missing Bench2Drive normalized closed-loop score, missing AV2
  standard sensor root, or unconfirmed KITTI-360 raw root
- `official_remediation_plan_latest.json` turns those blockers into ordered
  data/runtime/artifact/metric steps with exact command templates and done
  checks
- `algorithm_promotion_plan_latest.json` maps the same evidence back to every
  planned framework, separating trainability, metric comparability,
  claim-level review, and required remediation steps
- `sota_claim_ready_frameworks` remains zero while entries are still
  `smoke_or_compatibility`; faithful upstream recipe/checkpoint conversion is
  required before promoting any row to a SOTA claim
- dataset blockers carry DWC audit issues such as missing AV2 standard sensor
  roots or unconfirmed KITTI-360 raw roots
- `datasets_with_trainability` counts dataset-level real/private smoke
  evidence, so P2 datasets without first-class reproduction frameworks can
  still be shown as `base_smoke_passed`

Expected result:

- `missing_reproduction_frameworks` is empty only when every framework in
  `REPRODUCTION_PLAN` has at least one passing finite-loss/backward/update row
- `--required-trainability-scope real_or_private_scratch` ignores public
  fixtures and is expected to expose remaining real-data gaps until each
  dataset has a generated canonical manifest
- P0/P1 datasets report `passed` only when their planned frameworks pass
- P2 datasets without first-class reproduction frameworks may report
  `base_smoke_passed` in `dataset_trainability_status`
- the previous strict DWC real/private coverage is 48/48 planned reproduction
  frameworks after merging NAVSIM trainval, Waymo E2E, Bench2Drive, nuScenes,
  nuPlan, PandaSet, ChainFlow, and the cloned open VLA/WMA expansion artifacts;
  PandaSet still contributes dataset-level `base_smoke_passed` evidence because
  it is not yet a first-class reproduction dataset in `REPRODUCTION_PLAN`
- current public-plus-real coverage has 50 trainable public fixture frameworks
  and 48 real/private DWC-proven frameworks; UniWorldVLACompat and
  SimLingoCompat are the two rows that must be rerun on DWC/PPU
- current DWC SOTA readiness keeps 48/50 real trainability separate from 0
  faithful SOTA claims; official NAVSIM and Bench2Drive dual artifacts are
  comparable, Waymo RFS remains pending, and the dataset matrix shows 6/8
  datasets with real/private trainability evidence
- `official_ready` becomes two when the full NAVSIM PDMS/EPDMS artifact and
  Bench2Drive score/control artifacts are supplied; Waymo RFS remains pending

## Official Benchmark Claim Gates

Run the official gate report whenever a benchmark artifact is produced. With no
arguments it should report every official benchmark as pending; this is the
safe public default.

```bash
python3 -m starVLA.eval.official_benchmark_gates \
  --output-json /tmp/starvla-official-benchmark-gates.json \
  --output-md /tmp/starvla-official-benchmark-gates.md
```

DWC scratch example after NAVSIM, Waymo, or Bench2Drive artifacts exist:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.eval.official_benchmark_gates \
  --navsim-metrics "${NAVSIM_METRICS_ARTIFACT}" \
  --waymo-rfs "${WAYMO_RFS_ARTIFACT}" \
  --waymo-submission "${STARVLA_DWC_WORKDIR}/waymo-e2e/waymo_submission.json" \
  --bench2drive-score "${BENCH2DRIVE_SCORE_ARTIFACT}" \
  --bench2drive-control-export "${BENCH2DRIVE_CONTROL_EXPORT}" \
  --output-json "${STARVLA_DWC_WORKDIR}/official_benchmark_gates.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/official_benchmark_gates.md"
'
```

Expected result:

- NAVSIM promotes to `official_reproduction` only when the metrics JSON
  contains `pdms` or `epdms`
- Waymo promotes only when an official RFS artifact is supplied; a submission
  artifact alone stays `submission_ready_metric_pending`
- Bench2Drive promotes only when a closed-loop score JSON contains
  `driving_score`, `closed_loop_driving_score`, or `score`
- nuScenes remains an `open_loop_debug` row in the first review scope
- the unified leaderboard can append these rows with
  `--include-official-gates`, keeping pending official rows separate from
  fixture smoke rows

## P2 py123d Root Audit

Before attempting AV2, nuPlan, KITTI-360, or PandaSet conversion, run the
shallow P2 audit. It only checks explicitly provided roots and whether the
current or configured conversion interpreter can import py123d.

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.audit_dwc_gate_inputs \
  --av2-root "${DWC_AV2_ROOT}" \
  --nuplan-root "${DWC_NUPLAN_ROOT}" \
  --kitti360-root "${DWC_KITTI360_ROOT}" \
  --pandaset-root "${DWC_PANDASET_ROOT}" \
  --py123d-python "${PY123D_PYTHON}" \
  --candidate-search-root "${DWC_DATA_ROOT}" \
  --candidate-max-depth 4 \
  --output "${STARVLA_DWC_WORKDIR}/audits/dwc_gate_inputs_strict_p2_latest.json"
'
```

Expected result before claiming any P2 real-data trainability:

- `p2_py123d.conversion_environment_ready` is true
- each claimed dataset appears in `p2_py123d.ready_datasets`
- missing roots remain explicit in `p2_py123d.missing_datasets`
- `candidate_roots.argoverse2` and `candidate_roots.kitti360` classify
  matching DWC directories as either `standard_root` or
  `candidate_non_standard`
- non-standard candidates also expose `candidate_kind`,
  `trainability_scope`, `trajectory_action_ready`, and `pretraining_only` so
  VQA/image archives, point-cloud segmentation parquet, and preprocessed
  world-model features cannot be counted as trajectory-action trainability
- generated manifests are still written by a separate conversion step and
  validated with `starVLA.tools.validate_manifest`

Current private audit status from the latest bounded candidate search under the
DWC public dataset mounts:

- The candidate search found no AV2 `standard_root`; visible AV2 candidates are
  empty/container roots or an unstructured Argoverse image/VQA archive. The
  VQA archive is usable only for `pretraining_only` evidence because trajectory
  action labels and standard sensor splits are missing.
- The candidate search found no KITTI-360 `standard_root`; visible KITTI-360
  candidates include empty/container roots, fallback/sample roots,
  point-cloud/segmentation parquet, semantic scene-completion data, and
  preprocessed world-feature data. None has the required `data_2d_raw`,
  `data_3d_raw`, `data_poses`, and `calibration` directories.
- This candidate-search audit does not downgrade the already proven nuPlan and
  PandaSet tiny gates. nuPlan native converted-pickle and PandaSet py123d
  manifests remain valid real P2 smokes; AV2 and KITTI-360 remain blocked for
  trajectory-action trainability until standard roots are mounted or extracted.

These candidates are pretraining-only evidence, not trajectory-action
trainability. Per-dataset trajectory trainability still requires a standard
root, generated manifest, and finite-loss artifact.

When a candidate is explicitly marked `pretraining_only`, it can still be used
for a bounded world/perception/VQA pretraining smoke without weakening the
trajectory-action gate:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.build_p2_pretraining_manifest \
  --dataset argoverse2 \
  --candidate-root "${DWC_AV2_PRETRAINING_CANDIDATE_ROOT}" \
  --candidate-kind vqa_image_archive \
  --output-dir "${STARVLA_DWC_WORKDIR}/p2-pretraining/argoverse2-vqa" \
  --limit 1 \
  --overwrite

"${STARVLA_PYTHON}" -m starVLA.tools.build_p2_pretraining_manifest \
  --dataset kitti360 \
  --candidate-root "${DWC_KITTI360_PRETRAINING_CANDIDATE_ROOT}" \
  --candidate-kind preprocessed_world_model_features \
  --output-dir "${STARVLA_DWC_WORKDIR}/p2-pretraining/kitti360-world-features" \
  --limit 1 \
  --overwrite

KMP_DUPLICATE_LIB_OK=TRUE "${STARVLA_PYTHON}" -m starVLA.tools.run_trainability_smoke \
  --include-p2-pretraining \
  --case argoverse2_pretraining \
  --case kitti360_pretraining \
  --framework DrivingPretrainingSmoke \
  --device auto \
  --argoverse2-pretraining-manifest "${STARVLA_DWC_WORKDIR}/p2-pretraining/argoverse2-vqa/manifest.jsonl" \
  --argoverse2-pretraining-root "${STARVLA_DWC_WORKDIR}/p2-pretraining/argoverse2-vqa" \
  --kitti360-pretraining-manifest "${STARVLA_DWC_WORKDIR}/p2-pretraining/kitti360-world-features/manifest.jsonl" \
  --kitti360-pretraining-root "${STARVLA_DWC_WORKDIR}/p2-pretraining/kitti360-world-features" \
  --output "${STARVLA_DWC_WORKDIR}/p2-pretraining/p2_pretraining_trainability.json"
'
```

Expected result: `p2_pretraining_trainability.json` has `status=pass`, each row
uses `framework=DrivingPretrainingSmoke`, and every row keeps
`trainability_scope=pretraining_only`. This artifact is useful for WMA/VQA
pretraining evidence only; it must not be passed to SOTA readiness as
`real_or_private_scratch` trajectory-action trainability.

## nuPlan Native Converted-Pickle Gate

The checked DWC nuPlan mini sample includes a converted planning pickle with
camera paths, ego history, `gt_ego_fut_trajs`, and `gt_ego_fut_masks`. This can
be converted without py123d:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.build_nuplan_manifest \
  --data-root "${DWC_NUPLAN_ROOT}/nuplan-mini-sample" \
  --output-dir "${STARVLA_DWC_WORKDIR}/nuplan-mini" \
  --camera-channel CAM_F0 \
  --action-horizon 3 \
  --action-dim 6 \
  --limit 2 \
  --overwrite

"${STARVLA_PYTHON}" -m starVLA.tools.validate_manifest \
  "${STARVLA_DWC_WORKDIR}/nuplan-mini/manifest.jsonl"

KMP_DUPLICATE_LIB_OK=TRUE "${STARVLA_PYTHON}" -m starVLA.tools.run_trainability_smoke \
  --include-p2 \
  --case nuplan_fixture \
  --device auto \
  --nuplan-manifest "${STARVLA_DWC_WORKDIR}/nuplan-mini/manifest.jsonl" \
  --nuplan-root "${STARVLA_DWC_WORKDIR}/nuplan-mini" \
  --output "${STARVLA_DWC_WORKDIR}/real-p2-trainability/nuplan_real_manifest_trainability.json"
'
```

Expected result:

- the builder writes a relative-path nuPlan manifest under DWC scratch
- the validator reports `ok: true`, two records, and all action steps valid for
  the tiny gate
- trainability smoke writes 4 passing rows: `DrivingTrajectorySmoke` and
  `DriveWorldVLACompat` on CPU and CUDA
- this is a real P2 trainability gate for nuPlan; AV2 and KITTI-360 remain
  pending until their own usable roots and converters pass

## PandaSet py123d Gate

Use a py123d-capable conversion interpreter to build a canonical manifest from
one mounted PandaSet log. The generated manifest is then consumed by the normal
StarVLA runtime; training code still does not import py123d.

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
PYTHONPATH="${STARVLA_REPO:-$PWD}" "${PY123D_PYTHON}" -m starVLA.tools.build_py123d_manifest \
  --dataset pandaset \
  --data-root "${DWC_PANDASET_ROOT}" \
  --output-dir "${STARVLA_DWC_WORKDIR}/pandaset-py123d" \
  --split pandaset_train \
  --log-name 001 \
  --limit 2 \
  --action-horizon 3 \
  --action-dim 6 \
  --camera-scale 8 \
  --overwrite \
  --summary-json "${STARVLA_DWC_WORKDIR}/pandaset-py123d/build_summary.json"

"${STARVLA_PYTHON}" -m starVLA.tools.validate_manifest \
  "${STARVLA_DWC_WORKDIR}/pandaset-py123d/manifest.jsonl"

KMP_DUPLICATE_LIB_OK=TRUE "${STARVLA_PYTHON}" -m starVLA.tools.run_trainability_smoke \
  --include-p2 \
  --case pandaset_fixture \
  --device cpu \
  --device cuda \
  --pandaset-manifest "${STARVLA_DWC_WORKDIR}/pandaset-py123d/manifest.jsonl" \
  --pandaset-root "${STARVLA_DWC_WORKDIR}/pandaset-py123d" \
  --output "${STARVLA_DWC_WORKDIR}/real-p2-trainability/pandaset_py123d_real_manifest_trainability.json"
'
```

Expected result:

- builder summary uses `starvla_py123d_manifest_build_v1`
- manifest validator reports `ok: true` for two records with six PandaSet
  camera streams and `[3, 6]` trajectory targets
- trainability smoke writes four passing rows:
  `DrivingTrajectorySmoke` and `DriveWorldVLACompat` on CPU and CUDA
- this proves a tiny PandaSet real-data trainability gate; larger scene counts
  and availability summaries are still required before broader P2 claims

## Waymo E2E TFRecord Framing Probe

Before installing TensorFlow or the Waymo Open Dataset SDK, verify that a shard
is readable at the TFRecord framing layer:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.probe_tfrecord \
  "${DWC_WAYMO_E2E_ROOT}/test_202504211836-202504220845.tfrecord-00000-of-00266" \
  --limit 2 \
  --prefix-bytes 32
'
```

Expected result:

- the command prints JSON with `scanned_records: 2`
- every record has a non-zero byte length, offset, CRC fields, SHA-256 prefix,
  and hex payload prefix
- this proves shard framing is readable, but it is not a semantic Waymo
  conversion; official proto parsing is still required before creating
  canonical windows or Waymo export claims

Run the shallow input audit before attempting semantic conversion:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.audit_dwc_gate_inputs \
  --waymo-root "${DWC_WAYMO_E2E_ROOT}" \
  --output "${STARVLA_DWC_WORKDIR}/audits/dwc_gate_inputs.json"
'
```

Expected result for a trainable Waymo gate:

- `tfrecord_counts.train` or `tfrecord_counts.val` is non-zero
- `parser_dependencies.waymo_e2e_proto` is true
- `trainability_ready` is true

`parser_dependencies.tensorflow` is reported separately through
`official_sdk_ready`. TensorFlow is useful for official Waymo SDK workflows, but
StarVLA's tiny supervised conversion gate only needs TFRecord framing plus the
E2EDFrame proto.

If only `test_*.tfrecord-*` shards are mounted, the gate can support framing
and export smoke work but not supervised trajectory training.

After the audit is green, convert a tiny train shard directly into the canonical
manifest:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.build_waymo_e2e_manifest \
  --tfrecord "${DWC_WAYMO_E2E_TRAIN_SHARD}" \
  --output-dir "${STARVLA_DWC_WORKDIR}/waymo-e2e/manifest" \
  --action-horizon 3 \
  --action-dim 6 \
  --limit 2 \
  --overwrite

"${STARVLA_PYTHON}" -m starVLA.tools.validate_manifest \
  "${STARVLA_DWC_WORKDIR}/waymo-e2e/manifest/manifest.jsonl"
'
```

Expected result:

- the builder writes at least one `waymo_e2e` window with front-camera image
  bytes copied into scratch
- the manifest validator reports no issues
- `valid_target_steps == records * action_horizon` for the tiny supervised gate
- finite CPU and PPU/CUDA `action_loss` is produced by `DiffusionLTFPlanner` and
  `CoWorldVLACompat` before scaling the shard count

Export a challenge-shaped SDK-free smoke artifact before any Waymo RFS claim:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.eval.waymo_e2e_export \
  --manifest "${STARVLA_DWC_WORKDIR}/waymo-e2e/manifest/manifest.jsonl" \
  --output "${STARVLA_DWC_WORKDIR}/waymo-e2e/waymo_predictions.jsonl" \
  --format jsonl \
  --method-name starvla_waymo_e2e_smoke \
  --overwrite

"${STARVLA_PYTHON}" -m starVLA.eval.waymo_e2e_export \
  --manifest "${STARVLA_DWC_WORKDIR}/waymo-e2e/manifest/manifest.jsonl" \
  --output "${STARVLA_DWC_WORKDIR}/waymo-e2e/waymo_submission.json" \
  --format json \
  --method-name starvla_waymo_e2e_smoke \
  --overwrite
'
```

Expected result:

- both commands print validation JSON with `ok: true`
- exported rows use `submission_type: E2ED_SUBMISSION`
- each trajectory contains 20 `pos_x` and 20 `pos_y` waypoints at 0.25s
- this remains an SDK-free export smoke, not an official Waymo RFS/challenge
  score

When a Waymo SDK runtime is available, write the official protobuf bytes from
the same canonical manifest:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.eval.waymo_e2e_export \
  --manifest "${STARVLA_DWC_WORKDIR}/waymo-e2e/manifest/manifest.jsonl" \
  --output "${STARVLA_DWC_WORKDIR}/waymo-e2e/waymo_submission.bin" \
  --format pb \
  --sdk-path "${WAYMO_OPEN_DATASET_SDK_PATH}" \
  --method-name starvla_waymo_e2e_smoke \
  --overwrite
'
```

Expected result:

- `waymo_open_dataset.protos.end_to_end_driving_submission_pb2` imports from
  the SDK path
- protobuf validation reports `ok: true`
- this still does not imply a Waymo RFS/challenge score until the official
  challenge tooling accepts and scores the package

## Bench2Drive Archive Probe

Before extracting route packages, select a small complete tarball and inspect
its members without writing dataset contents into the repository:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.probe_archive \
  "${DWC_BENCH2DRIVE_PACKAGE_ROOT}/DynamicObjectCrossing_Town11_Route20_Weather20.tar.gz" \
  --limit 40
'
```

Expected result:

- the command prints JSON with non-zero `regular_files`, `directories`, and
  `total_uncompressed_size`
- member names include route-level `camera`, `anno`, `expert_assessment`,
  `lidar`, and `radar` folders
- annotation JSON contains ego pose/speed/control fields and route command
  fields that can be mapped into StarVLA record JSONL
- this proves archive readability and field availability, but not trainability;
  trainability requires extracting a route subset into scratch, building a
  canonical manifest, validating it, and running finite `UniDriveVLACompat`
  loss

Build and validate a tiny canonical Bench2Drive manifest from one route archive:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.build_bench2drive_manifest \
  --archive "${DWC_BENCH2DRIVE_ROUTE_ARCHIVE}" \
  --output-dir "${STARVLA_DWC_WORKDIR}/bench2drive-route" \
  --camera-folder rgb_front \
  --camera-name front \
  --action-horizon 3 \
  --action-dim 6 \
  --limit 2 \
  --overwrite

"${STARVLA_PYTHON}" -m starVLA.tools.validate_manifest \
  "${STARVLA_DWC_WORKDIR}/bench2drive-route/manifest.jsonl"
'
```

Then run a finite-loss smoke against Bench2Drive-focused wrappers:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" - <<'"'"'PY'"'"'
from types import SimpleNamespace
import os
import torch

from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework

root = f"{os.environ['STARVLA_DWC_WORKDIR']}/bench2drive-route"
for framework_name in ("UniDriveVLACompat", "VLAWorldCompat"):
    cfg = SimpleNamespace(
        framework=SimpleNamespace(name=framework_name, action_horizon=3, action_dim=6, context_dim=16),
        datasets=SimpleNamespace(vla_data=SimpleNamespace(
            manifest_path=f"{root}/manifest.jsonl",
            window_root=root,
            image_root=root,
            image_size=(8, 8),
            include_state=True,
            per_device_batch_size=1,
            num_workers=0,
        )),
    )
    batch = next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
    model = build_framework(cfg)
    out = model.forward(batch)
    print(framework_name, float(out["action_loss"].detach()), bool(torch.isfinite(out["action_loss"])))
PY'
```

Export and validate the deterministic control/action bridge artifact before
attempting a CARLA closed-loop run. This is still a bridge contract, not a
driving-score artifact.

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.eval.bench2drive_eval export-control-jsonl \
  "${STARVLA_DWC_WORKDIR}/bench2drive-route/manifest.jsonl" \
  --output "${STARVLA_DWC_WORKDIR}/bench2drive-route/control_export.jsonl" \
  --model-name starvla_bench2drive_bridge

"${STARVLA_PYTHON}" -m starVLA.eval.bench2drive_eval validate-control-jsonl \
  "${STARVLA_DWC_WORKDIR}/bench2drive-route/control_export.jsonl"
'
```

Expected result:

- control export validation reports `ok: true`
- every row has bounded `steer`, `throttle`, and `brake`
- route id, route command, trajectory, and timestamp metadata survive export
- official Bench2Drive score remains pending until the CARLA benchmark runtime
  produces a normalized `starvla_bench2drive_score_artifact_v1` JSON

## NAVSIM Official PDMS/EPDMS Gate

Use fixed roots and shallow checks only:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
test -d "${DWC_OPENSCENE_ROOT}"
test -d "${NAVSIM_DEVKIT_ROOT}"
test -f "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score.py"
test -e "${NAVSIM_METRIC_CACHE}"
"${STARVLA_PYTHON}" - <<'"'"'PY'"'"'
import torch

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
PY'
```

If the DWC mount only contains NAVSIM v2 packages, extract the required public
split into scratch space first:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
mkdir -p "${STARVLA_DWC_WORKDIR}/openscene-navsim-v2"
tar -xzf "${DWC_OPENSCENE_PACKAGE_ROOT}/navsim-v2/navsim_v2.2_warmup_two_stage.tar.gz" \
  -C "${STARVLA_DWC_WORKDIR}/openscene-navsim-v2"
tar -xzf "${DWC_OPENSCENE_PACKAGE_ROOT}/navsim-v2/navsim_v2.2_navhard_two_stage_scene_pickles.tar.gz" \
  -C "${STARVLA_DWC_WORKDIR}/openscene-navsim-v2"
'
```

For `navhard_two_stage`, the current-sensor and history-sensor packages are
large. Extract them only when the corresponding metric cache and original
OpenScene log roots are available; otherwise run the agent/import preflight but
do not claim official PDMS/EPDMS.

Install the StarVLA NAVSIM agent config into the official devkit:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.prepare_navsim_openscene_layout \
  --source-root "${DWC_OPENSCENE_ROOT}" \
  --output-root "${DWC_OPENSCENE_LAYOUT_ROOT}" \
  --overwrite \
  --output "${STARVLA_DWC_WORKDIR}/navsim-official/openscene_layout.json"
"${STARVLA_PYTHON}" -m starVLA.tools.navsim_eval_env_preflight \
  --devkit-root "${NAVSIM_DEVKIT_ROOT}" \
  --env-root "${NAVSIM_EVAL_ENV_ROOT}" \
  --env-python "${NAVSIM_EVAL_PYTHON}" \
  --micromamba "${MICROMAMBA}" \
  --output "${STARVLA_DWC_WORKDIR}/navsim-official/eval_env_preflight.json"
"${STARVLA_PYTHON}" -m starVLA.tools.navsim_official_preflight \
  --dataset-root "${DWC_OPENSCENE_LAYOUT_ROOT}" \
  --devkit-root "${NAVSIM_DEVKIT_ROOT}" \
  --eval-python "${NAVSIM_EVAL_PYTHON}" \
  --package-root "${STARVLA_REPO}" \
  --metric-cache "${NAVSIM_METRIC_CACHE}" \
  --nuplan-maps-root "${NUPLAN_MAPS_ROOT}" \
  --output-dir "${STARVLA_DWC_WORKDIR}/navsim-official" \
  --starvla-agent-config "${STARVLA_REPO}/examples/NAVSIM/train_files/pdm_style_smoke.yaml" \
  --install-agent-config \
  --overwrite-agent-config \
  --output "${STARVLA_DWC_WORKDIR}/navsim-official/preflight.json"
'
```

Expected preflight result:

- `openscene_layout.json` reports `status: ready` and sets
  `OPENSCENE_DATA_ROOT` to `DWC_OPENSCENE_LAYOUT_ROOT`
- `eval_env_preflight.json` reports `status: ready`
- the NAVSIM eval Python is Python 3.9 and imports `hydra`, `omegaconf`,
  `nuplan`, and `navsim`
- `status: ready` only when extracted OpenScene layout, NAVSIM devkit
  entrypoint, metric-cache metadata, and runtime dependencies are all present
- `status: blocked` with `issues` and `next_actions` when a prerequisite is
  missing
- the report contains the exact official `run_pdm_score.py` command template
  and StarVLA runtime environment values
- when metric-cache metadata is missing, the report also contains a
  `metric_cache.command` entry for official `run_metric_caching.py` with the
  selected split and explicit cache path
- metric-cache commands should explicitly pass
  `force_feature_computation=false`; NAVSIM's upstream default is true, which is
  not a resumable default for long DWC/PPU runs
- `NUPLAN_MAPS_ROOT` must be set for metric-cache generation; current DWC audit
  found a candidate nuPlan maps root, but committed commands still use the env var
- this remains a launch-readiness artifact, not a PDMS/EPDMS metric claim

If metric-cache metadata is missing, first run a capped official cache smoke
from the same environment reported by preflight. This proves the OpenScene
layout, maps, NAVSIM devkit, and Python dependencies work before spending time
on the full cache:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${NAVSIM_DEVKIT_ROOT}"
OPENSCENE_DATA_ROOT="${DWC_OPENSCENE_LAYOUT_ROOT}" \
NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT}" \
NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT}" \
PYTHONPATH="${NAVSIM_DEVKIT_ROOT}" \
"${NAVSIM_EVAL_PYTHON}" navsim/planning/script/run_metric_caching.py \
  train_test_split=navhard_two_stage \
  train_test_split.scene_filter.max_scenes=2 \
  metric_cache_path="${STARVLA_DWC_WORKDIR}/navsim/metric_cache_smoke" \
  worker=single_machine_thread_pool \
  worker.use_process_pool=true \
  worker.max_workers="${NAVSIM_METRIC_CACHE_WORKERS:-8}" \
  force_feature_computation=false
'
```

Then build the full official cache. Use the local process pool by default and
keep `force_feature_computation=false` so interrupted runs can reuse existing
per-scenario cache files. NAVSIM still shards this split by log, so increasing
workers above the number of split logs may not add throughput without a custom
token-level sharder:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${NAVSIM_DEVKIT_ROOT}"
OPENSCENE_DATA_ROOT="${DWC_OPENSCENE_LAYOUT_ROOT}" \
NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT}" \
NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT}" \
PYTHONPATH="${NAVSIM_DEVKIT_ROOT}" \
  "${NAVSIM_EVAL_PYTHON}" navsim/planning/script/run_metric_caching.py \
  train_test_split=navhard_two_stage \
  metric_cache_path="${NAVSIM_METRIC_CACHE}" \
  worker=single_machine_thread_pool \
  worker.use_process_pool=true \
  worker.max_workers="${NAVSIM_METRIC_CACHE_WORKERS:-8}" \
  force_feature_computation=false
'
```

`NUPLAN_MAPS_ROOT` must point at the extracted directory containing
`nuplan-maps-v1.0.json`, not only the parent folder containing a maps zip.

The same preflight can install the Hydra config. If you want to run the install
step separately, use:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.install_navsim_agent_config \
  --devkit-root "${NAVSIM_DEVKIT_ROOT}" \
  --source-config examples/NAVSIM/eval_files/starvla_navsim_agent.yaml \
  --overwrite
'
```

Run the official evaluator from the NAVSIM devkit:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${NAVSIM_DEVKIT_ROOT}"
OPENSCENE_DATA_ROOT="${DWC_OPENSCENE_LAYOUT_ROOT}" \
NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT}" \
NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT}" \
PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${STARVLA_REPO}" \
STARVLA_NAVSIM_AGENT_CONFIG="${STARVLA_REPO}/examples/NAVSIM/train_files/pdm_style_smoke.yaml" \
STARVLA_NAVSIM_DEVICE="${STARVLA_NAVSIM_DEVICE:-cuda}" \
"${NAVSIM_EVAL_PYTHON}" navsim/planning/script/run_pdm_score.py \
  agent=starvla_navsim_agent \
  experiment_name=starvla_navsim_eval \
  train_test_split=navhard_two_stage \
  worker=sequential \
  metric_cache_path="${NAVSIM_METRIC_CACHE}" \
  synthetic_sensor_path="${DWC_OPENSCENE_LAYOUT_ROOT}/navhard_two_stage/sensor_blobs" \
  synthetic_scenes_path="${DWC_OPENSCENE_LAYOUT_ROOT}/navhard_two_stage/synthetic_scene_pickles"
'
```

Set `STARVLA_NAVSIM_CHECKPOINT` only when evaluating a trained checkpoint.

The official devkit writes a timestamped score CSV. Record that path in
`NAVSIM_SCORE_CSV` and convert it into the StarVLA metrics artifact before
running official gates:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.eval.navsim_score_artifact \
  "${NAVSIM_SCORE_CSV}" \
  --split navhard_two_stage \
  --claim-scope official \
  --output "${NAVSIM_METRICS_ARTIFACT}"
'
```

For capped scorer smoke, use a separate artifact and keep the claim scope
explicitly non-official:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.eval.navsim_score_artifact \
  "${NAVSIM_SCORE_CSV}" \
  --split navhard_two_stage \
  --claim-scope smoke \
  --max-scenes 2 \
  --output "${NAVSIM_SMOKE_METRICS_ARTIFACT}"

"${STARVLA_PYTHON}" -m starVLA.eval.unified_leaderboard \
  --output-dir "${STARVLA_DWC_WORKDIR}/unified-eval-smoke-navsim-official" \
  --output-json "${STARVLA_DWC_WORKDIR}/unified_eval_navsim_official_smoke.json" \
  --output-md "${STARVLA_DWC_WORKDIR}/unified_eval_navsim_official_smoke.md" \
  --navsim-score-artifact "${NAVSIM_SMOKE_METRICS_ARTIFACT}" \
  --include-official-gates \
  --navsim-metrics "${NAVSIM_SMOKE_METRICS_ARTIFACT}"
'
```

Expected capped-smoke result:

- the leaderboard contains an `official_navsim_smoke` comparison row with
  primary metric `score_mean`
- the official NAVSIM gate row remains `official_artifact_invalid` because the
  artifact is marked with `claim_scope=smoke` and `max_scenes=2`
- no capped score artifact can unlock `official_reproduction`

This is the first official benchmark gate. Do not claim NAVSIM PDMS/EPDMS
until the full devkit run finishes and the full-score metrics artifact is
converted with `--claim-scope official`.

Before running the official evaluator, audit whether the root is package-only
or an extracted evaluator layout:

```bash
ssh "${STARVLA_PPU_HOST}" 'set -e
cd "${STARVLA_REPO:-$PWD}"
"${STARVLA_PYTHON}" -m starVLA.tools.audit_dwc_gate_inputs \
  --openscene-root "${DWC_OPENSCENE_ROOT}" \
  --openscene-package-root "${DWC_OPENSCENE_PACKAGE_ROOT}" \
  --navsim-devkit-root "${NAVSIM_DEVKIT_ROOT}" \
  --navsim-metric-cache "${NAVSIM_METRIC_CACHE}" \
  --output "${STARVLA_DWC_WORKDIR}/audits/dwc_gate_inputs.json"
'
```

Expected result for official scoring:

- either `extracted_layout.navsim_logs`, `extracted_layout.test_navsim_logs`,
  `extracted_layout.trainval_navsim_logs`, or
  `extracted_layout.private_test_hard_navsim_log` is true
- either `extracted_layout.sensor_blobs`, `extracted_layout.test_sensor_blobs`,
  `extracted_layout.trainval_sensor_blobs`, or
  `extracted_layout.private_test_hard_navsim_sensor` is true
- `extracted_layout.navhard_sensor_blobs` is true for `navhard_two_stage`
- `extracted_layout.navhard_synthetic_scene_pickles` is true
- `metric_cache_metadata_exists` is true
- `official_eval_ready` is true

Current DWC/PPU evidence:

- latest open VLA/WMA expansion writes the earlier artifact at
  `${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/latest_open_vla_real_trainability_cpu_cuda.json`
  with 32 passing CPU/PPU rows for 16 newly cloned public-source frameworks:
  `AlphaDriveCompat`, `CoReVLACompat`, `ColaVLACompat`, `DriveLaWCompat`,
  `DriveMRPCompat`, `DriveMoECompat`, `LiDriveDreamer4DCompat`,
  `LiDriveVLMCompat`, `LiGaussianADCompat`, `LiGeoDriveCompat`,
  `LiReconDreamerCompat`, `OpenREADCompat`, `ReflectDriveCompat`,
  `WAMDiffPlanner`, `WAMFlowPlanner`, and `WorldSplatCompat`; the newest
  artifact at
  `${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/new-48/new_open_vla_trainability_cpu_cuda.json`
  adds 10 passing CPU/PPU rows for `AutoDriveR2Compat`, `FSDriveCompat`,
  `KnowValCompat`, `ExploreVLACompat`, and `World4DriveCompat`
- combined strict real/private coverage at
  `${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/combined_strict/trainability_index_48_real.json`
  is the historical 48-framework real-data artifact; the current public matrix
  has 50 trainable reproduction frameworks, and the two newest public-source
  compatibility rows still need DWC CPU/PPU rows before this artifact can be
  superseded
- strict DWC SOTA readiness at
  `${STARVLA_DWC_WORKDIR}/latest-open-vla-expansion/combined_strict/dwc_sota_readiness_48_real_bench2drive_dual.json`
  keeps 48/50 real trainability separate from 0 faithful SOTA claims; the
  current matrix has 21 official-metric-comparable frameworks, 7
  schema-ready/metric-pending frameworks, 2 ready official gates, 2 pending
  official gates, and 6/8 datasets with real/private trainability evidence
- public P0/P1/P2 fixture trainability smoke passes on DWC for 8 dataset
  fixtures and 27 framework combinations on both CPU and PPU/CUDA, producing
  54 passing loss/backward/parameter-update rows under scratch; this
  pre-latest-expansion matrix covers all 19 earlier planned reproduction
  frameworks plus P2 base trajectory smokes
- the pre-latest-expansion training/eval coverage report on DWC reads the
  expanded trainability artifact, the unified eval board, and official gates,
  then reports
  19/19 planned reproduction frameworks trainable; when the full NAVSIM
  official artifact is supplied the overall status is
  `trainability_and_some_official_metrics_ready`
- fixed OpenScene root probe has found compressed NAVSIM/NAVSIM v2 packages and
  an extracted OpenScene-style DWC root with trainval/test/private logs,
  sensor blobs, and `navhard_two_stage` synthetic sensor/scene directories
- fixed NAVSIM devkit checkout probe has found the official
  `run_pdm_score.py` entrypoint
- StarVLA agent config installation into the devkit Hydra tree passes
- `StarVLANAVSIMAgent` imports with the devkit on `PYTHONPATH`
- NAVSIM eval-environment preflight writes
  `${STARVLA_DWC_WORKDIR}/navsim-official/eval_env_preflight.json`; current
  DWC status is `ready` for the isolated Python 3.9 eval environment used by
  the capped smoke
- NAVSIM official preflight writes both a full-gate preflight and a capped-smoke
  preflight; the capped-smoke preflight is `ready`, and the full-gate preflight
  is now ready when the completed metric-cache metadata is supplied
- Torch CUDA probe reports available devices on the PPU host
- nuScenes-mini raw-table gate passes with two `CAM_FRONT` windows generated
  into scratch space, a clean manifest validation report, and finite CPU/CUDA
  `action_loss` from `DrivingTrajectorySmoke`
- the same generated nuScenes-mini manifest also returns finite CPU/CUDA
  `action_loss` for `QwenDrivingTrajectory` and `DriveWorldVLACompat`
- the expanded standard real-manifest trainability artifact covers
  nuScenes-mini, Waymo E2E, and Bench2Drive with 28 passing CPU/PPU rows
  across 14 planned framework entries, including direct VLA, diffusion, WMA,
  UniDrive-style, VLAWorld-style, LVDrive-style, StyleVLA-style, and emerging
  compatibility entries
- NAVSIM trainval log gate builds a two-window canonical manifest from real
  OpenScene/NAVSIM trainval logs and sensor blobs, validates 6/6 future target
  steps, and returns 10 passing CPU/PPU rows across `DrivingPDMPlanner`,
  `DrivingTransFuserPlanner`, `LaSTVLACompat`, `ReasoningVLACompat`, and
  `AlpamayoReasoningCompat`
- the third-party VLA expansion gate writes clean per-device artifacts under
  `${STARVLA_DWC_WORKDIR}/third-party-vla-expanded`: NAVSIM passes
  `OneVLCompat`, `ReCogDriveCompat`, `DriveVLAW0Compat`, and `VGGDriveCompat`;
  nuScenes passes `EvoDriveVLACompat` and `ImpromptuVLACompat`; Bench2Drive
  passes `MindDriveCompat`; all seven rows pass on both CPU and PPU/CUDA with
  finite loss, backward, and parameter-update evidence
- the combined strict real-manifest coverage report ingests the previous
  real P0/P1/P2 artifacts, the third-party expansion artifacts, ChainFlow, the
  open VLA/WMA expansion artifacts, the newest company/university open-source
  DWC refresh, and the latest public-source strict DWC gate, then reports all
  61 planned trainable framework rows as real-trainable; official metric and
  faithful-reproduction claims remain separately gated
- the strict SOTA readiness report now records `datasets_with_trainability=6`;
  AV2 and KITTI-360 remain the two missing P2 dataset-level real/private gates
- a fixed shallow probe of the public dataset root found trainable roots or
  package/download traces for Waymo E2E/WOD, Bench2Drive, KITTI-360 fallback,
  nuPlan, PandaSet, OpenScene/NAVSIM, and nuScenes; a standard AV2 sensor root
  is still missing, the inspected AV2 unstructured shard is image QA/VQA rather
  than trajectory supervision, and KITTI-360 still needs a confirmed standard
  raw root plus a dedicated manifest conversion gate
- Waymo E2E TFRecord framing and E2EDFrame proto conversion pass on a mounted
  train shard without TensorFlow, producing a clean two-window canonical
  manifest and finite CPU/CUDA losses for `DiffusionLTFPlanner` and
  `CoWorldVLACompat`
- Bench2Drive archive probe passes on a complete route tarball found in the DWC
  package root, with thousands of regular files, route directories, and
  camera/annotation/expert/lidar/radar members; `anno/00000.json.gz` contains
  ego pose, speed, control, and route-command fields suitable for a tiny
  record exporter
- Bench2Drive tiny route trainability passes by converting two route frames into
  a canonical manifest with `front` camera images and ego-frame trajectory
  targets, then returning finite CPU/CUDA `action_loss` for
  `DrivingTrajectorySmoke`, `UniDriveVLACompat`, `VLAWorldCompat`,
  `LVDriveCompat`, and `StyleVLACompat`
- PandaSet py123d tiny gate passes by converting DWC raw log 001 into a
  two-record canonical manifest with six camera streams and `[3, 6]` trajectory
  targets, then returning finite CPU/CUDA `action_loss` for
  `DrivingTrajectorySmoke` and `DriveWorldVLACompat`
- DWC gate input audit writes a public-safe JSON report under scratch and
  NAVSIM now has a ready official layout, ready capped metric-cache metadata,
  and a capped `run_pdm_score.py` CSV smoke converted into
  `official_navsim_smoke` with 21 valid rows and `score_mean=0.3852185683578039`;
  Waymo trainability is ready when `waymo_e2e_proto` is importable
- NAVSIM full official metric-cache generation and full `run_pdm_score.py`
  scoring have passed on DWC for the reference StarVLA config: 5912 successful
  scenarios, zero failed scenarios, and a valid PDMS artifact parsed from the
  `extended_pdm_score_combined` summary row
- latest unified leaderboard generation writes 8 cross-dataset rows with 5
  passing rows and 3 pending official/non-primary rows; the row set includes
  official NAVSIM PDMS, Waymo submission-ready/RFS-pending, and Bench2Drive
  control-export-ready/closed-loop-metric-pending status
- when the full NAVSIM scorer artifact is supplied, official benchmark gates
  report 1/4 ready and 3/4 pending; the Waymo row is now
  `submission_ready_metric_pending` when the SDK-free E2ED submission JSON is
  supplied, and an official RFS score is still required before that claim can
  be promoted
- implementation evidence ledger generation now combines DWC real/private
  trainability, unified leaderboard rows, and official benchmark gates into one
  machine-readable readiness report; the historical strict training/eval
  coverage report records 48 trainable reproduction frameworks, 104
  trainability rows, 2 official-ready gates, and 2 pending official gates
- strict real/private coverage reads nuScenes, NAVSIM trainval, Waymo E2E,
  Bench2Drive, nuPlan, PandaSet, ChainFlow, and latest open VLA/WMA expansion
  artifacts, then reports the previous 48 planned reproduction frameworks
  trainable; rerun it with UniWorldVLACompat and SimLingoCompat to promote the
  current 50-framework public matrix to strict DWC coverage
- the stricter Waymo gate now requires both an RFS metric artifact and a
  submission artifact; a bare `rfs` JSON can no longer promote an official
  Waymo claim
- the refreshed public fixture trainability artifact reports 51/51 passing
  CPU rows across 8 public fixture cases when run with `--include-p2`,
  including the latest cloned open VLA/WMA compatibility rows
- the pre-latest-expansion one-command review evidence bundle at
  `${STARVLA_DWC_WORKDIR}/review_evidence_public_full` reports 27/27 CPU
  trainability rows passing across 8 public fixture cases, 19/19 planned
  reproduction frameworks trainable, no missing reproduction frameworks, 8
  unified leaderboard rows, and generated blocker, remediation, SOTA readiness,
  algorithm promotion, traceability, and implementation-ledger artifacts
- the pre-latest-expansion DWC reference review evidence bundle at
  `${STARVLA_DWC_WORKDIR}/review_evidence_dwc_reference_full`, when supplied
  with the NAVSIM full official metrics artifact, Waymo submission artifact,
  and Bench2Drive control export, reports 1/4 official benchmark gates ready,
  3/4 official gates pending, 19/19 planned reproduction frameworks trainable,
  5 official-metric-comparable frameworks, 5 metric-ready rows requiring claim
  review, 8 rows still blocked by official metric prerequisites, and 6 ordered
  remediation steps
- Waymo RFS artifacts must now be normalized through
  `python3 -m starVLA.eval.waymo_rfs_artifact` before any official gate can
  promote Waymo; a bare JSON containing only `rfs` remains invalid so scorer
  scratch output is not confused with an official claim artifact
- Bench2Drive official gates require both artifacts: a normalized
  `starvla_bench2drive_score_artifact_v1` score from CARLA closed-loop runtime
  and a valid `BENCH2DRIVE_CONTROL_EXPORT` JSONL accepted by
  `starVLA.eval.bench2drive_eval`; score-only artifacts remain pending
- the default remote Python probe did not find `py123d`; use an explicit
  `PY123D_PYTHON` interpreter for py123d conversion instead of assuming the
  StarVLA/Torch runtime contains it
- full official NAVSIM scoring is proven for the reference config; every future
  checkpoint/config still needs its own full-split metrics artifact before a
  public PDMS/EPDMS claim

## Acceptance Criteria

- Public Gate B validators pass locally.
- DWC fixed-root probe passes on the PPU host.
- A tiny real-data manifest is generated into scratch space.
- The generated manifest validates with no missing images, empty targets, bad
  masks, unsupported schema, or accidental private paths in committed files.
- A tiny real-data batch reaches a registered framework and returns finite
  `action_loss`.
- The NAVSIM official agent config can be installed into a devkit and the
  official Python entrypoint can run far enough to emit a metrics artifact.
- `python3 -m starVLA.tools.build_review_evidence_bundle --output-dir
  outputs/review_evidence` can build the public fixture trainability,
  leaderboard, official gate, official blocker, remediation, SOTA-readiness,
  algorithm-promotion, traceability, and implementation-ledger artifacts with
  one command for reviewer inspection.
- `python3 -m starVLA.tools.implementation_evidence_ledger` can refresh the
  unified implementation readiness report from DWC trainability, leaderboard,
  and official-gate artifacts.
- Any real training run stores output under scratch/checkpoint directories that
  are ignored by git.
