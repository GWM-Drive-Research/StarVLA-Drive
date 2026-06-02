# Dataset Adapters

Dataset adapters normalize source records into `CanonicalDrivingWindow +
manifest`. The public training code reads the manifest only.

## Public Fixture Commands

Validate all public smoke manifests:

```bash
python3 -m starVLA.tools.validate_manifest \
  examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl \
  examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl \
  examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl \
  examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl
```

Load one manifest batch:

```bash
python3 - <<'PY'
from types import SimpleNamespace

from starVLA.dataloader import build_dataloader

cfg = SimpleNamespace(
    datasets=SimpleNamespace(
        vla_data=SimpleNamespace(
            manifest_path="examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl",
            window_root="examples/NAVSIM/fixtures/manifest_smoke",
            image_size=(64, 64),
            include_state=True,
            per_device_batch_size=1,
            num_workers=0,
        )
    )
)

batch = next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
print(batch[0]["dataset"], batch[0]["action"].shape)
PY
```

## Adapter Modules

- `starVLA/adapters/py123d_adapter.py`: upstream py123d scene/JSONL bridge
- `starVLA/adapters/navsim_adapter.py`: NAVSIM/OpenScene-style records
- `starVLA/adapters/nuscenes_adapter.py`: nuScenes-style records
- `starVLA/adapters/waymo_e2e_adapter.py`: Waymo E2E-style records
- `starVLA/adapters/bench2drive_adapter.py`: Bench2Drive-style records

The record adapters accept small mapping records for fixture generation and
tests. Real dataset bridges should map source APIs into these explicit fields
or directly into `CanonicalDrivingWindow`.

The dataset trainability matrix is structured in `starVLA/dataset_plan.py`.
The private DWC/PPU gate matrix is structured in `starVLA/dwc_gate_plan.py`.
The concrete gate execution queue is structured in
`starVLA/gate_execution_plan.py`.
Use the full review packet when deciding whether a dataset is only
fixture-backed, real-data trainable, or benchmark-validated:

```bash
python3 -m starVLA.tools.export_review_plan --format markdown
```

The dataset-only matrix remains available for focused inspection:

```bash
python3 -m starVLA.tools.export_dataset_matrix --format markdown
```

## Dataset Matrix

| Dataset | Priority | Adapter | Public Config | Status | Metric Gate | Next Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| NAVSIM/OpenScene | P0 | `starVLA/adapters/navsim_adapter.py` | `examples/NAVSIM/train_files/manifest_smoke.yaml` | public fixture trainable; DWC trainval tiny gate passed; DWC full official NAVSIM score artifact validated | official NAVSIM PDMS/EPDMS artifact | expand the NAVSIM trainval manifest beyond the two-window gate<br>rerun official NAVSIM PDMS/EPDMS for each promoted checkpoint/config before public claims |
| nuScenes mini | P0 | `starVLA/adapters/nuscenes_adapter.py` | `examples/nuScenes/train_files/manifest_smoke.yaml` | public fixture trainable; DWC raw-table tiny gate passed for nuScenes-mini | debug open-loop ADE/FDE only | expand raw-table gate beyond two CAM_FRONT windows<br>add debug open-loop ADE/FDE smoke on generated mini manifests |
| Waymo E2E/WOD-E2E | P1 | `starVLA/adapters/waymo_e2e_adapter.py` | `examples/WaymoE2E/train_files/manifest_smoke.yaml` | public fixture trainable; DWC E2EDFrame tiny gate passed; SDK-free submission export ready; official RFS pending | Waymo RFS/challenge export | scale small-shard conversion into repeatable manifest shards<br>validate official protobuf/RFS packaging in a Waymo SDK runtime |
| Bench2Drive | P1 | `starVLA/adapters/bench2drive_adapter.py` | `examples/Bench2Drive/train_files/manifest_smoke.yaml` | public fixture trainable; DWC route tiny gate passed; control export validates; CARLA closed-loop score pending | CARLA closed-loop driving score | increase real route/sample limits beyond the tiny gate<br>wire Bench2Drive CARLA closed-loop agent bridge and normalize score artifacts |
| Argoverse 2 | P2 | `starVLA/adapters/py123d_adapter.py` | `examples/Argoverse2/train_files/manifest_smoke.yaml` | public fixture trainable; current DWC audit is missing a standard AV2 sensor root; inspected unstructured shard is image QA/VQA only; pretraining-only manifest gate exists; trajectory py123d export pending | open-loop smoke | locate or extract a standard AV2 sensor root with ego future trajectory labels<br>validate AV2 real manifest through manifest_dataset |
| nuPlan | P2 | `starVLA/adapters/py123d_adapter.py plus starVLA/tools/build_nuplan_manifest.py` | `examples/nuPlan/train_files/manifest_smoke.yaml` | public fixture trainable; DWC nuPlan mini converted-pickle tiny gate passed | open-loop smoke, later NAVSIM-style planner analysis | expand the mounted nuPlan converted-pickle gate beyond two frames<br>add route/map-heavy open-loop metric smoke on generated nuPlan manifests |
| KITTI-360 | P2 | `starVLA/adapters/py123d_adapter.py` | `examples/KITTI360/train_files/manifest_smoke.yaml` | public fixture trainable; DWC fallback roots are visible but not confirmed as standard raw KITTI-360 for py123d; pretraining-only world-feature gate exists; real trajectory-action manifest trainability pending | smoke only | locate or extract a standard KITTI-360 raw sample root<br>run py123d row export on that mounted sample<br>validate world/perception availability flags on real manifests |
| PandaSet | P2 | `starVLA/adapters/py123d_adapter.py` | `examples/PandaSet/train_files/manifest_smoke.yaml` | public fixture trainable; DWC PandaSet log 001 builds a py123d-backed canonical manifest and passes CPU/PPU trainability | smoke only | expand the PandaSet py123d gate beyond the two-window smoke<br>validate camera/lidar/world target availability flags on larger real manifests |
| Physical-AI/Alpamayo-style data | private_gated | `future reasoning-data adapter` | planned | planned private/license-gated dataset | NAVSIM transfer plus explanation audit | confirm licensing and access boundaries<br>define reasoning prompt and explanation target schema |

## Unified JSONL Records Builder

Use `build_manifest_from_records` when a dataset bridge already exports one
JSON object per trainable sample with canonical record fields:

```bash
python3 -m starVLA.tools.build_manifest_from_records \
  --dataset navsim \
  --input-jsonl "${STARVLA_RECORDS_JSONL}" \
  --output-dir "${STARVLA_OUTPUT_DIR}" \
  --split mini_train \
  --action-horizon 16 \
  --action-dim 6 \
  --overwrite
```

Supported dataset adapters are `navsim`, `nuscenes`, `waymo_e2e`, and
`bench2drive`. The tool writes:

```text
${STARVLA_OUTPUT_DIR}/
  manifest.jsonl
  windows/*.json
```

Input records should use relative camera paths that resolve from
`${STARVLA_OUTPUT_DIR}` after conversion. A minimal row is:

```json
{
  "scene_id": "scene-1",
  "sample_id": "sample-1",
  "timestamp_ns": 1000000,
  "camera_paths": {"front": "images/front.png"},
  "ego_pose_xy_yaw": [0.0, 0.0, 0.0],
  "future_trajectory": [[1.0, 0.0, 0.0, 3.0, 0.0, 1.0]],
  "command": "follow the route"
}
```

This builder is the common bridge for NAVSIM/OpenScene exports, py123d-derived
nuScenes records, Waymo E2E/WOD-E2E records, and Bench2Drive route records once
their raw APIs have been normalized into the explicit fields above.

## NAVSIM Trainval Log Tiny Builder

For real-data NAVSIM trainability gates, use the trainval log builder rather
than the `navhard_two_stage` synthetic-scene evaluation pickles. The trainval
logs contain consecutive ego poses, camera metadata, and sensor blob paths, so
they can produce supervised future trajectory targets:

```bash
python3 -m starVLA.tools.build_navsim_manifest \
  --log-root "${DWC_NAVSIM_TRAINVAL_LOG_ROOT}" \
  --sensor-root "${DWC_NAVSIM_TRAINVAL_SENSOR_ROOT}" \
  --output-dir "${STARVLA_DWC_WORKDIR}/navsim-trainval" \
  --camera-channel CAM_F0 \
  --action-horizon 3 \
  --action-dim 6 \
  --limit 2 \
  --overwrite

python3 -m starVLA.tools.validate_manifest \
  "${STARVLA_DWC_WORKDIR}/navsim-trainval/manifest.jsonl"
```

The builder copies selected camera frames into scratch, converts consecutive
global ego poses into ego-frame future trajectory labels, and writes only
relative artifact paths inside windows/manifests. It does not import `navsim`
or `nuplan-devkit`; official NAVSIM PDMS/EPDMS scoring remains a separate
eval gate.

## Raw nuScenes Tiny Builder

For real-data smoke gates where raw nuScenes tables are already mounted, use:

```bash
python3 -m starVLA.tools.build_nuscenes_manifest \
  --data-root "${DWC_NUSCENES_ROOT}" \
  --output-dir "${STARVLA_DWC_WORKDIR}/nuscenes-mini" \
  --version v1.0-mini \
  --camera-channel CAM_FRONT \
  --action-horizon 3 \
  --limit 2 \
  --overwrite
```

The builder reads official nuScenes JSON tables directly, copies selected
camera images into the output directory, and writes only relative artifact
paths inside windows/manifests.

## nuPlan Converted-Pickle Tiny Builder

For DWC nuPlan mini samples that already expose converted planning rows, use:

```bash
python3 -m starVLA.tools.build_nuplan_manifest \
  --data-root "${DWC_NUPLAN_ROOT}/nuplan-mini-sample" \
  --output-dir "${STARVLA_DWC_WORKDIR}/nuplan-mini" \
  --camera-channel CAM_F0 \
  --action-horizon 3 \
  --action-dim 6 \
  --limit 2 \
  --overwrite

python3 -m starVLA.tools.validate_manifest \
  "${STARVLA_DWC_WORKDIR}/nuplan-mini/manifest.jsonl"
```

The builder reads `converted_data/*.pkl`, uses `gt_ego_fut_trajs` and
`gt_ego_fut_masks` as ego-frame trajectory supervision, copies selected camera
frames into scratch, and writes only relative artifact paths inside
windows/manifests. It does not import py123d or nuplan-devkit.

## Bench2Drive Route Archive Builder

For Bench2Drive route packages, use the dependency-light archive builder:

```bash
python3 -m starVLA.tools.build_bench2drive_manifest \
  --archive "${DWC_BENCH2DRIVE_PACKAGE_ROOT}/ROUTE_NAME.tar.gz" \
  --output-dir "${STARVLA_DWC_WORKDIR}/bench2drive-route" \
  --camera-folder rgb_front \
  --action-horizon 3 \
  --action-dim 6 \
  --limit 2 \
  --overwrite

python3 -m starVLA.tools.validate_manifest \
  "${STARVLA_DWC_WORKDIR}/bench2drive-route/manifest.jsonl"
```

The builder reads `anno/*.json.gz`, extracts selected front camera frames into
the output directory, converts world-frame future ego poses to ego-frame
trajectory targets, and records only the route archive name in metadata.

## py123d Boundary

`py123d` is optional and upstream. Keep it out of training imports.

The intended flow is:

```text
raw/open dataset -> py123d or dataset-native reader -> StarVLA adapter
  -> windows/*.json + images/* + manifest.jsonl
  -> dataset_py=manifest_dataset
```

For DWC/PPU validation, use `docs/dwc_ppu_validation.md`. Do not commit
concrete private roots, generated private manifests, downloaded datasets, or
credentials.

## Required Adapter Checks

Every new adapter should provide:

- a public fixture or synthetic test record
- manifest writer
- `validate_manifest` pass
- dataloader batch smoke
- no private paths in committed YAML, JSONL, docs, or examples
