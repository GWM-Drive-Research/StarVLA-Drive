# StarVLA-Drive Example

This folder contains the public smoke path for the autonomous-driving stack.
It uses the canonical `CanonicalDrivingWindow + manifest` contract, not a
dataset-specific training API.

## Load The Fixture

```bash
python3 - <<'PY'
from starVLA.dataloader.manifest_dataset import DrivingManifestDataset

dataset = DrivingManifestDataset(
    "examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl",
    window_root="examples/nuScenes/fixtures/manifest_smoke",
    image_size=(64, 64),
    include_state=True,
)
sample = dataset[0]
print(sample["lang"], sample["action"].shape, sample["state"].shape)
PY
```

Expected output:

```text
follow the route (3, 6) (1, 3)
```

## py123d Export Flow

`py123d` should be used offline to read converted Arrow logs and export
StarVLA-Drive windows. Training workers should read the resulting manifest.

```python
from py123d.api import SceneFilter, get_filtered_scenes

from starVLA.adapters import Py123DWindowConfig, write_manifest_from_py123d_scenes

scene_filter = SceneFilter(
    datasets=["nuscenes"],
    split_names=["nuscenes_train"],
    future_num_iterations=16,
    required_scene_modalities=["camera:any"],
    max_num_scenes=128,
)
scenes = get_filtered_scenes(scene_filter, data_root="/path/to/py123d_data")

write_manifest_from_py123d_scenes(
    scenes,
    "outputs/nuscenes_train_smoke",
    Py123DWindowConfig(
        camera_ids=("pcam_f0",),
        action_horizon=16,
        action_dim=6,
        navigation_text="follow the route",
    ),
    overwrite=True,
)
```

`/path/to/py123d_data` is the py123d-converted root with `logs/` and `maps/`.
The output directory contains:

```text
manifest.jsonl
windows/*.json
images/*.{png,jpg}
```

Point `cfg.datasets.vla_data.manifest_path` at `manifest.jsonl` and use
`dataset_py=manifest_dataset` to enter the existing StarVLA dataloader
builder.

## Full Training Templates

The `train_files/*_full.yaml` configs are full-run templates for nuScenes
trajectory training. They intentionally keep public fixture paths as defaults;
real dataset paths should be supplied by CLI overrides or local launcher
environment variables:

```bash
accelerate launch --num_processes 16 --mixed_precision bf16 \
  starVLA/training/train_starvla.py \
  --config_yaml examples/nuScenes/train_files/opendrive_vla_compat_full.yaml \
  run_id=starvla_nusc_opendrive_full \
  run_root_dir=/path/to/runs \
  datasets.vla_data.manifest_path=/path/to/train/manifest.jsonl \
  datasets.vla_data.window_root=/path/to/train \
  datasets.vla_data.image_root=/path/to/train
```

For model-side validation after training, use the StarVLA open-loop planning
metric artifact:

```bash
python3 -m starVLA.eval.nuscenes_planning_eval \
  --config-yaml examples/nuScenes/train_files/opendrive_vla_compat_full.yaml \
  --manifest-path /path/to/val/manifest.jsonl \
  --window-root /path/to/val \
  --image-root /path/to/val \
  --checkpoint-path /path/to/runs/starvla_nusc_opendrive_full/final_model \
  --output-path /path/to/runs/starvla_nusc_opendrive_full/nuscenes_val_planning_metrics.json
```

This reports `l2_1s`, `l2_2s`, `l2_3s`, and `l2_avg` in the same table shape
used by common nuScenes planning papers. Collision-rate metrics remain a
separate official-eval integration because the current canonical raw nuScenes
builder does not yet export agent occupancy around the predicted ego path.
