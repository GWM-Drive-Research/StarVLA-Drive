# OpenDriveVLACompat Reproduction Dossier

## Scope

- Family: OpenDriveVLA compatibility
- Dataset: nuScenes mini
- Adapter: `nuscenes`
- StarVLA config: `examples/nuScenes/train_files/opendrive_vla_compat_smoke.yaml`
- Manifest: `examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl`
- Window root: `examples/nuScenes/fixtures/manifest_smoke`
- Recipe template: `opendrivevlacompat.recipe.json`
- Upstream reference: https://github.com/DriveVLA/OpenDriveVLA
- Current status: 2D/3D visual-alignment compatibility skeleton over canonical scene context

## Required Evidence

- `upstream_revision`
- `recipe_doc`
- `config_mapping`
- `checkpoint_or_training_recipe`
- `official_metric_artifact`
- `license_note`

## Metric Gate

- Public metric gate: nuScenes open-loop debug plus NAVSIM transfer gate
- Official metric artifact: `${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/opendrivevlacompat.json`
- Official metric command: `pending_official_metric_command`

## Next Evidence

- `map released OpenDriveVLA input fields into canonical camera/map/trajectory records`
- `run real nuScenes-mini finite-loss gate before first-class reproduction claims`

## Review Fields

- `artifact_status`
- `approved_claim_level`
- `claim_review_status`

## Training Commands

- Public trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case nuscenes_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/opendrivevlacompat.json --framework OpenDriveVLACompat`
- DWC trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case nuscenes_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/opendrivevlacompat_dwc.json --framework OpenDriveVLACompat --nuscenes-manifest "$STARVLA_DWC_NUSCENES_MANIFEST" --nuscenes-root "$STARVLA_DWC_NUSCENES_WINDOW_ROOT"`
- DWC train: `python3 -m starVLA.training.train_starvla --config_yaml examples/nuScenes/train_files/opendrive_vla_compat_smoke.yaml --run_id=${STARVLA_RUN_ID:-starvla_drive_opendrivevlacompat} --run_root_dir=${STARVLA_RUN_ROOT:-outputs/train} --seed=42 --wandb_entity=${WANDB_ENTITY:-starvla} --wandb_project=${WANDB_PROJECT:-starvla-drive} --is_debug=false --version_id=0.21 --datasets.vla_data.manifest_path="$STARVLA_DWC_NUSCENES_MANIFEST" --datasets.vla_data.window_root="$STARVLA_DWC_NUSCENES_WINDOW_ROOT" --datasets.vla_data.image_root="$STARVLA_DWC_NUSCENES_WINDOW_ROOT"`

## Override Snippet

Keep this snippet conservative until the artifacts are actually verified.

```json
{
  "approved_claim_level": "smoke_or_compatibility",
  "artifact_status": "planned",
  "checkpoint_or_training_recipe": "docs/reproductions/opendrivevlacompat.recipe.json",
  "claim_review_status": "pending_review",
  "config_mapping": "examples/nuScenes/train_files/opendrive_vla_compat_smoke.yaml",
  "framework": "OpenDriveVLACompat",
  "license_note": "pending_license_review",
  "official_metric_artifact": "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/opendrivevlacompat.json",
  "recipe_doc": "docs/reproductions/opendrivevlacompat.md",
  "upstream_revision": "pending_upstream_revision"
}
```

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.
