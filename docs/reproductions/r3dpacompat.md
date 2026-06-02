# R3DPACompat Reproduction Dossier

## Scope

- Family: R3DPA compatibility
- Dataset: KITTI-360
- Adapter: `kitti360`
- StarVLA config: `examples/KITTI360/train_files/r3dpa_compat_smoke.yaml`
- Manifest: `examples/KITTI360/fixtures/manifest_smoke/manifest.jsonl`
- Window root: `examples/KITTI360/fixtures/manifest_smoke`
- Recipe template: `r3dpacompat.recipe.json`
- Upstream reference: https://github.com/valeoai/R3DPA
- Current status: P2 WMA/pretraining skeleton over the KITTI-360 canonical fixture

## Required Evidence

- `upstream_revision`
- `recipe_doc`
- `config_mapping`
- `checkpoint_or_training_recipe`
- `official_metric_artifact`
- `license_note`

## Metric Gate

- Public metric gate: KITTI-360 LiDAR scene generation
- Official metric artifact: `${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/r3dpacompat.json`
- Official metric command: `pending_official_metric_command`

## Next Evidence

- `map LiDAR/range-image generation targets into optional canonical world labels`
- `do not count KITTI-360 as trajectory-action DWC ready until standard raw roots are confirmed`

## Review Fields

- `artifact_status`
- `approved_claim_level`
- `claim_review_status`

## Training Commands

- Public trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --include-p2 --case kitti360_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/r3dpacompat.json --framework R3DPACompat`
- DWC trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --include-p2 --case kitti360_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/r3dpacompat_dwc.json --framework R3DPACompat --kitti360-manifest "$STARVLA_DWC_KITTI360_MANIFEST" --kitti360-root "$STARVLA_DWC_KITTI360_WINDOW_ROOT"`
- DWC train: `python3 -m starVLA.training.train_starvla --config_yaml examples/KITTI360/train_files/r3dpa_compat_smoke.yaml --run_id=${STARVLA_RUN_ID:-starvla_drive_r3dpacompat} --run_root_dir=${STARVLA_RUN_ROOT:-outputs/train} --seed=42 --wandb_entity=${WANDB_ENTITY:-starvla} --wandb_project=${WANDB_PROJECT:-starvla-drive} --is_debug=false --version_id=0.21 --datasets.vla_data.manifest_path="$STARVLA_DWC_KITTI360_MANIFEST" --datasets.vla_data.window_root="$STARVLA_DWC_KITTI360_WINDOW_ROOT" --datasets.vla_data.image_root="$STARVLA_DWC_KITTI360_WINDOW_ROOT"`

## Override Snippet

Keep this snippet conservative until the artifacts are actually verified.

```json
{
  "approved_claim_level": "smoke_or_compatibility",
  "artifact_status": "planned",
  "checkpoint_or_training_recipe": "docs/reproductions/r3dpacompat.recipe.json",
  "claim_review_status": "pending_review",
  "config_mapping": "examples/KITTI360/train_files/r3dpa_compat_smoke.yaml",
  "framework": "R3DPACompat",
  "license_note": "pending_license_review",
  "official_metric_artifact": "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/r3dpacompat.json",
  "recipe_doc": "docs/reproductions/r3dpacompat.md",
  "upstream_revision": "pending_upstream_revision"
}
```

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.
