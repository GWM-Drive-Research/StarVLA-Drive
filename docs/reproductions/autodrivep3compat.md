# AutoDriveP3Compat Reproduction Dossier

## Scope

- Family: AutoDrive-P3 compatibility
- Dataset: NAVSIM/OpenScene
- Adapter: `navsim`
- StarVLA config: `examples/NAVSIM/train_files/autodrive_p3_compat_smoke.yaml`
- Manifest: `examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl`
- Window root: `examples/NAVSIM/fixtures/manifest_smoke`
- Recipe template: `autodrivep3compat.recipe.json`
- Upstream reference: https://github.com/haha-yuki-haha/AutoDrive-P3
- Current status: perception-prediction-planning skeleton

## Required Evidence

- `upstream_revision`
- `recipe_doc`
- `config_mapping`
- `checkpoint_or_training_recipe`
- `official_metric_artifact`
- `license_note`

## Metric Gate

- Public metric gate: NAVSIM PDMS plus nuScenes planning
- Official metric artifact: `${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/autodrivep3compat.json`
- Official metric command: `pending_official_metric_command`

## Next Evidence

- `map perception and prediction auxiliary labels into optional canonical world targets`
- `separate planning loss from perception/prediction auxiliary metrics`

## Review Fields

- `artifact_status`
- `approved_claim_level`
- `claim_review_status`

## Training Commands

- Public trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case navsim_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/autodrivep3compat.json --framework AutoDriveP3Compat`
- DWC trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case navsim_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/autodrivep3compat_dwc.json --framework AutoDriveP3Compat --navsim-manifest "$STARVLA_DWC_NAVSIM_MANIFEST" --navsim-root "$STARVLA_DWC_NAVSIM_WINDOW_ROOT"`
- DWC train: `python3 -m starVLA.training.train_starvla --config_yaml examples/NAVSIM/train_files/autodrive_p3_compat_smoke.yaml --run_id=${STARVLA_RUN_ID:-starvla_drive_autodrivep3compat} --run_root_dir=${STARVLA_RUN_ROOT:-outputs/train} --seed=42 --wandb_entity=${WANDB_ENTITY:-starvla} --wandb_project=${WANDB_PROJECT:-starvla-drive} --is_debug=false --version_id=0.21 --datasets.vla_data.manifest_path="$STARVLA_DWC_NAVSIM_MANIFEST" --datasets.vla_data.window_root="$STARVLA_DWC_NAVSIM_WINDOW_ROOT" --datasets.vla_data.image_root="$STARVLA_DWC_NAVSIM_WINDOW_ROOT"`

## Override Snippet

Keep this snippet conservative until the artifacts are actually verified.

```json
{
  "approved_claim_level": "smoke_or_compatibility",
  "artifact_status": "planned",
  "checkpoint_or_training_recipe": "docs/reproductions/autodrivep3compat.recipe.json",
  "claim_review_status": "pending_review",
  "config_mapping": "examples/NAVSIM/train_files/autodrive_p3_compat_smoke.yaml",
  "framework": "AutoDriveP3Compat",
  "license_note": "pending_license_review",
  "official_metric_artifact": "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/autodrivep3compat.json",
  "recipe_doc": "docs/reproductions/autodrivep3compat.md",
  "upstream_revision": "pending_upstream_revision"
}
```

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.
