# LVDriveCompat Reproduction Dossier

## Scope

- Family: LVDrive compatibility
- Dataset: Bench2Drive
- Adapter: `bench2drive`
- StarVLA config: `examples/Bench2Drive/train_files/lvdrive_compat_smoke.yaml`
- Manifest: `examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl`
- Window root: `examples/Bench2Drive/fixtures/manifest_smoke`
- Recipe template: `lvdrivecompat.recipe.json`
- Upstream reference: https://arxiv.org/abs/2605.22089
- Current status: latent visual representation skeleton; first-class only if review promotes it

## Required Evidence

- `upstream_revision`
- `recipe_doc`
- `config_mapping`
- `checkpoint_or_training_recipe`
- `official_metric_artifact`
- `license_note`

## Metric Gate

- Public metric gate: Bench2Drive closed-loop score plus latent visual ablation
- Official metric artifact: `${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/lvdrivecompat.json`
- Official metric command: `pending_official_metric_command`

## Next Evidence

- `map future-scene latent targets into optional canonical world labels`
- `run Bench2Drive real-route finite-loss gate before closed-loop claims`

## Review Fields

- `artifact_status`
- `approved_claim_level`
- `claim_review_status`

## Training Commands

- Public trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case bench2drive_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/lvdrivecompat.json --framework LVDriveCompat`
- DWC trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case bench2drive_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/lvdrivecompat_dwc.json --framework LVDriveCompat --bench2drive-manifest "$STARVLA_DWC_BENCH2DRIVE_MANIFEST" --bench2drive-root "$STARVLA_DWC_BENCH2DRIVE_WINDOW_ROOT"`
- DWC train: `python3 -m starVLA.training.train_starvla --config_yaml examples/Bench2Drive/train_files/lvdrive_compat_smoke.yaml --run_id=${STARVLA_RUN_ID:-starvla_drive_lvdrivecompat} --run_root_dir=${STARVLA_RUN_ROOT:-outputs/train} --seed=42 --wandb_entity=${WANDB_ENTITY:-starvla} --wandb_project=${WANDB_PROJECT:-starvla-drive} --is_debug=false --version_id=0.21 --datasets.vla_data.manifest_path="$STARVLA_DWC_BENCH2DRIVE_MANIFEST" --datasets.vla_data.window_root="$STARVLA_DWC_BENCH2DRIVE_WINDOW_ROOT" --datasets.vla_data.image_root="$STARVLA_DWC_BENCH2DRIVE_WINDOW_ROOT"`

## Override Snippet

Keep this snippet conservative until the artifacts are actually verified.

```json
{
  "approved_claim_level": "smoke_or_compatibility",
  "artifact_status": "planned",
  "checkpoint_or_training_recipe": "docs/reproductions/lvdrivecompat.recipe.json",
  "claim_review_status": "pending_review",
  "config_mapping": "examples/Bench2Drive/train_files/lvdrive_compat_smoke.yaml",
  "framework": "LVDriveCompat",
  "license_note": "pending_license_review",
  "official_metric_artifact": "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/lvdrivecompat.json",
  "recipe_doc": "docs/reproductions/lvdrivecompat.md",
  "upstream_revision": "pending_upstream_revision"
}
```

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.
