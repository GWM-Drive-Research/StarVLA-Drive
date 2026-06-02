# RAD2Compat Reproduction Dossier

## Scope

- Family: RAD-2 compatibility
- Dataset: nuScenes mini
- Adapter: `nuscenes`
- StarVLA config: `examples/nuScenes/train_files/rad2_compat_smoke.yaml`
- Manifest: `examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl`
- Window root: `examples/nuScenes/fixtures/manifest_smoke`
- Recipe template: `rad2compat.recipe.json`
- Upstream reference: https://github.com/hustvl/RAD
- Current status: RAD-2 planning-head compatibility skeleton over supervised canonical trajectory batches

## Required Evidence

- `upstream_revision`
- `recipe_doc`
- `config_mapping`
- `checkpoint_or_training_recipe`
- `official_metric_artifact`
- `license_note`

## Metric Gate

- Public metric gate: 3DGS RL closed-loop reward and advantage/planning metrics
- Official metric artifact: `${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/rad2compat.json`
- Official metric command: `pending_official_metric_command`

## Next Evidence

- `map action-anchor and advantage labels into optional canonical world/reward metadata`
- `keep RL closed-loop reward evidence separate from supervised finite-loss trainability`

## Review Fields

- `artifact_status`
- `approved_claim_level`
- `claim_review_status`

## Training Commands

- Public trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case nuscenes_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/rad2compat.json --framework RAD2Compat`
- DWC trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case nuscenes_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/rad2compat_dwc.json --framework RAD2Compat --nuscenes-manifest "$STARVLA_DWC_NUSCENES_MANIFEST" --nuscenes-root "$STARVLA_DWC_NUSCENES_WINDOW_ROOT"`
- DWC train: `python3 -m starVLA.training.train_starvla --config_yaml examples/nuScenes/train_files/rad2_compat_smoke.yaml --run_id=${STARVLA_RUN_ID:-starvla_drive_rad2compat} --run_root_dir=${STARVLA_RUN_ROOT:-outputs/train} --seed=42 --wandb_entity=${WANDB_ENTITY:-starvla} --wandb_project=${WANDB_PROJECT:-starvla-drive} --is_debug=false --version_id=0.21 --datasets.vla_data.manifest_path="$STARVLA_DWC_NUSCENES_MANIFEST" --datasets.vla_data.window_root="$STARVLA_DWC_NUSCENES_WINDOW_ROOT" --datasets.vla_data.image_root="$STARVLA_DWC_NUSCENES_WINDOW_ROOT"`

## Override Snippet

Keep this snippet conservative until the artifacts are actually verified.

```json
{
  "approved_claim_level": "smoke_or_compatibility",
  "artifact_status": "planned",
  "checkpoint_or_training_recipe": "docs/reproductions/rad2compat.recipe.json",
  "claim_review_status": "pending_review",
  "config_mapping": "examples/nuScenes/train_files/rad2_compat_smoke.yaml",
  "framework": "RAD2Compat",
  "license_note": "pending_license_review",
  "official_metric_artifact": "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/rad2compat.json",
  "recipe_doc": "docs/reproductions/rad2compat.md",
  "upstream_revision": "pending_upstream_revision"
}
```

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.
