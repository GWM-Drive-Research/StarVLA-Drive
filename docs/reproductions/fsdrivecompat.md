# FSDriveCompat Reproduction Dossier

## Scope

- Family: FSDrive compatibility
- Dataset: nuScenes mini
- Adapter: `nuscenes`
- StarVLA config: `examples/nuScenes/train_files/fsdrive_compat_smoke.yaml`
- Manifest: `examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl`
- Window root: `examples/nuScenes/fixtures/manifest_smoke`
- Recipe template: `fsdrivecompat.recipe.json`
- Upstream reference: https://github.com/MIV-XJTU/FSDrive
- Current status: spatio-temporal visual CoT compatibility skeleton

## Required Evidence

- `upstream_revision`
- `recipe_doc`
- `config_mapping`
- `checkpoint_or_training_recipe`
- `official_metric_artifact`
- `license_note`

## Metric Gate

- Public metric gate: nuScenes L2 and collision-rate evaluation
- Official metric artifact: `${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/fsdrivecompat.json`
- Official metric command: `pending_official_metric_command`

## Next Evidence

- `map FSDrive visual-token/CoT annotations into optional canonical language and world metadata`
- `run nuScenes L2/collision metric conversion before visual-reasoning claims`

## Internal DWC/PPU Upstream Evidence

This section is an internal validation log, not a public runtime requirement.
The public contract remains the upstream FSDrive checkout plus documented public
nuScenes artifacts.

- Upstream-code launcher: `python3 -m starVLA.tools.submit_upstream_nuscenes_dlc`
- End-to-end FSDrive job `r3` reached upstream data preparation and wrote
  `create_data/cached_nuscenes_info.pkl`, then was killed by AIMaster JobHang
  before JSON generation/training evidence.
- Launcher split added:
  - `--algorithm fsdrive_data`: generate/reuse FSDrive cached info, MoVQGAN
    indices, and LLaMA-Factory JSON datasets with keepalive logging.
  - `--algorithm fsdrive_train`: require the generated JSON/cache artifacts and
    run upstream LLaMA-Factory pretrain plus SFT.
  - `--algorithm fsdrive`: keep the original single end-to-end path for
    compatibility.
- Current data-prep status: internal validation submitted, one PPU worker.
- Claim level: data-prep submitted only. No FSDrive training, inference,
  official L2, or collision metric claim is made from this job yet.

## Review Fields

- `artifact_status`
- `approved_claim_level`
- `claim_review_status`

## Training Commands

- Public trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case nuscenes_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/fsdrivecompat.json --framework FSDriveCompat`
- DWC trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case nuscenes_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/fsdrivecompat_dwc.json --framework FSDriveCompat --nuscenes-manifest "$STARVLA_DWC_NUSCENES_MANIFEST" --nuscenes-root "$STARVLA_DWC_NUSCENES_WINDOW_ROOT"`
- DWC train: `python3 -m starVLA.training.train_starvla --config_yaml examples/nuScenes/train_files/fsdrive_compat_smoke.yaml --run_id=${STARVLA_RUN_ID:-starvla_drive_fsdrivecompat} --run_root_dir=${STARVLA_RUN_ROOT:-outputs/train} --seed=42 --wandb_entity=${WANDB_ENTITY:-starvla} --wandb_project=${WANDB_PROJECT:-starvla-drive} --is_debug=false --version_id=0.21 --datasets.vla_data.manifest_path="$STARVLA_DWC_NUSCENES_MANIFEST" --datasets.vla_data.window_root="$STARVLA_DWC_NUSCENES_WINDOW_ROOT" --datasets.vla_data.image_root="$STARVLA_DWC_NUSCENES_WINDOW_ROOT"`

## Override Snippet

Keep this snippet conservative until the artifacts are actually verified.

```json
{
  "approved_claim_level": "smoke_or_compatibility",
  "artifact_status": "planned",
  "checkpoint_or_training_recipe": "docs/reproductions/fsdrivecompat.recipe.json",
  "claim_review_status": "pending_review",
  "config_mapping": "examples/nuScenes/train_files/fsdrive_compat_smoke.yaml",
  "framework": "FSDriveCompat",
  "license_note": "pending_license_review",
  "official_metric_artifact": "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/fsdrivecompat.json",
  "recipe_doc": "docs/reproductions/fsdrivecompat.md",
  "upstream_revision": "pending_upstream_revision"
}
```

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.
