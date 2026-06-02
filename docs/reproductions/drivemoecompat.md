# DriveMoECompat Reproduction Dossier

## Scope

- Family: DriveMoE compatibility
- Dataset: Bench2Drive
- Adapter: `bench2drive`
- StarVLA config: `examples/Bench2Drive/train_files/drivemoe_compat_smoke.yaml`
- Manifest: `examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl`
- Window root: `examples/Bench2Drive/fixtures/manifest_smoke`
- Recipe template: `drivemoecompat.recipe.json`
- Upstream reference: https://github.com/Thinklab-SJTU/DriveMoE
- Current status: Drive-pi0/MoE compatibility skeleton over canonical route/action windows

## Required Evidence

- `upstream_revision`
- `recipe_doc`
- `config_mapping`
- `checkpoint_or_training_recipe`
- `official_metric_artifact`
- `license_note`

## Metric Gate

- Public metric gate: Bench2Drive open-loop and closed-loop driving score
- Official metric artifact: `${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/drivemoecompat.json`
- Official metric command: `pending_official_metric_command`

## Next Evidence

- `map DriveMoE camera-label and scenario-label preprocessing into canonical metadata`
- `run Bench2Drive official closed-loop scoring before DriveMoE reproduction claims`

## Review Fields

- `artifact_status`
- `approved_claim_level`
- `claim_review_status`

## Training Commands

- Public trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case bench2drive_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/drivemoecompat.json --framework DriveMoECompat`
- DWC trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case bench2drive_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/drivemoecompat_dwc.json --framework DriveMoECompat --bench2drive-manifest "$STARVLA_DWC_BENCH2DRIVE_MANIFEST" --bench2drive-root "$STARVLA_DWC_BENCH2DRIVE_WINDOW_ROOT"`
- DWC train: `python3 -m starVLA.training.train_starvla --config_yaml examples/Bench2Drive/train_files/drivemoe_compat_smoke.yaml --run_id=${STARVLA_RUN_ID:-starvla_drive_drivemoecompat} --run_root_dir=${STARVLA_RUN_ROOT:-outputs/train} --seed=42 --wandb_entity=${WANDB_ENTITY:-starvla} --wandb_project=${WANDB_PROJECT:-starvla-drive} --is_debug=false --version_id=0.21 --datasets.vla_data.manifest_path="$STARVLA_DWC_BENCH2DRIVE_MANIFEST" --datasets.vla_data.window_root="$STARVLA_DWC_BENCH2DRIVE_WINDOW_ROOT" --datasets.vla_data.image_root="$STARVLA_DWC_BENCH2DRIVE_WINDOW_ROOT"`

## Override Snippet

Keep this snippet conservative until the artifacts are actually verified.

```json
{
  "approved_claim_level": "smoke_or_compatibility",
  "artifact_status": "planned",
  "checkpoint_or_training_recipe": "docs/reproductions/drivemoecompat.recipe.json",
  "claim_review_status": "pending_review",
  "config_mapping": "examples/Bench2Drive/train_files/drivemoe_compat_smoke.yaml",
  "framework": "DriveMoECompat",
  "license_note": "pending_license_review",
  "official_metric_artifact": "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/drivemoecompat.json",
  "recipe_doc": "docs/reproductions/drivemoecompat.md",
  "upstream_revision": "pending_upstream_revision"
}
```

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.
