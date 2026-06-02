# MindVLAU1Compat Reproduction Dossier

## Scope

- Family: MindVLA-U1 compatibility
- Dataset: Waymo E2E/WOD-E2E
- Adapter: `waymo_e2e`
- StarVLA config: `examples/WaymoE2E/train_files/mindvla_u1_compat_smoke.yaml`
- Manifest: `examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl`
- Window root: `examples/WaymoE2E/fixtures/manifest_smoke`
- Recipe template: `mindvlau1compat.recipe.json`
- Upstream reference: https://arxiv.org/abs/2605.12624
- Current status: streaming VLA skeleton; tracked backlog unless review promotes it

## Required Evidence

- `upstream_revision`
- `recipe_doc`
- `config_mapping`
- `checkpoint_or_training_recipe`
- `official_metric_artifact`
- `license_note`

## Metric Gate

- Public metric gate: Waymo E2E export plus latency gate
- Official metric artifact: `${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/mindvlau1compat.json`
- Official metric command: `pending_official_metric_command`

## Next Evidence

- `extend batches with streaming chunk/cache metadata`
- `add latency smoke alongside finite action_loss`

## Review Fields

- `artifact_status`
- `approved_claim_level`
- `claim_review_status`

## Training Commands

- Public trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case waymo_e2e_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/mindvlau1compat.json --framework MindVLAU1Compat`
- DWC trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case waymo_e2e_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/mindvlau1compat_dwc.json --framework MindVLAU1Compat --waymo-e2e-manifest "$STARVLA_DWC_WAYMO_E2E_MANIFEST" --waymo-e2e-root "$STARVLA_DWC_WAYMO_E2E_WINDOW_ROOT"`
- DWC train: `python3 -m starVLA.training.train_starvla --config_yaml examples/WaymoE2E/train_files/mindvla_u1_compat_smoke.yaml --run_id=${STARVLA_RUN_ID:-starvla_drive_mindvlau1compat} --run_root_dir=${STARVLA_RUN_ROOT:-outputs/train} --seed=42 --wandb_entity=${WANDB_ENTITY:-starvla} --wandb_project=${WANDB_PROJECT:-starvla-drive} --is_debug=false --version_id=0.21 --datasets.vla_data.manifest_path="$STARVLA_DWC_WAYMO_E2E_MANIFEST" --datasets.vla_data.window_root="$STARVLA_DWC_WAYMO_E2E_WINDOW_ROOT" --datasets.vla_data.image_root="$STARVLA_DWC_WAYMO_E2E_WINDOW_ROOT"`

## Override Snippet

Keep this snippet conservative until the artifacts are actually verified.

```json
{
  "approved_claim_level": "smoke_or_compatibility",
  "artifact_status": "planned",
  "checkpoint_or_training_recipe": "docs/reproductions/mindvlau1compat.recipe.json",
  "claim_review_status": "pending_review",
  "config_mapping": "examples/WaymoE2E/train_files/mindvla_u1_compat_smoke.yaml",
  "framework": "MindVLAU1Compat",
  "license_note": "pending_license_review",
  "official_metric_artifact": "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/mindvlau1compat.json",
  "recipe_doc": "docs/reproductions/mindvlau1compat.md",
  "upstream_revision": "pending_upstream_revision"
}
```

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.
