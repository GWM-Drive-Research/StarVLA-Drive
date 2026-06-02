# ChainFlowVLACompat Reproduction Dossier

## Scope

- Family: ChainFlow-VLA compatibility
- Dataset: nuScenes mini
- Adapter: `nuscenes`
- StarVLA config: `examples/nuScenes/train_files/chainflow_vla_compat_smoke.yaml`
- Manifest: `examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl`
- Window root: `examples/nuScenes/fixtures/manifest_smoke`
- Recipe template: `chainflowvlacompat.recipe.json`
- Upstream reference: https://github.com/AFARI-Research/ChainFlow-VLA
- Current status: world-grounded chain-of-thought compatibility skeleton; upstream code checkout is a stub

## Required Evidence

- `upstream_revision`
- `recipe_doc`
- `config_mapping`
- `checkpoint_or_training_recipe`
- `official_metric_artifact`
- `license_note`

## Metric Gate

- Public metric gate: nuScenes open-loop plus DriveLM-nuScenes reasoning/VQA
- Official metric artifact: `${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/chainflowvlacompat.json`
- Official metric command: `pending_official_metric_command`

## Next Evidence

- `wait for released train/eval code or reconstruct a reviewed config from the paper contract`
- `map DriveCoT reasoning traces into public canonical language metadata without private CoT leakage`
- `run nuScenes open-loop and reasoning/VQA gates before any ChainFlow reproduction claim`

## Review Fields

- `artifact_status`
- `approved_claim_level`
- `claim_review_status`

## Training Commands

- Public trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case nuscenes_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/chainflowvlacompat.json --framework ChainFlowVLACompat`
- DWC trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --case nuscenes_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/chainflowvlacompat_dwc.json --framework ChainFlowVLACompat --nuscenes-manifest "$STARVLA_DWC_NUSCENES_MANIFEST" --nuscenes-root "$STARVLA_DWC_NUSCENES_WINDOW_ROOT"`
- DWC train: `python3 -m starVLA.training.train_starvla --config_yaml examples/nuScenes/train_files/chainflow_vla_compat_smoke.yaml --run_id=${STARVLA_RUN_ID:-starvla_drive_chainflowvlacompat} --run_root_dir=${STARVLA_RUN_ROOT:-outputs/train} --seed=42 --wandb_entity=${WANDB_ENTITY:-starvla} --wandb_project=${WANDB_PROJECT:-starvla-drive} --is_debug=false --version_id=0.21 --datasets.vla_data.manifest_path="$STARVLA_DWC_NUSCENES_MANIFEST" --datasets.vla_data.window_root="$STARVLA_DWC_NUSCENES_WINDOW_ROOT" --datasets.vla_data.image_root="$STARVLA_DWC_NUSCENES_WINDOW_ROOT"`

## Override Snippet

Keep this snippet conservative until the artifacts are actually verified.

```json
{
  "approved_claim_level": "smoke_or_compatibility",
  "artifact_status": "planned",
  "checkpoint_or_training_recipe": "docs/reproductions/chainflowvlacompat.recipe.json",
  "claim_review_status": "pending_review",
  "config_mapping": "examples/nuScenes/train_files/chainflow_vla_compat_smoke.yaml",
  "framework": "ChainFlowVLACompat",
  "license_note": "pending_license_review",
  "official_metric_artifact": "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/chainflowvlacompat.json",
  "recipe_doc": "docs/reproductions/chainflowvlacompat.md",
  "upstream_revision": "pending_upstream_revision"
}
```

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.
