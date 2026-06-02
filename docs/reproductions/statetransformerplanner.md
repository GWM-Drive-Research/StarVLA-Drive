# StateTransformerPlanner Reproduction Dossier

## Scope

- Family: StateTransformer-2 planning baseline
- Dataset: nuPlan
- Adapter: `nuplan`
- StarVLA config: `examples/nuPlan/train_files/statetransformer_planner_smoke.yaml`
- Manifest: `examples/nuPlan/fixtures/manifest_smoke/manifest.jsonl`
- Window root: `examples/nuPlan/fixtures/manifest_smoke`
- Recipe template: `statetransformerplanner.recipe.json`
- Upstream reference: https://github.com/Tsinghua-MARS-Lab/StateTransformer
- Current status: MoE motion-planner baseline skeleton over canonical trajectory targets

## Required Evidence

- `upstream_revision`
- `recipe_doc`
- `config_mapping`
- `checkpoint_or_training_recipe`
- `official_metric_artifact`
- `license_note`

## Metric Gate

- Public metric gate: nuPlan open-loop and closed-loop simulation
- Official metric artifact: `${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/statetransformerplanner.json`
- Official metric command: `pending_official_metric_command`

## Next Evidence

- `convert StateTransformer NuPlan HF/arrow rows into CanonicalDrivingWindow manifests`
- `run official nuPlan simulation or normalized InterPlan artifact before any SOTA claim`

## Review Fields

- `artifact_status`
- `approved_claim_level`
- `claim_review_status`

## Training Commands

- Public trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --include-p2 --case nuplan_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/statetransformerplanner.json --framework StateTransformerPlanner`
- DWC trainability: `KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke --include-p2 --case nuplan_fixture --device cuda_if_available --output ${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/statetransformerplanner_dwc.json --framework StateTransformerPlanner --nuplan-manifest "$STARVLA_DWC_NUPLAN_MANIFEST" --nuplan-root "$STARVLA_DWC_NUPLAN_WINDOW_ROOT"`
- DWC train: `python3 -m starVLA.training.train_starvla --config_yaml examples/nuPlan/train_files/statetransformer_planner_smoke.yaml --run_id=${STARVLA_RUN_ID:-starvla_drive_statetransformerplanner} --run_root_dir=${STARVLA_RUN_ROOT:-outputs/train} --seed=42 --wandb_entity=${WANDB_ENTITY:-starvla} --wandb_project=${WANDB_PROJECT:-starvla-drive} --is_debug=false --version_id=0.21 --datasets.vla_data.manifest_path="$STARVLA_DWC_NUPLAN_MANIFEST" --datasets.vla_data.window_root="$STARVLA_DWC_NUPLAN_WINDOW_ROOT" --datasets.vla_data.image_root="$STARVLA_DWC_NUPLAN_WINDOW_ROOT"`

## Override Snippet

Keep this snippet conservative until the artifacts are actually verified.

```json
{
  "approved_claim_level": "smoke_or_compatibility",
  "artifact_status": "planned",
  "checkpoint_or_training_recipe": "docs/reproductions/statetransformerplanner.recipe.json",
  "claim_review_status": "pending_review",
  "config_mapping": "examples/nuPlan/train_files/statetransformer_planner_smoke.yaml",
  "framework": "StateTransformerPlanner",
  "license_note": "pending_license_review",
  "official_metric_artifact": "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics/statetransformerplanner.json",
  "recipe_doc": "docs/reproductions/statetransformerplanner.md",
  "upstream_revision": "pending_upstream_revision"
}
```

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.
