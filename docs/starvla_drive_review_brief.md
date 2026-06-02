# StarVLA-Drive Review Brief

## Status

- The implementation lock is approved; continue the locked gate queue.
- Native layout entries planned: 19.
- Dataset execution steps planned: 7.
- Algorithm execution steps planned: 9.
- Evidence contracts planned: 16.
- Passed real-data tiny gates: dwc-nuscenes-mini-raw, dwc-navsim-official, dwc-waymo-e2e-shard, dwc-bench2drive-route, dwc-pandaset-py123d, dwc-p2-py123d-batch.
- Probed real-data gates awaiting conversion: none.

## Recommended Lock

```text
official_metric_order = navsim_first
first_heavy_direct_vla_backbone = qwen
opendrivevla_autovla_scope = opendrive_first_auto_backlog
post_nuscenes_dwc_gate_order = waymo_first
emerging_2026_algorithm_scope = tracked_backlog
p2_py123d_scope = fixture_only
```

## Recommended Queue Preview

- Active dataset gates: `G0-public-fixture-trainability`, `G1-nuscenes-mini-raw-ppu`, `G2-navsim-official-metric`, `G3-waymo-e2e-shard-conversion`, `G4-bench2drive-route-conversion`.
- Backlog dataset gates: `G5-pandaset-py123d-one-scene`, `G6-py123d-p2-batch-fixtures`.
- Active algorithm steps: `A0-navsim-baselines`, `A1-direct-vla-opendrive-autovla`, `A2-waymo-diffusion-open-x-av`, `A3-bench2drive-unidrive`, `A4-last-vla-latent-reasoning`, `A5-wma-world-token-family`, `A6-reasoning-vla-alpamayo`.
- Backlog algorithm steps: `A7-emerging-2026-review-backlog`.
- Completed algorithm steps outside the active queue: `A8-latest-open-vla-wma-expansion`.
- Active evidence contracts: `evidence:G0-public-fixture-trainability`, `evidence:G1-nuscenes-mini-raw-ppu`, `evidence:G2-navsim-official-metric`, `evidence:G3-waymo-e2e-shard-conversion`, `evidence:G4-bench2drive-route-conversion`, `evidence:A0-navsim-baselines`, `evidence:A1-direct-vla-opendrive-autovla`, `evidence:A2-waymo-diffusion-open-x-av`, `evidence:A3-bench2drive-unidrive`, `evidence:A4-last-vla-latent-reasoning`, `evidence:A5-wma-world-token-family`, `evidence:A6-reasoning-vla-alpamayo`.
- Backlog evidence contracts: `evidence:G5-pandaset-py123d-one-scene`, `evidence:G6-py123d-p2-batch-fixtures`, `evidence:A7-emerging-2026-review-backlog`.
- Completed evidence contracts outside the active queue: `evidence:A8-latest-open-vla-wma-expansion`.
- This is a generated preview only; the implementation lock remains in the review decision file.
- Full recommended preview runbook: `docs/starvla_drive_execution_runbook.md`.

## What Is Already Proven

- Native autonomous-driving package layout is planned without `domains/` or `starVLA/driving` wrappers; the full folder expansion is in `docs/starvla_drive_review_packet.md`.
- Public NAVSIM, nuScenes, Waymo E2E, Bench2Drive, AV2, nuPlan, KITTI-360, and PandaSet fixtures validate and train through `manifest_dataset`.
- Public fixture trainability smoke covers all 8 public P0/P1/P2 dataset fixtures and all 82 planned reproduction frameworks through `manifest_dataset`; DWC/PPU evidence is tracked separately from this public smoke coverage.
- External upstream source audit tracks 77 cloned public VLA/WMA repositories under `third_party/`, 72 StarVLA-mapped compatibility frameworks, and 12 pending no-public-code project/report entries.
- Upstream reproduction-readiness audit separates 25 faithful-reproduction recipe candidates, 16 candidates still missing license/dependency artifacts, 14 partial candidates, and 22 source-reference-only rows from the 77 cloned public repositories.
- The third-party VLA expansion artifacts prove OneVL, ReCogDrive, DriveVLA-W0, VGGDrive, EvoDriveVLA, Impromptu-VLA, and MindDrive compat rows on DWC real NAVSIM, nuScenes, and Bench2Drive manifests with CPU and PPU/CUDA finite loss/backward/update rows.
- nuScenes-mini DWC raw-table gate has finite CPU/CUDA loss evidence for direct VLA and WMA smoke models.
- Waymo E2E DWC train shard converts through E2EDFrame proto into a canonical manifest and returns finite CPU/CUDA loss for diffusion and world-token smoke models; SDK-free JSONL/submission export smoke produces E2ED_SUBMISSION rows with 20 4Hz waypoints; optional protobuf writer is implemented for Waymo SDK runtimes.
- Bench2Drive mounted route archive converts into a canonical manifest and returns finite CPU/CUDA loss for route-focused VLA/WMA compatibility models; control export validation passes on the DWC route manifest and remains separate from CARLA scoring.
- The expanded DWC real-manifest trainability artifact covers nuScenes, Waymo E2E, and Bench2Drive with 28 passing CPU/PPU framework-device rows across 14 planned frameworks.
- NAVSIM trainval logs now build a real two-window canonical manifest on DWC and pass six NAVSIM planner/reasoning frameworks on CPU and PPU/CUDA.
- nuPlan mini converted-pickle data now builds a real canonical manifest on DWC and passes DrivingTrajectorySmoke and DriveWorldVLACompat trainability on CPU and PPU/CUDA.
- PandaSet raw log 001 now builds a py123d-backed canonical manifest on DWC and passes DrivingTrajectorySmoke and DriveWorldVLACompat trainability on CPU and PPU/CUDA.
- The combined strict DWC trainability audit proves the previous real-data scope as real-trainable: 81/82 planned frameworks pass real DWC CPU/PPU trainability after merging the previous real-manifest, ChainFlow, earlier latest-open-source, newest open-source expansion, and latest public-source DWC gate artifacts. Fresh framework-level DWC/PPU trainability rows still required: `R3DPACompat`. Faithful SOTA claims remain blocked until upstream recipes, checkpoints, and official metrics are supplied.
- The latest open VLA/WMA expansion DWC artifact covers DriveMoE, WAM-Flow, WAM-Diff, CoReVLA, ColaVLA, OpenREAD, AlphaDrive, ReflectDrive, Xiaomi DriveLaW/DriveMRP/WorldSplat, Li Auto DriveVLM/ReconDreamer/DriveDreamer4D/GaussianAD/GeoDrive, plus AutoDrive-R2, FSDrive, KnowVal, ExploreVLA, and World4Drive with 42 passing CPU/PPU rows across the latest expansion artifacts. The refreshed latest public-source DWC artifacts now cover UniWorldVLA, DriveJEPA, OneDrive, AutoDrive-P3, DynFlowDrive, MeanFuser, Senna, DrivePI, GenieDrive, Genesis, DGGT, GSDrive, MindDriver, doScenes, HERMES++, SimLingo, ORION, WiseAD, DeepSight, Drive My Way, SimScale, RAD-2, DVGT-2, LightVLA, and StateTransformer-2 with 52 passing CPU/PPU rows; `R3DPACompat` remains pending because the mounted KITTI-360 data is pretraining-only rather than a standard trajectory-action raw root. Alpamayo is cloned and mapped through the existing `AlpamayoReasoningCompat` contract. OpenTau, DriveFine, and DriveDreamer-Policy are cloned as source-audit-only references and do not change the trainable-framework denominator.
- The newest company/university open-source DWC refresh covers SparseOccVLA, ResWorld, VectorWorld, WorldDrive, SNG-VLA, ELF-VLA, and VECTOR-Drive with 14 passing CPU/PPU rows on NAVSIM/OpenScene, nuScenes-mini, and Bench2Drive canonical manifests.
- NAVSIM official preflight on DWC confirms extracted `navhard_two_stage` sensor/scene layout, official devkit entrypoint, StarVLA Hydra agent installation, capped metric-cache smoke, and capped official scorer CSV conversion; full-split metric-cache generation and scoring now pass with 5912 successful scenarios, zero failed scenarios, and a NAVSIM PDMS artifact parsed from `extended_pdm_score_combined`.
- Unified evaluation now has a DWC reference leaderboard with one official NAVSIM-ready gate, one Waymo submission-ready/RFS-pending gate, one Bench2Drive control-export-ready/metric-pending gate, one other pending official/non-primary gate, and no invalid official artifacts.
- The implementation evidence ledger combines trainability artifacts, unified leaderboard rows, and official benchmark gates into one cross-dataset readiness surface.
- The DWC SOTA readiness audit now renders a dataset x algorithm x metric matrix that separates real trainability, official metric comparability, and faithful SOTA-claim readiness.
- The strict SOTA training matrix now binds each planned framework to its launch command, DWC trainability state, official metric state, claim level, and blocker list, so public trainability or DWC trainability cannot be mistaken for faithful SOTA reproduction.
- The review-state artifact now merges DWC launch status, SOTA readiness, P2 remediation, and official blocker evidence into one reviewer-facing summary.
- The goal-readiness artifact now maps that review state back onto the original objective, so dataset-root, metric, and SOTA-claim blockers stay visible in one audit.
- The one-command review evidence bundle now emits the full public evidence chain: trainability, leaderboard, official gates, blocker preflight, remediation plan, SOTA readiness, algorithm promotion plan, strict SOTA training matrix, review state, goal readiness, traceability, external-source readiness, and implementation ledger.
- P2 DWC input audit now uses strict dataset-specific root checks and a bounded candidate-root locator: nuPlan and PandaSet are ready for the claimed tiny gates; AV2 is missing a standard sensor split and only exposes a VQA/image archive candidate; KITTI-360 candidates include point-cloud/segmentation, semantic scene-completion, and preprocessed world-feature data, but no standard raw root. These are marked pretraining-only and are not counted as trajectory-action trainability.
- P2 pretraining-only candidates now have a separate manifest builder and `DrivingPretrainingSmoke` gate, so AV2 VQA/image archives and KITTI-360 world-feature candidates can be validated for WMA/VQA pretraining without unlocking trajectory-action or SOTA claims.
- Dataset, algorithm, roadmap, traceability, decision-impact, and execution queues are machine-validated.

## What Is Not Claimed Yet

- The existing NAVSIM PDMS/EPDMS artifact proves the reference DWC scoring path, not every future checkpoint or algorithm-specific NAVSIM score.
- Waymo has an SDK-free submission-ready artifact, but no RFS/challenge score or real-SDK protobuf validation artifact has been produced yet.
- No Bench2Drive/CARLA closed-loop score artifact has been produced yet.
- Official benchmark gates are machine-readable through `python3 -m starVLA.eval.official_benchmark_gates`; pending rows must stay pending until the corresponding official artifact is supplied.
- Compatibility skeletons are not faithful upstream reproductions until checkpoint/config conversion and official metrics exist.
- `upstream_reproduction_readiness.json` marks recipe-port candidates only; those rows are not validated faithful reproductions or SOTA claims by themselves.
- AV2 and KITTI-360 real py123d/raw exports remain pending; the current AV2 candidate is not a standard sensor root, KITTI-360 candidates are missing `data_2d_raw`, `data_3d_raw`, `data_poses`, and `calibration`, and py123d stays outside training imports.

## Decision Impact Summary

| Decision | Recommended | Affects | Cost If Changed |
| --- | --- | --- | --- |
| `official_metric_order` | `navsim_first` | dwc-navsim-official, dwc-waymo-e2e-shard, dwc-bench2drive-route, A0-navsim-baselines, A2-waymo-diffusion-open-x-av, A3-bench2drive-unidrive | Promoting Waymo or Bench2Drive first moves work onto semantic proto conversion or CARLA closed-loop setup before the simpler NAVSIM score gate is proven. |
| `first_heavy_direct_vla_backbone` | `qwen` | dwc-nuscenes-mini-raw, baseline-direct-vla, A1-direct-vla-opendrive-autovla | Gemma or CosmosReason first requires additional wrapper/checkpoint import work before the direct trajectory head is proved on real data. |
| `opendrivevla_autovla_scope` | `opendrive_first_auto_backlog` | dwc-nuscenes-mini-raw, baseline-direct-vla, A1-direct-vla-opendrive-autovla, A7-emerging-2026-review-backlog | Adding both now broadens implementation before P0/P1 dataset gates are green; keeping both backlog delays direct-VLA coverage beyond QwenDrivingTrajectory. |
| `post_nuscenes_dwc_gate_order` | `waymo_first` | dwc-waymo-e2e-shard, dwc-bench2drive-route, A2-waymo-diffusion-open-x-av, A3-bench2drive-unidrive | Bench2Drive first prioritizes route/CARLA readiness but delays Waymo diffusion/export evidence; parallel work increases PPU/storage coordination overhead. |
| `emerging_2026_algorithm_scope` | `tracked_backlog` | review-lock, wma-reasoning-vla, p2-py123d-expansion, A5-wma-world-token-family, A7-emerging-2026-review-backlog | Promoting emerging methods adds new framework/config/test obligations before official dataset gates and metric boundaries are stable. |
| `p2_py123d_scope` | `fixture_only` | dwc-pandaset-py123d, dwc-p2-py123d-batch, A5-wma-world-token-family, A7-emerging-2026-review-backlog | Adding AV2 or nuPlan raw builders increases dataset-specific maintenance before the native P0/P1 contract and public docs are locked. |

## How To Approve

1. Review `docs/starvla_drive_review_packet.md` for the full generated plan.
2. Edit `docs/starvla_drive_review_decisions.md` and copy approved values into `Implementation Lock`.
3. Run `python3 -m starVLA.tools.audit_drive_goal_readiness --review-state <review_state.json> --sota-training-matrix <sota_training_matrix.json> --implementation-ledger <implementation_ledger.json> --p2-pretraining-trainability <p2_pretraining_trainability.json>` for the evidence-aware objective-level readiness audit.
4. Run `python3 -m starVLA.tools.review_status` to check readiness and lock status.
5. Run `python3 -m starVLA.tools.resolve_implementation_plan` to preview the locked execution queues.
6. Run `python3 -m starVLA.eval.official_benchmark_gates` to verify official metric claim gates are explicit before any SOTA claim.
7. Run `python3 -m starVLA.tools.audit_algorithm_dataset_traceability` to verify every planned algorithm is linked to one dataset, manifest, smoke config, trainability case, and metric gate.
8. Run `python3 -m starVLA.tools.build_review_evidence_bundle --output-dir outputs/review_evidence` for a one-command public fixture trainability/eval/blocker/remediation/promotion/ledger bundle.
9. Run `python3 -m starVLA.tools.implementation_evidence_ledger` after each DWC/PPU or official benchmark artifact to refresh the cross-dataset readiness surface.
10. Run `python3 -m starVLA.tools.export_review_state` with the latest DWC readiness artifacts to refresh the one-page reviewer state.
11. Use `docs/starvla_drive_execution_runbook.md` as the recommended execution preview, or regenerate it with `python3 -m starVLA.tools.export_execution_runbook --recommended-preview --output docs/starvla_drive_execution_runbook.md`.
12. After approval, regenerate the executable runbook with `python3 -m starVLA.tools.export_execution_runbook --decisions docs/starvla_drive_review_decisions.md --output docs/starvla_drive_execution_runbook.md`.
13. Run `python3 -m starVLA.tools.validate_review_plan --require-lock`.
14. Continue implementation only after the lock passes or after review edits are reflected in the structured sources.
