# StarVLA-Drive Review Master Plan

This is the reviewer-facing entrypoint for the native autonomous-driving
upgrade. The generated detail packet is `docs/starvla_drive_review_packet.md`;
the concise status brief is `docs/starvla_drive_review_brief.md`; the task-by-task
execution plan is `docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md`; approved or edited decisions
are recorded in `docs/starvla_drive_review_decisions.md`.

## Review Verdict Needed

Review the plan on four axes:

1. Native layout: approve autonomous driving as a first-class StarVLA contract,
   with no `domains/` or `starVLA/driving/` wrapper package.
2. Trainability gates: approve the dataset order and the DWC/PPU acceptance
   criteria for public fixtures, real tiny gates, and official benchmark gates.
3. Algorithm scope: approve which VLA/WMA families become first-class now and
   which cloned upstream sources remain compatibility or source-audit rows.
4. Claim boundary: approve that public fixture trainability, DWC trainability,
   official metric comparability, and faithful SOTA reproduction are separate
   evidence levels.

The current recommendation is already copied into the implementation lock, but
you can change any lock value before broad implementation continues.

## Current Evidence Snapshot

| Surface | Current State | Review Meaning |
| --- | --- | --- |
| Native layout | implemented under `starVLA/canonical`, `starVLA/adapters`, `starVLA/eval`, `starVLA/tools`, and `starVLA/model/framework/reproductions` | approve this as the public package layout |
| Public fixtures | 8 public autonomous-driving fixture families validate and train through `manifest_dataset` | every dataset has a public, non-DWC smoke path |
| Public algorithm rows | 82 planned trainable reproduction frameworks in the launch matrix | enough coverage for the first open-source framework review |
| Public source audit | 77 public VLA/WMA sources cloned or represented, 12 no-public-code entries tracked as pending | source coverage is broad, but clone is not reproduction |
| DWC real trainability | strict artifacts prove 81/82 frameworks on real/private rows | framework trainability is green; dataset-root and metric gates still bound claims |
| Official metrics | NAVSIM reference scoring path is proven; Waymo RFS and Bench2Drive CARLA score remain pending | do not claim benchmark SOTA until per-algorithm metric artifacts exist |
| Faithful reproduction | 0 faithful SOTA claims | recipes/checkpoints/official metrics must be reviewed per algorithm |

## Generated Sources

These files are the structured source of truth for the plan:

- `starVLA/dataset_plan.py`
- `starVLA/dwc_gate_plan.py`
- `starVLA/gate_execution_plan.py`
- `starVLA/native_layout_plan.py`
- `starVLA/reproduction_plan.py`
- `starVLA/algorithm_coverage_plan.py`
- `starVLA/algorithm_execution_plan.py`
- `starVLA/evidence_plan.py`
- `starVLA/roadmap_plan.py`
- `starVLA/traceability_plan.py`

Do not hand-edit generated tables in the packet; change the structured source
and regenerate when the plan changes.

## Dataset Plan

| Tier | Datasets | First Acceptance Gate | Official/Final Gate | Review Decision |
| --- | --- | --- | --- | --- |
| P0 | NAVSIM/OpenScene, nuScenes mini | public fixture plus DWC tiny manifest trainability | NAVSIM PDMS/EPDMS for planning; nuScenes open-loop debug only | approve as first trainability surface |
| P1 | Waymo E2E/WOD-E2E, Bench2Drive | DWC shard or route conversion with finite CPU/PPU loss | Waymo RFS/export and Bench2Drive CARLA closed-loop score | approve as main cross-dataset comparison surface |
| P2 | PandaSet, nuPlan, Argoverse 2, KITTI-360 | public fixture and py123d/native tiny gates where standard roots exist | pretraining/open-loop smoke unless trajectory roots are confirmed | keep P2 visible, but do not count AV2/KITTI-360 as trajectory-action ready yet |
| Gated | Alpamayo/Physical-AI style data | license and access review first | NAVSIM transfer plus explanation audit | keep out of public defaults until licensing is clear |

Dataset completion requires all of the following:

- Manifest validates with no missing required canonical fields.
- One batch loads through `manifest_dataset` and `manifest_collate`.
- Selected frameworks return finite loss, backward pass, and parameter update.
- Private DWC paths remain in env vars or ignored scratch artifacts.
- Benchmark claims use official artifact parsers, not fixture smoke metrics.

## Formal Full-Training Plan

The smoke/tiny gates stay in the dataset and algorithm matrices. The first real long-run training rows are tracked separately so they cannot be mistaken for fixture readiness or paper-level SOTA reproduction.

| Framework | Dataset | Config | Steps | Metric Artifact | Status | Claim Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| `OpenDriveVLACompat` | nuScenes full trainval | `examples/nuScenes/train_files/opendrive_vla_compat_full.yaml` | `50000` | `nuscenes_val_planning_metrics.json` | `full_training_launch_ready` | Full nuScenes trajectory training proves StarVLA-native trainability and open-loop L2 after completion; it is not a faithful OpenDriveVLA paper or collision-rate claim until upstream recipe and official metrics are mapped. |
| `FSDriveCompat` | nuScenes full trainval | `examples/nuScenes/train_files/fsdrive_compat_full.yaml` | `50000` | `nuscenes_val_planning_metrics.json` | `full_training_launch_ready` | This is a StarVLA-native FSDrive-compatible training row. It becomes paper-comparable only after FSDrive upstream preprocessing, visual-reasoning targets, and nuScenes L2/collision evaluation are mapped. |
| `ColaVLACompat` | nuScenes full trainval | `examples/nuScenes/train_files/colavla_compat_full.yaml` | `50000` | `nuscenes_val_planning_metrics.json` | `full_training_launch_ready` | This is a StarVLA-native ColaVLA-compatible full-training row. Closed-loop or paper-level ColaVLA claims require upstream latent-reasoning recipe conversion and benchmark-specific official artifacts. |

These rows use environment variables for full train/val manifests and run roots. Public configs keep fixture paths as defaults; DWC/PPU launchers override those paths at runtime.

## Algorithm Plan

| Phase | Scope | Frameworks | First Dataset Gate | Review Boundary |
| --- | --- | --- | --- | --- |
| A0 | NAVSIM/PDM and TransFuser-style baselines | `DrivingPDMPlanner`, `DrivingTransFuserPlanner` | `dwc-navsim-official` | first official metric wiring, not SOTA claim by itself |
| A1 | Direct VLA | `QwenDrivingTrajectory`, `OpenDriveVLACompat`, `AutoVLACompat`, `EvoDriveVLACompat`, `ImpromptuVLACompat`, `ChainFlowVLACompat` | `dwc-nuscenes-mini-raw` | Qwen-first heavy path; RL/reasoning variants stay behind supervised gates |
| A2 | Diffusion planner | `DiffusionLTFPlanner` | `dwc-waymo-e2e-shard` | Waymo export/RFS must be separate from training loss |
| A3 | Closed-loop route/action VLA | `UniDriveVLACompat`, `SimLingoCompat`, `MindDriveCompat` | `dwc-bench2drive-route` | CARLA closed-loop score required before Bench2Drive claims |
| A4 | Latent/cognitive reasoning | `LaSTVLACompat`, `OneVLCompat`, `ReCogDriveCompat` | `dwc-navsim-official` | reasoning gains require latent ablation and official planning metrics |
| A5 | WMA/world-token family | `DriveWorldVLACompat`, `UniWorldVLACompat`, `CoWorldVLACompat`, `DriveVLAW0Compat`, `VGGDriveCompat`, `VLAWorldCompat`, `LVDriveCompat` | `dwc-nuscenes-mini-raw` and NAVSIM/Waymo/Bench2Drive follow-ups | world labels are optional canonical fields; no WMA SOTA claim without world-target and official metric artifacts |
| A6 | Alpamayo/reasoning VLA | `AlpamayoReasoningCompat`, `ReasoningVLACompat` | `dwc-navsim-official` | explanation quality and planning quality stay separate |
| A7 | Emerging backlog | `MindVLAU1Compat`, `SAMoEVLACompat`, `AutoMoTCompat`, `LatentVLACompat`, `StyleVLACompat` | review lock | tracked, not first-class, unless review changes scope |
| A8 | Latest company/university expansion | Xiaomi, Li Auto, XPENG-affiliated, WAM, DriveMoE, ColaVLA, CoReVLA, OpenREAD, AlphaDrive, ReflectDrive, UniWorldVLA, SimLingo, ORION, Senna, WiseAD, Drive-JEPA, DriveDreamer-Policy, and source-only rows | `dwc-company-university-open-source-expansion` | compatibility and source audit first; faithful reproduction requires upstream recipe/checkpoint/metric review |

## Review Questions

1. Keep NAVSIM as the first official metric gate, with Waymo and Bench2Drive promoted after trainability gates?
2. Start direct VLA with Qwen-compatible trajectory heads, or make Gemma/CosmosReason the first heavy backbone?
3. Add OpenDriveVLA and AutoVLA as first-class framework entries now, or keep them as compatibility backlog?
4. After nuScenes, run the Waymo E2E TFRecord gate before Bench2Drive route extraction, or invert that order?
5. Promote any 2026 emerging algorithms (MindVLA-U1, SAMoE-VLA, AutoMoT, LVDrive, LatentVLA, StyleVLA) into first-class entries now, or keep them as tracked backlog?
6. Keep P2 py123d datasets fixture-only for the first public release, or add AV2/nuPlan raw builders alongside nuScenes?

## Recommended Lock

```text
official_metric_order = navsim_first
first_heavy_direct_vla_backbone = qwen
opendrivevla_autovla_scope = opendrive_first_auto_backlog
post_nuscenes_dwc_gate_order = waymo_first
emerging_2026_algorithm_scope = tracked_backlog
p2_py123d_scope = fixture_only
```

Changing these values is allowed, but it changes the execution runbook and the
meaning of readiness checks.

## Evidence Levels

| Level | Meaning | Allowed Claim |
| --- | --- | --- |
| `public_fixture_trainable` | public fixture manifest loads and returns finite loss/update | code path works for community smoke |
| `dwc_real_trainable` | mounted real/private rows train on CPU and PPU/CUDA | selected dataset/framework is trainable on real data |
| `official_metric_comparable` | official benchmark artifact is parsed and normalized | row can appear in the unified comparison board |
| `faithful_reproduction_ready` | upstream recipe/checkpoint/config plus official metric artifact are reviewed | faithful reproduction claim is allowed |
| `sota_claim_ready` | faithful reproduction is metric-backed against the declared benchmark split | SOTA or leaderboard claim is allowed |

The plan intentionally keeps these levels separate. A green loss curve does not
promote a row to official benchmark comparability or faithful SOTA reproduction.

## Review Artifacts

- `docs/starvla_drive_review_package_summary.json`: machine-readable one-command review package summary.
- `docs/starvla_drive_review_package_summary.md`: human-readable one-command review package summary.
- `docs/starvla_drive_review_acceptance_matrix.md`: original-objective acceptance matrix.
- `docs/starvla_drive_review_handoff.md`: one-page reviewer approval surface.
- `docs/starvla_drive_review_artifact_index.json`: machine-readable review artifact index.
- `docs/starvla_drive_review_artifact_index.md`: human-readable review artifact index.
- `docs/starvla_drive_review_brief.md`: concise status and what is or is not claimed.
- `docs/starvla_drive_review_checklist.md`: human review checklist for approval items and non-claims.
- `docs/starvla_drive_goal_readiness.md`: active-goal readiness verdict with current blockers.
- `docs/starvla_drive_review_packet.md`: full generated tables and matrices.
- `docs/starvla_drive_review_decisions.md`: review lock values and notes.
- `docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md`: task-by-task full trainability and algorithm plan.
- `docs/starvla_drive_execution_runbook.md`: generated recommended execution preview.
- `docs/starvla_drive_locked_execution_runbook.md`: post-lock runbook snapshot.
- `docs/starvla_drive_training_launch_matrix.md`: dataset/framework launch matrix.
- `docs/third_party_vla_sources.md`: public upstream source audit.
- `docs/upstream_reproduction_readiness.md`: faithful-reproduction candidate audit.
- `docs/dwc_ppu_validation.md`: DWC/PPU evidence and blocker runbook.

## Validation

Run these before treating the plan as review-ready:

```bash
python3 -m starVLA.tools.export_review_package
python3 -m starVLA.tools.review_status
python3 -m starVLA.tools.resolve_implementation_plan
python3 -m starVLA.tools.export_review_artifact_index
python3 -m starVLA.tools.audit_drive_goal_readiness
python3 -m starVLA.tools.audit_drive_goal_readiness \
  --review-state outputs/review_evidence/review_state.json \
  --sota-training-matrix outputs/review_evidence/sota_training_matrix.json \
  --implementation-ledger outputs/review_evidence/implementation_evidence_ledger.json \
  --p2-pretraining-trainability "$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY"
python3 -m starVLA.tools.validate_review_plan --require-lock
```

For code/test verification after plan changes:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest discover tests
python3 -m ruff check starVLA/adapters starVLA/canonical starVLA/eval starVLA/tools \
  starVLA/model/framework/base_framework.py starVLA/model/framework/reproductions \
  starVLA/algorithm_coverage_plan.py starVLA/algorithm_execution_plan.py \
  starVLA/external_vla_sources.py starVLA/reproduction_plan.py starVLA/traceability_plan.py \
  tests/model tests/tools tests/adapters tests/canonical tests/dataloader tests/eval
```

Full-repo ruff is intentionally not the review gate yet because legacy robot
training modules still contain pre-existing style and import issues unrelated
to the native driving plan.

## Approval Checklist

- [ ] Native folder layout is accepted.
- [ ] Dataset gate order is accepted.
- [ ] Official metric order is accepted.
- [ ] Algorithm execution queue is accepted.
- [ ] P2 py123d scope is accepted.
- [ ] Claim boundaries are accepted.
- [ ] Source-only upstream rows remain source-only until code is released.
- [ ] DWC/PPU private paths stay out of committed defaults.
