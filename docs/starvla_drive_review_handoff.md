# StarVLA-Drive Review Handoff

This is the one-page approval surface. Use it to decide whether the native autonomous-driving VLA/WMA plan can move from planning into broad DWC/PPU execution.

## Review Decision

Approve, edit, or reject these six implementation locks in `docs/starvla_drive_review_decisions.md`:

```text
official_metric_order = navsim_first
first_heavy_direct_vla_backbone = qwen
opendrivevla_autovla_scope = opendrive_first_auto_backlog
post_nuscenes_dwc_gate_order = waymo_first
emerging_2026_algorithm_scope = tracked_backlog
p2_py123d_scope = fixture_only
```

## What Approval Means

- Keep autonomous driving native under `starVLA/`, not under `domains/`.
- Treat `CanonicalDrivingWindow + manifest` as the internal training/eval contract.
- Use public fixtures for community smoke and DWC/PPU artifacts for real trainability.
- Keep NAVSIM, Waymo, Bench2Drive, and nuScenes official metric artifacts separate from loss smokes.
- Keep source-only repos source-only until executable upstream code, recipes, and metrics exist.

## Current Scope To Approve

- Planned trainable framework rows: `82`.
- Public autonomous-driving fixture families: `8`.
- Public VLA/WMA source rows: `77` cloned or represented, `12` pending no-public-code rows.
- Strict DWC real-data proof currently covers `81/82` planned frameworks.
- Fresh framework-level DWC/PPU rows still required: `R3DPACompat`.
- `OpenTau`, `DriveFine`, and `DriveDreamer-Policy` remain source-only or paper-stub rows.
- Waymo RFS, Bench2Drive CARLA score, and faithful SOTA artifacts remain explicit blockers.

## Files To Review In Order

1. `docs/starvla_drive_review_acceptance_matrix.md`: original-objective acceptance matrix.
2. `docs/starvla_drive_review_artifact_index.json` and `docs/starvla_drive_review_artifact_index.md`: machine-readable and human-readable review artifact index.
3. `docs/starvla_drive_review_plan.md`: human review entrypoint and evidence levels.
4. `docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md`: task-by-task execution plan for full trainability, algorithm promotion, and horizontal evaluation.
5. `docs/starvla_drive_review_packet.md`: generated full dataset, algorithm, gate, evidence, and traceability tables.
6. `docs/starvla_drive_review_decisions.md`: lock values to approve or edit.
7. `docs/starvla_drive_execution_runbook.md`: execution queue after approval.
8. `docs/starvla_drive_training_launch_matrix.md`: dataset/framework command matrix.
9. `docs/third_party_vla_sources.md` and `docs/upstream_reproduction_readiness.md`: upstream source and reproduction readiness audits.

## First Execution Queue After Approval

1. Refresh public fixture trainability and unified smoke leaderboard.
2. Run/refresh DWC nuScenes-mini, NAVSIM, Waymo E2E, and Bench2Drive gates.
3. Run the latest public-source DWC gate, then generate `outputs/starvla_drive/dwc_launch_environment.json` and `outputs/starvla_drive/dwc_launch_environment.sh` with `starVLA.tools.resolve_dwc_launch_environment`.
4. Keep AV2 and KITTI-360 blocked until standard trajectory-action roots are available.
5. Promote official metrics only through NAVSIM PDMS/EPDMS, Waymo RFS/export, and Bench2Drive CARLA artifacts.
6. Fill reproduction dossiers only when upstream recipe, checkpoint/config mapping, license note, and official metrics are available.

## Validation Before Approval

```bash
python3 -m starVLA.tools.export_review_package
python3 -m starVLA.tools.review_status
python3 -m starVLA.tools.resolve_implementation_plan
python3 -m starVLA.tools.export_review_artifact_index
python3 -m starVLA.tools.validate_review_plan --require-lock
```

Expected status: `review_ready=true`, `implementation_locked=true`, `next_action=start_locked_implementation`.

## Non-Claims

- `82/82` public fixture trainability is not by itself DWC real-data evidence.
- Cloning a repo into `third_party/` is not faithful reproduction.
- A finite training loss is not an official metric or SOTA claim.
- P2 AV2/KITTI-360 pretraining rows are not trajectory-action readiness.
