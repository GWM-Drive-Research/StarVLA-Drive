# StarVLA-Drive Review Decisions

Use this file to record review decisions before broad implementation continues.
The source review packet is `docs/starvla_drive_review_packet.md`.

## Review Scope Checklist

- [x] `native_folder_layout`: approve the native StarVLA layout in
  `starVLA/native_layout_plan.py` and `docs/starvla_drive_review_packet.md`;
  keep `starVLA/canonical/`, `starVLA/adapters/`, and
  `starVLA/model/framework/reproductions/` as native package locations.
- [x] `p0_p1_trainability`: approve the trainability gate plan in
  `starVLA/dataset_plan.py` and `starVLA/gate_execution_plan.py` for
  `examples/NAVSIM/`, `examples/nuScenes/`, `examples/WaymoE2E/`, and
  `examples/Bench2Drive/`, plus P2 fixture-only coverage in
  `examples/Argoverse2/`, `examples/nuPlan/`, `examples/KITTI360/`, and
  `examples/PandaSet/`.
- [x] `dwc_ppu_real_data_gates`: approve DWC/PPU gates in
  `starVLA/dwc_gate_plan.py` and `docs/dwc_ppu_validation.md`, including
  `dwc-nuscenes-mini-raw`, `dwc-waymo-e2e-shard`, and
  `dwc-bench2drive-route`.
- [x] `key_algorithm_execution`: approve the algorithm plan in
  `starVLA/reproduction_plan.py`, `starVLA/algorithm_coverage_plan.py`, and
  `starVLA/algorithm_execution_plan.py`, including `A0-navsim-baselines` and
  `A7-emerging-2026-review-backlog`.
- [x] `evidence_contracts`: approve the artifact, validation command, success
  criteria, claim boundary, and storage policy contracts generated from
  `starVLA/evidence_plan.py`.
- [x] `official_metric_boundaries`: approve that NAVSIM PDMS/EPDMS,
  Waymo RFS/challenge export, Bench2Drive closed-loop driving score, and
  `faithful_reproduction` claims require metric/export artifacts.
- [x] `open_source_hygiene`: approve public fixtures, private paths, optional
  dependency boundaries where py123d remains optional, and dataset license
  documentation requirements.

## Decision Impact Summary

- `official_metric_order`: controls whether NAVSIM, Waymo, or Bench2Drive
  becomes the first official metric gate.
- `first_heavy_direct_vla_backbone`: controls whether Qwen, Gemma, or
  CosmosReason receives the first heavy direct-VLA implementation.
- `opendrivevla_autovla_scope`: controls whether OpenDriveVLA and AutoVLA are
  first-class now or remain compatibility backlog.
- `post_nuscenes_dwc_gate_order`: controls whether Waymo E2E conversion or
  Bench2Drive route conversion follows the passed nuScenes tiny gate.
- `emerging_2026_algorithm_scope`: controls whether MindVLA-U1, SAMoE-VLA,
  AutoMoT, LVDrive, LatentVLA, or StyleVLA move from tracked backlog to
  first-class implementation.
- `p2_py123d_scope`: controls whether P2 datasets stay fixture/py123d-row based
  or receive native raw builders in the first public release.

## Approved Defaults

- [x] Approve the review packet as written.
- [ ] Approve with edits recorded below.
- [ ] Do not approve yet; revise the plan before implementation broadens.

## Allowed Review Lock Values

- `official_metric_order`: `navsim_first`, `waymo_first`,
  `bench2drive_first`
- `first_heavy_direct_vla_backbone`: `qwen`, `gemma`, `cosmos_reason`
- `opendrivevla_autovla_scope`: `opendrive_first_auto_backlog`,
  `both_first_class`, `both_backlog`
- `post_nuscenes_dwc_gate_order`: `waymo_first`, `bench2drive_first`,
  `parallel_if_capacity_allows`
- `emerging_2026_algorithm_scope`: `tracked_backlog`,
  `promote_mindvla_u1`, `promote_samoe_or_automot`,
  `promote_lvdrive_latent_style`
- `p2_py123d_scope`: `fixture_only`, `add_av2_builder`,
  `add_nuplan_builder`, `add_av2_and_nuplan_builders`

## Decision 1: Official Metric Order

Question: Keep NAVSIM as the first official metric gate, with Waymo and Bench2Drive promoted after trainability gates?

- [x] Yes, keep NAVSIM first.
- [ ] No, promote Waymo first.
- [ ] No, promote Bench2Drive first.

Reviewer Notes:

```text
Approved default: keep NAVSIM first.
```

## Decision 2: First Heavy Direct-VLA Backbone

Question: Start direct VLA with Qwen-compatible trajectory heads, or make Gemma/CosmosReason the first heavy backbone?

- [x] Start with Qwen-compatible trajectory heads.
- [ ] Start with Gemma.
- [ ] Start with CosmosReason.

Reviewer Notes:

```text
Approved default: start with Qwen-compatible trajectory heads.
```

## Decision 3: OpenDriveVLA And AutoVLA Scope

Question: Add OpenDriveVLA and AutoVLA as first-class framework entries now, or keep them as compatibility backlog?

- [ ] Add both as first-class entries now.
- [x] Add OpenDriveVLA now and keep AutoVLA as backlog.
- [ ] Keep both as compatibility backlog.

Reviewer Notes:

```text
Approved default: OpenDriveVLA first, AutoVLA backlog.
```

## Decision 4: Post-nuScenes DWC Gate Order

Question: After nuScenes, run the Waymo E2E TFRecord gate before Bench2Drive route extraction, or invert that order?

- [x] Run Waymo E2E TFRecord gate first.
- [ ] Run Bench2Drive route extraction first.
- [ ] Run both in parallel if PPU/storage pressure allows.

Reviewer Notes:

```text
Approved default: run Waymo E2E before Bench2Drive after nuScenes.
```

## Decision 5: Emerging 2026 Algorithm Scope

Question: Promote any 2026 emerging algorithms (MindVLA-U1, SAMoE-VLA, AutoMoT, LVDrive, LatentVLA, StyleVLA) into first-class entries now, or keep them as tracked backlog?

- [x] Keep all as tracked backlog until P0/P1 gates are green.
- [ ] Promote MindVLA-U1 streaming VLA now.
- [ ] Promote SAMoE-VLA or AutoMoT mixture-of-experts now.
- [ ] Promote LVDrive/LatentVLA/StyleVLA latent or style variants now.

Reviewer Notes:

```text
Approved default: keep emerging 2026 methods as tracked backlog.
```

## Decision 6: P2 py123d Dataset Scope

Question: Keep P2 py123d datasets fixture-only for the first public release, or add AV2/nuPlan raw builders alongside nuScenes?

- [x] Keep P2 datasets fixture-only for the first public release.
- [ ] Add AV2 raw builder alongside nuScenes.
- [ ] Add nuPlan raw builder alongside nuScenes.
- [ ] Add both AV2 and nuPlan raw builders.

Reviewer Notes:

```text
Approved default: keep P2 py123d datasets fixture-only.
```

## Recommended Defaults

These implementation recommendations were approved by review and copied into
the `Implementation Lock` below.

```text
official_metric_order = navsim_first
first_heavy_direct_vla_backbone = qwen
opendrivevla_autovla_scope = opendrive_first_auto_backlog
post_nuscenes_dwc_gate_order = waymo_first
emerging_2026_algorithm_scope = tracked_backlog
p2_py123d_scope = fixture_only
```

## Implementation Lock

After review, copy the approved choices here:

```text
official_metric_order = navsim_first
first_heavy_direct_vla_backbone = qwen
opendrivevla_autovla_scope = opendrive_first_auto_backlog
post_nuscenes_dwc_gate_order = waymo_first
emerging_2026_algorithm_scope = tracked_backlog
p2_py123d_scope = fixture_only
```

Check review readiness and lock status:

```bash
python3 -m starVLA.tools.review_status
```

Preview the locked implementation queues:

```bash
python3 -m starVLA.tools.resolve_implementation_plan
```

Export the executable runbook after approval:

```bash
python3 -m starVLA.tools.export_execution_runbook \
  --decisions docs/starvla_drive_review_decisions.md \
  --output docs/starvla_drive_execution_runbook.md
```

Validate that the review is locked before broad implementation continues:

```bash
python3 -m starVLA.tools.validate_review_plan --require-lock
```
