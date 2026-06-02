# StarVLA-Drive Review Artifact Index

This index is the CI/PR handoff surface for the native autonomous-driving review packet.

## Review Status

- `review_ready`: `true`
- `implementation_locked`: `true`
- `next_action`: `start_locked_implementation`

## Counts

- Planned trainable frameworks: `82`
- Public dataset fixture families: `8`
- Public VLA/WMA source rows: `77`
- Pending no-public-code rows: `12`
- DWC real trainability: `81/82`
- Faithful SOTA claims: `0`

## Review Artifacts

| Path | Role | Generator | Required |
| --- | --- | --- | --- |
| docs/starvla_drive_review_artifact_index.json | machine-readable index for CI, PR handoff, and release audits | python3 -m starVLA.tools.export_review_artifact_index | yes |
| docs/starvla_drive_review_artifact_index.md | human-readable index for reviewers | python3 -m starVLA.tools.export_review_artifact_index | yes |
| docs/starvla_drive_review_package_summary.json | machine-readable one-command review package summary | python3 -m starVLA.tools.export_review_package | yes |
| docs/starvla_drive_review_package_summary.md | human-readable one-command review package summary | python3 -m starVLA.tools.export_review_package | yes |
| docs/starvla_drive_review_acceptance_matrix.md | objective-level acceptance matrix | python3 -m starVLA.tools.export_review_acceptance_matrix --output docs/starvla_drive_review_acceptance_matrix.md | yes |
| docs/starvla_drive_review_handoff.md | one-page approval handoff | python3 -m starVLA.tools.export_review_handoff --output docs/starvla_drive_review_handoff.md | yes |
| docs/starvla_drive_review_plan.md | reviewer-facing master plan | python3 -m starVLA.tools.export_review_master_plan --output docs/starvla_drive_review_plan.md | yes |
| docs/starvla_drive_review_brief.md | concise current evidence state | python3 -m starVLA.tools.export_review_brief --output docs/starvla_drive_review_brief.md | yes |
| docs/starvla_drive_review_checklist.json | machine-readable human review checklist | python3 -m starVLA.tools.export_review_checklist --output-json docs/starvla_drive_review_checklist.json --output-md docs/starvla_drive_review_checklist.md | yes |
| docs/starvla_drive_review_checklist.md | human review checklist with approval items and non-claim boundaries | python3 -m starVLA.tools.export_review_checklist --output-json docs/starvla_drive_review_checklist.json --output-md docs/starvla_drive_review_checklist.md | yes |
| docs/starvla_drive_current_review_state.json | machine-readable current review state generated from plan sources | python3 -m starVLA.tools.export_current_review_state --output-json docs/starvla_drive_current_review_state.json --output-md docs/starvla_drive_current_review_state.md | yes |
| docs/starvla_drive_current_review_state.md | human-readable current review state and stale-count guard | python3 -m starVLA.tools.export_current_review_state --output-json docs/starvla_drive_current_review_state.json --output-md docs/starvla_drive_current_review_state.md | yes |
| docs/starvla_drive_plan_completeness.json | machine-readable planning completeness gate | python3 -m starVLA.tools.audit_review_plan_completeness --output-json docs/starvla_drive_plan_completeness.json --output-md docs/starvla_drive_plan_completeness.md | yes |
| docs/starvla_drive_plan_completeness.md | human-readable planning completeness gate | python3 -m starVLA.tools.audit_review_plan_completeness --output-json docs/starvla_drive_plan_completeness.json --output-md docs/starvla_drive_plan_completeness.md | yes |
| docs/starvla_drive_goal_readiness.json | machine-readable active-goal readiness audit | python3 -m starVLA.tools.audit_drive_goal_readiness --review-state docs/starvla_drive_current_review_state.json --output docs/starvla_drive_goal_readiness.json | yes |
| docs/starvla_drive_goal_readiness.md | human-readable active-goal readiness audit | python3 -m starVLA.tools.export_review_package | yes |
| docs/starvla_drive_review_packet.md | full generated dataset, algorithm, gate, evidence, and traceability packet | python3 -m starVLA.tools.export_review_plan --format markdown --output docs/starvla_drive_review_packet.md | yes |
| docs/starvla_drive_review_decisions.md | review lock values and reviewer notes | edited by reviewer, then checked by python3 -m starVLA.tools.validate_review_plan --require-lock | yes |
| docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md | task-by-task full trainability, algorithm promotion, and horizontal evaluation plan | maintained as the human-review execution plan before broad DWC/PPU implementation continues | yes |
| docs/starvla_drive_execution_runbook.md | recommended execution preview | python3 -m starVLA.tools.export_execution_runbook --recommended-preview --output docs/starvla_drive_execution_runbook.md | yes |
| docs/starvla_drive_locked_execution_runbook.md | post-lock execution snapshot | python3 -m starVLA.tools.export_execution_runbook --decisions docs/starvla_drive_review_decisions.md --output docs/starvla_drive_locked_execution_runbook.md | no |
| docs/starvla_drive_training_launch_matrix.md | dataset/framework launch matrix | python3 -m starVLA.tools.export_training_launch_matrix --output docs/starvla_drive_training_launch_matrix.md | yes |
| docs/third_party_vla_sources.md | upstream public source audit | python3 -m starVLA.tools.audit_external_vla_sources --require-clones --output-json docs/third_party_vla_sources.json --output-md docs/third_party_vla_sources.md | yes |
| docs/third_party_vla_source_freshness.json | optional network-backed remote HEAD freshness audit for third_party clones | python3 -m starVLA.tools.audit_external_vla_sources --require-clones --check-remote --remote-timeout 5 --output-json docs/third_party_vla_source_freshness.json --output-md docs/third_party_vla_source_freshness.md | no |
| docs/third_party_vla_source_freshness.md | human-readable remote freshness status for latest public-source sweeps | python3 -m starVLA.tools.audit_external_vla_sources --require-clones --check-remote --remote-timeout 5 --output-json docs/third_party_vla_source_freshness.json --output-md docs/third_party_vla_source_freshness.md | no |
| docs/latest_autodrive_vla_source_discovery.json | machine-readable latest company/university source discovery audit | python3 -m starVLA.tools.export_latest_source_discovery --output-json docs/latest_autodrive_vla_source_discovery.json --output-md docs/latest_autodrive_vla_source_discovery.md | yes |
| docs/latest_autodrive_vla_source_discovery.md | human-readable latest company/university source discovery audit | python3 -m starVLA.tools.export_latest_source_discovery --output-json docs/latest_autodrive_vla_source_discovery.json --output-md docs/latest_autodrive_vla_source_discovery.md | yes |
| docs/upstream_reproduction_readiness.md | faithful-reproduction readiness audit | python3 -m starVLA.tools.audit_upstream_reproduction_readiness --output-json docs/upstream_reproduction_readiness.json --output-md docs/upstream_reproduction_readiness.md | yes |
| docs/dwc_ppu_validation.md | DWC/PPU evidence and blocker runbook | maintained from DWC/PPU validation artifacts; no private paths in committed defaults | yes |
| docs/dwc_known_candidate_structure_probe.json | public-safe structure probe for known AV2/KITTI-360 DWC candidate roots | python3 -m starVLA.tools.probe_dwc_known_candidate_roots --public-safe --av2-root "$DWC_AV2_ROOT" --av2-root "$DWC_AV2_SEARCH_ROOT" --kitti360-root "$DWC_KITTI360_ROOT" --kitti360-root "$DWC_KITTI360_SEARCH_ROOT" --output-json docs/dwc_known_candidate_structure_probe.json --output-md docs/dwc_known_candidate_structure_probe.md | yes |
| docs/dwc_known_candidate_structure_probe.md | human-readable confirmation that known DWC candidates are not standard raw layouts | python3 -m starVLA.tools.probe_dwc_known_candidate_roots --public-safe --av2-root "$DWC_AV2_ROOT" --av2-root "$DWC_AV2_SEARCH_ROOT" --kitti360-root "$DWC_KITTI360_ROOT" --kitti360-root "$DWC_KITTI360_SEARCH_ROOT" --output-json docs/dwc_known_candidate_structure_probe.json --output-md docs/dwc_known_candidate_structure_probe.md | yes |
| docs/p2_dataset_remediation_plan.json | public-safe AV2/KITTI-360 raw-root remediation evidence from the latest DWC audit | python3 -m starVLA.tools.export_p2_dataset_remediation_plan --dwc-audit "$STARVLA_DWC_WORKDIR/audits/dwc_gate_inputs_p2_latest.json" --public-safe --output-json docs/p2_dataset_remediation_plan.json --output-md docs/p2_dataset_remediation_plan.md | yes |
| docs/p2_dataset_remediation_plan.md | human-readable P2 raw-root blocker and next-step plan | python3 -m starVLA.tools.export_p2_dataset_remediation_plan --dwc-audit "$STARVLA_DWC_WORKDIR/audits/dwc_gate_inputs_p2_latest.json" --public-safe --output-json docs/p2_dataset_remediation_plan.json --output-md docs/p2_dataset_remediation_plan.md | yes |
| outputs/starvla_drive/trainability/latest_public_source_dwc_gate.json | strict DWC/PPU trainability artifact for the newest public-source framework rows | python3 -m starVLA.tools.run_latest_public_source_dwc_gate --device auto --output outputs/starvla_drive/trainability/latest_public_source_dwc_gate.json --navsim-manifest "$STARVLA_DWC_NAVSIM_MANIFEST" --navsim-root "$STARVLA_DWC_NAVSIM_ROOT" --nuscenes-manifest "$STARVLA_DWC_NUSCENES_MANIFEST" --nuscenes-root "$STARVLA_DWC_NUSCENES_ROOT" --bench2drive-manifest "$STARVLA_DWC_BENCH2DRIVE_MANIFEST" --bench2drive-root "$STARVLA_DWC_BENCH2DRIVE_ROOT" --nuplan-manifest "$STARVLA_DWC_NUPLAN_MANIFEST" --nuplan-root "$STARVLA_DWC_NUPLAN_ROOT" --kitti360-manifest "$STARVLA_DWC_KITTI360_MANIFEST" --kitti360-root "$STARVLA_DWC_KITTI360_ROOT" | no |
| outputs/starvla_drive/dwc_launch_environment.json | resolved DWC launch environment JSON after real trainability artifacts exist | python3 -m starVLA.tools.resolve_dwc_launch_environment --trainability-artifact "$STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE" --output-json outputs/starvla_drive/dwc_launch_environment.json --output-sh outputs/starvla_drive/dwc_launch_environment.sh | no |
| outputs/starvla_drive/dwc_launch_environment.sh | copyable DWC launch exports and trainability commands | python3 -m starVLA.tools.resolve_dwc_launch_environment --trainability-artifact "$STARVLA_LATEST_PUBLIC_SOURCE_DWC_GATE" --output-json outputs/starvla_drive/dwc_launch_environment.json --output-sh outputs/starvla_drive/dwc_launch_environment.sh | no |

## Current Blockers

- R3DPACompat needs a fresh DWC/PPU real-data trainability row
- Waymo RFS/export artifact is required before Waymo benchmark comparability
- Bench2Drive CARLA closed-loop score is required before Bench2Drive benchmark comparability
- Faithful SOTA claims require upstream recipe, checkpoint/config mapping, license note, and official metrics

## Source-Only Rows

`OpenTau`, `DriveFine`, `DriveDreamer-Policy`

## Non-Claims

- 82/82 public fixture trainability is not by itself DWC real-data evidence
- Cloning a repo into third_party is not faithful reproduction
- A finite training loss is not an official metric or SOTA claim
- P2 AV2/KITTI-360 pretraining rows are not trajectory-action readiness

## Validation Commands

```bash
python3 -m starVLA.tools.export_review_package
python3 -m starVLA.tools.review_status
python3 -m starVLA.tools.resolve_implementation_plan
python3 -m starVLA.tools.audit_drive_goal_readiness
KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_latest_public_source_dwc_gate --allow-public-fixtures --device cpu --output outputs/review_evidence/latest_public_source_fixture_gate.json
python3 -m starVLA.tools.validate_review_plan --require-lock
KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest discover tests
```

## Source Modules

- `starVLA/dataset_plan.py`
- `starVLA/dwc_gate_plan.py`
- `starVLA/gate_execution_plan.py`
- `starVLA/native_layout_plan.py`
- `starVLA/reproduction_plan.py`
- `starVLA/algorithm_coverage_plan.py`
- `starVLA/algorithm_execution_plan.py`
- `starVLA/evidence_plan.py`
- `starVLA/external_vla_sources.py`
- `starVLA/latest_source_discovery_plan.py`
- `starVLA/roadmap_plan.py`
- `starVLA/traceability_plan.py`
- `starVLA/tools/export_latest_source_discovery.py`
- `starVLA/tools/export_review_package.py`
- `starVLA/tools/run_latest_public_source_dwc_gate.py`
