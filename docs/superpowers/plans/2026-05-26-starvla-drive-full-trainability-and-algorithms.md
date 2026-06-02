# StarVLA-Drive Full Trainability And Algorithm Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make StarVLA-Drive reviewable as a native autonomous-driving VLA/WMA framework: every dataset gate is explicit, every planned algorithm row has a launchable training path, and faithful SOTA reproduction is separated from compatibility trainability.

**Architecture:** StarVLA-Drive stays native under `starVLA/`, with `CanonicalDrivingWindow + manifest` as the only training/eval contract. Dataset adapters convert raw public or DWC data into canonical manifests, framework entries consume `manifest_dataset`, and unified evaluation reads normalized artifacts rather than dataset-specific training logs.

**Tech Stack:** Python dataclasses, PyTorch, StarVLA framework registry, canonical JSONL manifests, DWC/PPU gates, NAVSIM, nuScenes, Waymo E2E, Bench2Drive, py123d-compatible exports, unittest, ruff.

---

## Current Review Baseline

Authoritative source files:

- `starVLA/dataset_plan.py`: dataset rows, current trainability status, next evidence.
- `starVLA/reproduction_plan.py`: 80 planned algorithm/framework rows and smoke configs.
- `starVLA/algorithm_execution_plan.py`: algorithm execution stages A0-A8.
- `starVLA/gate_execution_plan.py`: dataset gate stages G0-G6.
- `starVLA/evidence_plan.py`: required evidence contracts.
- `docs/starvla_drive_training_launch_matrix.md`: generated dataset/framework launch matrix.
- `docs/starvla_drive_current_review_state.md`: generated review status snapshot.
- `docs/third_party_vla_sources.md`: public source and no-public-code audit.
- `docs/upstream_reproduction_readiness.md`: upstream faithful-reproduction readiness audit.

Current evidence state:

- `82/82 framework rows` have training launch rows; `81/82 framework rows` currently have DWC real-trainability evidence.
- Fresh DWC rows are still required for `R3DPACompat`, because DWC currently exposes KITTI-360 fallback/pretraining data rather than the standard raw trajectory-action root.
- DWC trajectory-action ready datasets: NAVSIM/OpenScene, nuScenes mini, Waymo E2E, Bench2Drive, nuPlan, PandaSet.
- DWC trajectory-action blocked datasets: AV2 and KITTI-360, because current DWC candidates are not confirmed standard trajectory-action roots.
- Waymo RFS and Bench2Drive CARLA are still metric blockers, not trainability blockers.
- faithful SOTA reproduction count is intentionally `0` until upstream recipe, checkpoint/config mapping, license notes, and official metric artifacts exist.

Review decision boundary:

- Approving this plan means continuing broad execution after the current review packet, not claiming SOTA now.
- Compatibility trainability means finite loss/backward/update on canonical manifests.
- faithful SOTA reproduction means a verified upstream recipe plus official metric artifact.
- Public fixture trainability is useful for community reproducibility but does not replace DWC real-data proof.

### Task 1: Freeze Review Scope And Claim Boundaries

**Files:**
- Modify: `docs/starvla_drive_review_decisions.md`
- Modify: `docs/starvla_drive_review_handoff.md`
- Modify: `docs/starvla_drive_current_review_state.md`
- Test: `tests/tools/test_export_review_plan.py`
- Test: `tests/tools/test_export_current_review_state.py`

- [ ] **Step 1: Verify current generated review state**

Run:

```bash
python3 -m starVLA.tools.validate_review_plan --require-lock
```

Expected: `StarVLA-Drive review plan validation passed.`

- [ ] **Step 2: Review the six locks**

Open `docs/starvla_drive_review_decisions.md` and confirm or edit:

```text
official_metric_order = navsim_first
first_heavy_direct_vla_backbone = qwen
opendrivevla_autovla_scope = opendrive_first_auto_backlog
post_nuscenes_dwc_gate_order = waymo_first
emerging_2026_algorithm_scope = tracked_backlog
p2_py123d_scope = fixture_only
```

Expected: values stay explicit; no `TBD`, `none`, or blank lock value remains.

- [ ] **Step 3: Keep non-claims visible**

Confirm these remain visible in generated docs:

```text
finite loss is not an official metric
third_party clone is not faithful reproduction
AV2/KITTI-360 pretraining-only rows are not trajectory-action readiness
```

Run:

```bash
rg -n "finite training loss|faithful reproduction|AV2|KITTI-360" docs/starvla_drive_*.md
```

Expected: the boundary appears in review state, handoff, and artifact index.

- [ ] **Step 4: Commit only after approval**

```bash
git add docs/starvla_drive_review_decisions.md docs/starvla_drive_review_handoff.md docs/starvla_drive_current_review_state.md
git commit -m "docs: lock starvla drive review boundaries"
```

### Task 2: Make Every Dataset Gate Explicit

**Files:**
- Modify: `starVLA/dataset_plan.py`
- Modify: `starVLA/dwc_gate_plan.py`
- Modify: `starVLA/gate_execution_plan.py`
- Modify: `starVLA/tools/audit_dwc_gate_inputs.py`
- Modify: `starVLA/tools/export_p2_dataset_remediation_plan.py`
- Test: `tests/tools/test_export_review_plan.py`
- Test: `tests/tools/test_audit_dwc_gate_inputs.py`
- Test: `tests/tools/test_export_p2_dataset_remediation_plan.py`

- [ ] **Step 1: Reconfirm ready dataset gates**

Run the DWC-gate input audit with public-safe output:

```bash
python3 -m starVLA.tools.export_current_review_state \
  --output-json docs/starvla_drive_current_review_state.json \
  --output-md docs/starvla_drive_current_review_state.md
```

Expected: `DWC trajectory-action ready datasets: 6`; blocked datasets remain `2`.

- [ ] **Step 2: Turn AV2 into a standard trajectory-action gate**

Update `starVLA/dataset_plan.py` and `starVLA/dwc_gate_plan.py` only after a standard AV2 root is found through env vars, not hardcoded paths:

```bash
export STARVLA_DWC_ARGOVERSE2_MANIFEST=<canonical-av2-manifest-jsonl>
export STARVLA_DWC_ARGOVERSE2_WINDOW_ROOT=<canonical-av2-window-root>
```

Done when:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke \
  --case argoverse2_fixture \
  --device cpu \
  --device cuda_if_available \
  --argoverse2-manifest "$STARVLA_DWC_ARGOVERSE2_MANIFEST" \
  --argoverse2-root "$STARVLA_DWC_ARGOVERSE2_WINDOW_ROOT" \
  --output "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/argoverse2_dwc.json"
```

Expected: status `pass`, finite loss on CPU and PPU/CUDA.

- [ ] **Step 3: Turn KITTI-360 into a standard raw/pretraining gate**

Update `starVLA/dataset_plan.py` only after a standard KITTI-360 raw root or accepted world/pretraining root is found through env vars:

```bash
export STARVLA_DWC_KITTI360_MANIFEST=<canonical-kitti360-manifest-jsonl>
export STARVLA_DWC_KITTI360_WINDOW_ROOT=<canonical-kitti360-window-root>
```

Done when:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke \
  --case kitti360_fixture \
  --device cpu \
  --device cuda_if_available \
  --kitti360-manifest "$STARVLA_DWC_KITTI360_MANIFEST" \
  --kitti360-root "$STARVLA_DWC_KITTI360_WINDOW_ROOT" \
  --output "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/kitti360_dwc.json"
```

Expected: status `pass`, with claim level documented as trajectory-action or pretraining-only.

- [ ] **Step 4: Regenerate dataset launch docs**

```bash
python3 -m starVLA.tools.export_training_launch_matrix \
  --output-json docs/starvla_drive_training_launch_matrix.json \
  --output-md docs/starvla_drive_training_launch_matrix.md
python3 -m starVLA.tools.export_current_review_state \
  --output-json docs/starvla_drive_current_review_state.json \
  --output-md docs/starvla_drive_current_review_state.md
```

Expected: generated docs match the current dataset gate states.

- [ ] **Step 5: Commit dataset gate changes after review**

```bash
git add starVLA/dataset_plan.py starVLA/dwc_gate_plan.py starVLA/gate_execution_plan.py docs/starvla_drive_training_launch_matrix.* docs/starvla_drive_current_review_state.*
git commit -m "feat: close starvla drive dataset trainability gates"
```

### Task 3: Promote Key VLA/WMA Algorithms By Evidence Level

**Files:**
- Modify: `starVLA/reproduction_plan.py`
- Modify: `starVLA/algorithm_coverage_plan.py`
- Modify: `starVLA/algorithm_execution_plan.py`
- Modify: `starVLA/model/framework/base_framework.py`
- Modify: `starVLA/model/framework/reproductions/driving_algorithm_zoo.py`
- Modify: `examples/*/train_files/*.yaml`
- Test: `tests/model/test_algorithm_registry.py`
- Test: `tests/model/test_reproduction_plan.py`
- Test: `tests/tools/test_export_review_plan.py`

- [ ] **Step 1: Keep the algorithm family order fixed**

Review and preserve this execution order:

```text
A0 NAVSIM/PDM/TransFuser baselines
A1 Direct VLA: QwenDrivingTrajectory, OpenDriveVLA, AutoVLA
A2 Diffusion/flow planners: DiffusionLTF, WAM-Flow, WAM-Diff
A3 Bench2Drive direct VLA: UniDriveVLA, SimLingo, ORION, WiseAD
A4 Latent reasoning: LaST-VLA, ChainFlow-VLA
A5 World-model/WMA: DriveWorld, CoWorld, UniWorld, GenieDrive, DrivePI, DriveJEPA
A6 Reasoning VLA: Alpamayo/ReasoningVLA
A7 Emerging backlog: source-only or no-public-code rows
A8 Latest company/university open-source expansion
```

Expected: every framework in `starVLA/reproduction_plan.py` is covered by `starVLA/algorithm_execution_plan.py`.

- [ ] **Step 2: Trainability gate each promoted algorithm**

Run the current all-ready DWC command from `docs/starvla_drive_training_launch_matrix.md`:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke \
  --device cuda_if_available \
  --output "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/all_ready_real_dwc.json" \
  --include-p2 \
  --case navsim_fixture \
  --case nuscenes_fixture \
  --case waymo_e2e_fixture \
  --case bench2drive_fixture \
  --case nuplan_fixture \
  --case pandaset_fixture
```

Expected: all planned promoted framework rows either pass or have an explicit dataset-root blocker.

- [ ] **Step 3: Keep no-public-code rows out of trainability claims**

Confirm these remain pending/source-only until public executable code exists:

```text
VLA-World
XPENG VLA 2.0 / X-World
UniDrive-WM
DiffVLA
OpenTau
DriveFine
DriveDreamer-Policy
```

Run:

```bash
python3 -m starVLA.tools.audit_external_vla_sources --require-clones \
  --output-json docs/third_party_vla_sources.json \
  --output-md docs/third_party_vla_sources.md
```

Expected: no missing clones for open-source rows; pending rows remain non-trainable.

- [ ] **Step 4: Commit algorithm plan changes after review**

```bash
git add starVLA/reproduction_plan.py starVLA/algorithm_coverage_plan.py starVLA/algorithm_execution_plan.py starVLA/model/framework/base_framework.py starVLA/model/framework/reproductions/driving_algorithm_zoo.py examples docs/third_party_vla_sources.*
git commit -m "feat: map key driving vla algorithms to trainable starvla rows"
```

### Task 4: Finish Unified Horizontal Evaluation

**Files:**
- Modify: `starVLA/eval/official_benchmark_gates.py`
- Modify: `starVLA/eval/navsim_eval.py`
- Modify: `starVLA/eval/waymo_e2e_export.py`
- Modify: `starVLA/eval/bench2drive_adapter.py`
- Modify: `starVLA/tools/audit_dwc_sota_readiness.py`
- Modify: `starVLA/tools/unified_leaderboard.py`
- Test: `tests/eval/test_official_benchmark_gates.py`
- Test: `tests/tools/test_audit_dwc_sota_readiness.py`
- Test: `tests/tools/test_unified_leaderboard.py`

- [ ] **Step 1: Normalize NAVSIM PDMS/EPDMS**

Run:

```bash
python3 -m starVLA.eval.official_benchmark_gates \
  --navsim-metrics "$STARVLA_NAVSIM_METRICS_ARTIFACT" \
  --output "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_benchmark_gates.json"
```

Expected: NAVSIM row is official-ready, with PDMS/EPDMS parsed into the unified artifact.

- [ ] **Step 2: Normalize Waymo RFS/export**

Run after a real Waymo SDK or accepted challenge export runtime is available:

```bash
python3 -m starVLA.eval.waymo_e2e_export \
  --predictions "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/predictions/waymo.jsonl" \
  --output "$STARVLA_WAYMO_SUBMISSION_ARTIFACT"
python3 -m starVLA.eval.official_benchmark_gates \
  --waymo-rfs "$STARVLA_WAYMO_RFS_ARTIFACT" \
  --waymo-submission "$STARVLA_WAYMO_SUBMISSION_ARTIFACT" \
  --output "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_benchmark_gates.json"
```

Expected: Waymo row moves from `passed_metric_pending` to official-comparable.

- [ ] **Step 3: Normalize Bench2Drive CARLA score**

Run after CARLA/Bench2Drive route scoring is available:

```bash
python3 -m starVLA.eval.bench2drive_adapter \
  --score-json "$BENCH2DRIVE_SCORE_JSON" \
  --control-export "$STARVLA_BENCH2DRIVE_CONTROL_EXPORT" \
  --output "$STARVLA_BENCH2DRIVE_SCORE_ARTIFACT"
python3 -m starVLA.eval.official_benchmark_gates \
  --bench2drive-score "$STARVLA_BENCH2DRIVE_SCORE_ARTIFACT" \
  --output "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_benchmark_gates.json"
```

Expected: Bench2Drive row moves from metric-pending to official-comparable.

- [ ] **Step 4: Build the horizontal readiness matrix**

```bash
python3 -m starVLA.tools.audit_dwc_sota_readiness \
  --trainability-artifact "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/trainability/all_ready_real_dwc.json" \
  --leaderboard-artifact "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/leaderboard/all.json" \
  --official-gates-artifact "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_benchmark_gates.json" \
  --dwc-audit-artifact "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/audits/dwc_gate_inputs.json" \
  --official-blockers-artifact "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_blockers.json" \
  --required-trainability-scope real_or_private_scratch \
  --output-json "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/sota_readiness/all_readiness.json" \
  --output-md "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/sota_readiness/all_readiness.md"
```

Expected: trainability, official comparability, and SOTA-claim readiness are separate columns.

- [ ] **Step 5: Commit eval gate changes after review**

```bash
git add starVLA/eval starVLA/tools/audit_dwc_sota_readiness.py starVLA/tools/unified_leaderboard.py tests/eval tests/tools
git commit -m "feat: normalize starvla drive horizontal evaluation gates"
```

### Task 5: Turn Compatibility Rows Into Faithful Reproductions

**Files:**
- Modify: `docs/reproductions/`
- Modify: `docs/upstream_reproduction_readiness.md`
- Modify: `docs/upstream_reproduction_readiness.json`
- Modify: `starVLA/tools/audit_upstream_reproduction_readiness.py`
- Test: `tests/tools/test_audit_upstream_reproduction_readiness.py`

- [ ] **Step 1: Select the first faithful reproduction candidates**

Prioritize only rows with executable upstream training/eval code:

```text
NAVSIM PDM/TransFuser-style baselines
UniDriveVLA
DrivePI
GenieDrive
Senna
SimLingo
DriveJEPA
OpenDriveVLA
DiffusionLTF/WAM planner family
```

Expected: source-only/stub repos are not promoted.

- [ ] **Step 2: Fill reproduction dossiers**

For each promoted algorithm, create or update:

```text
docs/reproductions/<framework>.md
```

Required fields:

```text
upstream commit
license status
dataset split
checkpoint/config mapping
StarVLA config path
training command
official metric command
expected artifact path
claim boundary
```

Expected: every faithful claim has a dossier and no private path.

- [ ] **Step 3: Run reproduction readiness audit**

```bash
python3 -m starVLA.tools.audit_upstream_reproduction_readiness \
  --output-json docs/upstream_reproduction_readiness.json \
  --output-md docs/upstream_reproduction_readiness.md
```

Expected: faithful candidates are marked by artifact readiness, not by clone presence.

- [ ] **Step 4: Commit reproduction dossiers after review**

```bash
git add docs/reproductions docs/upstream_reproduction_readiness.*
git commit -m "docs: add faithful reproduction dossiers for key driving vla methods"
```

### Task 6: Final Review Gate

**Files:**
- Modify: `docs/starvla_drive_review_packet.md`
- Modify: `docs/starvla_drive_review_brief.md`
- Modify: `docs/starvla_drive_review_handoff.md`
- Modify: `docs/starvla_drive_review_artifact_index.md`
- Modify: `docs/starvla_drive_review_artifact_index.json`
- Test: `tests/docs/test_full_trainability_review_plan.py`
- Test: `tests/tools/test_export_review_plan.py`

- [ ] **Step 1: Regenerate review artifacts**

```bash
python3 -m starVLA.tools.export_review_plan --format markdown --output docs/starvla_drive_review_packet.md
python3 -m starVLA.tools.export_review_brief --output docs/starvla_drive_review_brief.md
python3 -m starVLA.tools.export_review_handoff --output docs/starvla_drive_review_handoff.md
python3 -m starVLA.tools.export_review_artifact_index \
  --output-json docs/starvla_drive_review_artifact_index.json \
  --output-md docs/starvla_drive_review_artifact_index.md
```

Expected: docs show the same counts and blockers as `docs/starvla_drive_current_review_state.md`.

- [ ] **Step 2: Run full local verification**

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest discover tests
python3 -m compileall -q starVLA tests
python3 -m starVLA.tools.validate_review_plan --require-lock
```

Expected: all pass.

- [ ] **Step 3: Run scoped lint**

```bash
python3 -m ruff check \
  starVLA/canonical \
  starVLA/adapters \
  starVLA/eval \
  starVLA/tools \
  starVLA/model/framework/reproductions \
  tests/docs \
  tests/tools \
  tests/model
```

Expected: scoped files pass. Full-repo ruff may remain blocked by legacy robot/GR00T training files unless a separate cleanup task is approved.

- [ ] **Step 4: Produce final review summary**

Final review summary must include:

```text
dataset gates: ready, metric-pending, blocked
algorithm rows: compatibility-trainable, faithful-candidate, source-only
official metrics: NAVSIM, Waymo RFS, Bench2Drive CARLA
remaining blockers
commands run
```

Expected: reviewer can approve execution without reading chat history.

- [ ] **Step 5: Commit final review packet after approval**

```bash
git add docs tests starVLA
git commit -m "docs: finalize starvla drive full trainability review plan"
```
