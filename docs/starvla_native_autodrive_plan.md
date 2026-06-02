# StarVLA Native Autonomous Driving Reproduction Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade StarVLA itself into a trainable, open-source autonomous-driving VLA/WMA reproduction framework that supports public datasets, canonical trajectory-action training, key VLA/WMA algorithms, and benchmark evaluation.

**Architecture:** Autonomous driving is native to StarVLA. There must be no `domains/`, `starVLA/driving/`, or similar wrapper package; canonical records, adapters, dataloaders, model modules, framework implementations, eval code, tools, and examples live in the existing repo structure. Raw dataset APIs feed a stable `CanonicalDrivingWindow + manifest` contract, and all training/eval/model code depends on that contract.

**Tech Stack:** Python, NumPy, PIL, PyTorch DataLoader, existing StarVLA framework registry, existing StarVLA VLM4A/WM4A modules, py123d as optional upstream adapter, NAVSIM/Waymo/Bench2Drive eval integrations.

---

## Review Summary

Default decisions for implementation unless review changes them:

- Use `docs/starvla_drive_review_plan.md` as the review-facing master plan.
  This implementation plan tracks concrete patch sequencing; the review plan
  tracks the broader dataset trainability matrix, algorithm scope, DWC/PPU gate
  order, and final done definition.
- Keep `CanonicalDrivingWindow` as the explicit class name, even though the package path is native.
- Use dataset-native example folders: `examples/NAVSIM/`, `examples/nuScenes/`, `examples/WaymoE2E/`, and `examples/Bench2Drive/`.
- Use `dataset_py=manifest_dataset` as the public training entrypoint after M0.
- Use QwenOFT as the first real framework trainability proof because it is the simplest direct trajectory baseline; QwenPI follows immediately after.
- Use NAVSIM PDMS/EPDMS as the first formal public metric gate. Waymo and Bench2Drive start as manifest/export/fixture smokes until larger data and benchmark dependencies are validated.
- Treat DiffusionLTF, UniDriveVLA, LaST-VLA, DriveWorld-VLA, CoWorld-VLA, and VLAWorld as reproduction/compatibility targets, not SOTA claims, until each has benchmark evidence.

## Current State Audit

- Current branch: `starVLA_dev`.
- PR-0 migration moved the temporary slice out of `starVLA/driving/` into native package paths.
- The native slice contains canonical schema, manifest IO, coordinates, metrics, py123d adapter, manifest dataset helpers, fixtures, and the migrated tests.
- `starVLA/dataloader/__init__.py` must expose `dataset_py=manifest_dataset` as the native entry.
- Existing reusable anchors:
  - `starVLA/model/framework/base_framework.py` has the unified `framework.name` registry entry.
  - `starVLA/training/train_starvla.py` already calls `build_dataloader` and `build_framework`.
  - `starVLA/model/framework/VLM4A/` and `starVLA/model/framework/WM4A/` already host VLA/WMA framework families.
  - `starVLA/model/modules/action_model/` already has OFT/PI/GR00T/DiT/flow-style action heads to reuse before adding new heads.

## Public Reference Check

Checked on 2026-05-23:

- [py123d PyPI](https://pypi.org/project/py123d/) remains the intended upstream multi-dataset conversion/reading layer.
- [NAVSIM](https://github.com/autonomousvision/navsim) is the P0 public planning benchmark and includes NAVSIM v2 / 2025 challenge material.
- [Waymo 2025 vision-based E2E challenge](https://waymo.com/open/challenges/2025/e2e-driving/) and [Waymo Open Dataset download](https://waymo.com/open/download) define the Waymo E2E target.
- [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) is the P1 closed-loop CARLA benchmark, with Mini/Base/Full data tiers.
- [Open X-AV / DiffusionLTF](https://research.nvidia.com/labs/avg/publication/nguyen.fauth.etal.cvprw2025/) is the diffusion-planner reproduction target.
- [UniDriveVLA](https://github.com/xiaomi-research/unidrivevla) is the direct VLA compatibility target.
- [LaST-VLA](https://github.com/luo-yc17/LaST-VLA) is the latent spatio-temporal reasoning target.
- [DriveWorld-VLA](https://arxiv.org/abs/2602.06521), [CoWorld-VLA](https://arxiv.org/abs/2605.10426), and [VLAWorld](https://vlaworld.github.io/) are WMA/VLA world-model targets.
- [OpenDriveVLA](https://drivevla.github.io/) and [AutoVLA](https://github.com/ucla-mobility/AutoVLA) are secondary VLA baselines to keep compatible with the contract.

## Final Folder Layout

```text
starVLA/
  canonical/
    __init__.py
    schema.py
    manifest.py
    validators.py
    coordinates.py
    metrics.py
  adapters/
    __init__.py
    py123d_adapter.py
    navsim_adapter.py
    waymo_e2e_adapter.py
    nuscenes_adapter.py
    bench2drive_adapter.py
  dataloader/
    __init__.py
    manifest_dataset.py
    manifest_collate.py
    manifest_transforms.py
    manifest_stats.py
    gr00t_lerobot/
    qwenvl_llavajson/
  model/
    modules/
      scene_encoder.py
      camera_tokenizer.py
      map_tokenizer.py
      agent_tokenizer.py
      route_tokenizer.py
      trajectory_head.py
      diffusion_trajectory_head.py
    framework/
      VLM4A/
        QwenOFT.py
        QwenPI.py
        QwenGR00T.py
      WM4A/
        CosmoPredict2OFT.py
        WanOFT.py
      reproductions/
        baseline_planners.py
        diffusion_ltf.py
        unidrive_vla.py
        last_vla.py
        driveworld_vla.py
        coworld_vla.py
  eval/
    __init__.py
    metrics.py
    navsim_eval.py
    waymo_e2e_export.py
    nuscenes_open_loop.py
    bench2drive_eval.py
  tools/
    build_manifest_from_records.py
    build_nuscenes_manifest.py
    export_reproduction_matrix.py
    install_navsim_agent_config.py
    validate_manifest.py
    visualize_window.py

deployment/
  request.py
  trajectory_to_control.py

examples/
  NAVSIM/
    README.md
    fixtures/
    train_files/
    eval_files/
  nuScenes/
    README.md
    fixtures/
    train_files/
  WaymoE2E/
    README.md
    fixtures/
    train_files/
    eval_files/
  Bench2Drive/
    README.md
    fixtures/
    train_files/
    eval_files/
```

## Dataset Contract

Use `CanonicalDrivingWindow` for explicit semantics even though the package path is native. Required fields:

- identity: `dataset`, `split`, `scene_id`, `sample_id`, `timestamp_ns`
- sensors: multi-camera image paths or images, camera names, intrinsics, extrinsics, time offsets
- ego: current pose, velocity, acceleration, yaw rate, optional pose history
- route/map: command, route polyline, lanes, centerlines, traffic lights, speed limits
- agents: tracked boxes, velocities, classes, future labels when available
- language: navigation text, command, prompt, reasoning text, VQA metadata when available
- action target: ego-frame future trajectory, default `[T, 6] = x, y, yaw, velocity, acceleration, valid`
- validity: per-step action mask and field-availability flags
- world targets: optional future BEV, occupancy, agent futures, latent world tokens, video/world-model supervision

Default target is ego-frame future trajectory. Steering/throttle/brake are not the shared contract; add control-space heads/adapters later.

## Dataset Matrix

| Priority | Dataset | Adapter | Train Contract | Eval |
| --- | --- | --- | --- | --- |
| P0 | NAVSIM/OpenScene | `starVLA/adapters/navsim_adapter.py` | Manifest windows with cameras, route, ego, future trajectory | NAVSIM PDMS/EPDMS |
| P0 | nuScenes mini via py123d | `py123d_adapter.py` plus `nuscenes_adapter.py` helpers | Camera/map/trajectory smoke | nuScenes open-loop smoke |
| P0 | Waymo E2E mini fixture | `waymo_e2e_adapter.py` | Camera/history/trajectory manifest | Waymo export smoke |
| P1 | Waymo E2E / WOD-E2E full | `waymo_e2e_adapter.py` | Large-scale manifest shards | Waymo RFS/challenge export |
| P1 | Bench2Drive | `bench2drive_adapter.py` | CARLA route windows and commands | Closed-loop driving score |
| P2 | Argoverse 2 via py123d | `py123d_adapter.py` | Diversity/pretraining manifest | open-loop smoke |
| P2 | nuPlan via py123d | `py123d_adapter.py` | route/map-heavy planning manifest | open-loop smoke |
| P2 | KITTI-360 via py123d | `py123d_adapter.py` | perception/world-model pretraining | smoke only |
| P2 | PandaSet via py123d | `py123d_adapter.py` | perception/world-model pretraining | smoke only |

## Algorithm Matrix

| Stage | Algorithm Family | Implementation Target | Purpose |
| --- | --- | --- | --- |
| Baseline | PDM-style / TransFuser-style | `baseline_planners.py` plus NAVSIM eval | Prove data/eval correctness |
| VLA direct | Qwen/Gemma/CosmosReason + trajectory head | existing `VLM4A/` + `scene_encoder.py` | First trainable VLA baseline |
| Diffusion planner | DiffusionLTF / Open X-AV style | `diffusion_ltf.py`, `diffusion_trajectory_head.py` | Waymo/NAVSIM trajectory diffusion |
| VLA compat | UniDriveVLA / OpenDriveVLA | `unidrive_vla.py` and adapter configs | Reproduce released VLA behavior |
| Latent reasoning | LaST-VLA | `last_vla.py` | Latent spatio-temporal CoT |
| WMA | DriveWorld-VLA / CoWorld-VLA / VLAWorld | `driveworld_vla.py`, `coworld_vla.py`, WM4A reuse | World-token/action-conditioned planning |
| Reasoning VLA | Alpamayo-style | contract/config only first | Explainable long-tail planning interface |

## Requirement Traceability

| User Requirement | Plan Coverage | Evidence Required Before Claiming Done |
| --- | --- | --- |
| Native StarVLA, no extra wrapper layer | M0 | legacy wrapper import/path strings return no hits in runtime code, tests, examples, or public docs |
| Keep framework simple and open-source | M0, M1, M8 | public fixtures, no committed DWC/CPFS/NFS paths, no hidden py123d dependency in training imports |
| 打通所有训练集 | M2, M3 | each P0/P1 adapter builds a manifest, validates it, loads through `build_dataloader`, and has a dataset README command |
| 框架可训练 | M1, M3, M4 | one manifest fixture batch reaches `train_starvla.py`/`build_framework`, returns `action_loss`, and writes compatible dataset statistics |
| 实现当前关键 VLA 算法 | M4, M5 | every listed algorithm family has a registered `framework.name`, config, import/build test, and CPU-safe shape/loss smoke |
| VLA/WMA reproduction framework | M5, M6, M8 | `starVLA/reproduction_plan.py` and the reproduction matrix document faithful-vs-native variants, cited upstream repo/paper, supported dataset, supported metric, smoke command |
| Loss 下降不算最终验证 | M6 | every training baseline has at least one eval/export command; NAVSIM PDMS/EPDMS is the first formal benchmark gate |
| DWC data can be used but not leaked | M2, M2.5, M8 | `docs/dwc_ppu_validation.md`, local overrides, fixed-root probes, and private-path leak checks over committed files before commit |

## Execution Gates

Use these gates to keep the work reviewable. Do not start a later gate until the previous gate's acceptance evidence is present.

### Gate A: Native Path Cleanup

Scope: migrate the current temporary slice into native paths and remove the wrong package shape.

Required evidence:

```bash
python3 -m unittest \
  tests.canonical.test_schema \
  tests.adapters.test_py123d_adapter \
  tests.dataloader.test_manifest_dataset

python3 -m compileall -q starVLA/canonical starVLA/adapters starVLA/dataloader tests

rg -n 'starVLA[.]driv''ing|examples/Driv''ing|domains/driv''ing' \
  AGENTS.md docs/starvla_drive.md starVLA tests examples
```

Expected: tests pass; compile succeeds; `rg` has no hits.

### Gate B: Public Dataset Intake

Scope: P0/P1 dataset adapters and public fixtures.

Required evidence:

```bash
python3 -m unittest \
  tests.adapters.test_py123d_adapter \
  tests.adapters.test_record_adapters \
  tests.tools.test_build_manifest_from_records \
  tests.tools.test_validate_manifest

python3 -m starVLA.tools.validate_manifest \
  examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl \
  examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl \
  examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl \
  examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl
```

Expected: every fixture validates and reports action horizon/dim, camera names, target-mask coverage, and no private paths.

### Gate F: Real DWC/PPU Probe

Scope: prove the public canonical/manifest slice also works against the private
DWC environment and real accelerator entrypoint without committing private
paths.

Required evidence:

```bash
ssh "$STARVLA_PPU_HOST" 'set -e
test -d "$DWC_DATA_ROOT"
test -d "$DWC_NUSCENES_ROOT"
"$PY123D_PYTHON" - <<'"'"'PY'"'"'
import importlib

py123d = importlib.import_module("py123d")
print("py123d", getattr(py123d, "__version__", "unknown"))
PY
"$STARVLA_PYTHON" - <<'"'"'PY'"'"'
import torch

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
PY'
```

Expected: py123d imports, Torch sees CUDA devices, and generated manifests stay
in scratch space. py123d conversion and StarVLA/Torch runtime may use different Python
interpreters. If `nvidia-smi` is unavailable in the shell, use the Torch CUDA
probe and document the scheduler/PPU entrypoint separately.

### Gate C: Trainability

Scope: existing `train_starvla.py` can train from manifest datasets.

Required evidence:

```bash
python3 -m unittest tests.training.test_manifest_train_smoke

python3 -m unittest tests.model.test_algorithm_registry
```

Expected: one batch reaches a registered framework and produces `action_loss`; dataset statistics are saved in the existing StarVLA-compatible shape.

### Gate D: Algorithm Coverage

Scope: baseline, direct VLA, diffusion planner, compatibility wrappers, latent reasoning, and WMA.

Required evidence:

```bash
python3 -m unittest \
  tests.model.test_scene_encoder \
  tests.model.test_trajectory_heads \
  tests.model.test_algorithm_registry
```

Expected: every algorithm family in the algorithm matrix has a registered `framework.name`, a public config, and a CPU-safe import/build/shape or loss test.

### Gate E: Evaluation And Reproduction Claims

Scope: benchmark exports and metric smokes.

Required evidence:

```bash
python3 -m unittest \
  tests.eval.test_metrics \
  tests.eval.test_navsim_eval \
  tests.eval.test_navsim_official_eval \
  tests.eval.test_waymo_e2e_export \
  tests.eval.test_nuscenes_open_loop \
  tests.eval.test_bench2drive_eval
```

Expected: NAVSIM fixture eval produces a metrics artifact; the official NAVSIM
bridge builds and can invoke the devkit script lazily; Waymo exports prediction
files; Bench2Drive bridge validates action schema; docs state which metrics are
smoke-only versus reproduction claims.

## Implementation Order

1. M0 native-path migration.
2. M1 canonical/dataloader hardening.
3. M2 P0 adapters in this order: py123d/nuScenes mini, NAVSIM, Waymo mini, Bench2Drive fixture.
4. M2.5 DWC/PPU real-data probe with fixed-root, tiny-sample validation.
5. M3 trainability gate with one minimal registered framework.
6. M4 model module primitives.
7. M5 algorithms in this order: PDM/TransFuser-style baseline, QwenOFT/QwenPI direct VLA, DiffusionLTF-style planner, UniDriveVLA compat, LaST-VLA compat, DriveWorld/CoWorld WMA.
8. M6 evaluation harness.
9. M7 deployment contract.
10. M8 documentation and open-source hygiene.

## Scope Boundaries

- First implementation pass proves trainability and reproducibility with fixtures and small manifests; it should not claim full SOTA reproduction.
- Full Waymo/Bench2Drive large-scale runs are integration targets after the manifest/train/eval gates pass.
- py123d remains optional. Public training code must run without importing py123d.
- DWC paths are acceptable only in ignored local overrides or private runbooks, never committed defaults.
- Robot VLA folders are preserved unless a shared interface must be exposed cleanly.

## PR Slicing

Use small reviewable PRs. Do not combine dataset adapters, model algorithms, and evaluator changes in one patch unless a later task explicitly depends on a previous one already merged.

| PR | Scope | Primary Files | Required Gate |
| --- | --- | --- | --- |
| PR-0 | Native path migration and docs cleanup | `starVLA/canonical/`, `starVLA/adapters/py123d_adapter.py`, `starVLA/dataloader/manifest_*`, tests, docs | Gate A |
| PR-1 | Canonical contract hardening and manifest dataloader | `starVLA/canonical/*`, `starVLA/dataloader/manifest_*`, `examples/nuScenes/fixtures/` | Gate A plus M1 tests |
| PR-2 | Dataset intake fixtures and validators | `starVLA/adapters/{navsim,waymo_e2e,nuscenes,bench2drive}_adapter.py`, `starVLA/tools/*`, `examples/{NAVSIM,WaymoE2E,Bench2Drive}/` | Gate B |
| PR-2b | DWC/PPU real-data validation runbook | `docs/dwc_ppu_validation.md`, local ignored overrides only | Gate F |
| PR-3 | Trainability smoke | `starVLA/dataloader/__init__.py`, `starVLA/training/train_starvla.py` if needed, smoke configs, `tests/training/` | Gate C |
| PR-4 | Scene encoder and trajectory heads | `starVLA/model/modules/*tokenizer.py`, `scene_encoder.py`, `trajectory_head.py`, `diffusion_trajectory_head.py`, `tests/model/` | Gate D partial |
| PR-5 | Baseline and direct VLA frameworks | `starVLA/model/framework/VLM4A/`, `starVLA/model/framework/reproductions/baseline_planners.py`, configs | Gate D for baseline and direct VLA |
| PR-6 | Diffusion, UniDriveVLA, LaST-VLA, WMA compatibility | `starVLA/model/framework/reproductions/*`, `starVLA/model/framework/WM4A/`, configs | Gate D full |
| PR-7 | Evaluation harness | `starVLA/eval/*`, dataset eval configs, metric tests | Gate E |
| PR-8 | Deployment contract and final docs | `deployment/request.py`, `deployment/trajectory_to_control.py`, `README.md`, `docs/*` | Gate E plus hygiene checks |

## Risk Register

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Temporary `starVLA/driving/` imports survive migration | Native architecture remains polluted | Gate A `rg` check must run over docs, runtime code, tests, and examples |
| py123d API differs from fake-scene adapter assumptions | Real DWC/open-dataset export breaks | Keep py123d optional, support JSONL row export, add scene-object smoke and document exact py123d bridge assumptions |
| Dataset fixtures are too synthetic to prove training contract | False confidence in trainability | Each fixture must include at least camera, ego, route/command, target, mask, and manifest validation summary |
| Existing Qwen/OFT/PI frameworks require heavyweight checkpoints | CPU smoke becomes blocked | Add lightweight registered train-smoke framework first, then separate import/build tests for real Qwen/OFT/PI configs |
| Algorithm wrappers overclaim faithful reproduction | Misleading open-source claims | Docs must separate faithful reproduction, compatibility wrapper, and StarVLA-native variant with benchmark evidence |
| NAVSIM/Waymo/Bench2Drive metric APIs drift | Eval harness breaks | Keep official dependency imports lazy and provide fixture export tests that do not require full installed benchmarks |
| DWC/CPFS/private paths leak into examples | Project is not community-safe | Add private-path leak check over YAML, manifests, docs, and generated examples before every commit |
| Model modules become dataset-specific | Future dataset support becomes fragile | Model tests may only consume canonical/manifest batch tensors, never NAVSIM/py123d/Waymo objects |

## Rollback Strategy

- PR-0 should be mostly file moves plus import rewrites. If it fails, revert only the migration patch and keep the temporary slice untouched until the import map is corrected.
- For each dataset adapter PR, keep public fixtures and tests independent. A failed adapter should not block other dataset adapters from merging.
- For each algorithm PR, keep the registered `framework.name` behind config-only usage. If a wrapper is unstable, remove its config/export from the reproduction matrix rather than weakening canonical interfaces.
- For eval integrations, keep official benchmark dependencies optional and lazy. If an official package is unavailable, fixture export tests must still pass.

## Milestones

### M0: Native-Path Migration And Cleanup

**Files:**
- Move: `starVLA/driving/canonical/*` -> `starVLA/canonical/*`
- Move: `starVLA/driving/adapters/*` -> `starVLA/adapters/*`
- Move: `starVLA/driving/data/dataset.py` -> `starVLA/dataloader/manifest_dataset.py`
- Move: `starVLA/driving/data/collate.py` -> `starVLA/dataloader/manifest_collate.py`
- Move: `starVLA/driving/data/transforms.py` -> `starVLA/dataloader/manifest_transforms.py`
- Move: `starVLA/driving/data/stats.py` -> `starVLA/dataloader/manifest_stats.py`
- Rename tests into `tests/canonical/`, `tests/adapters/`, `tests/dataloader/`
- Remove the legacy native-driving wrapper folders under `starVLA/`, `tests/`, and `examples/`.
- Modify: `starVLA/dataloader/__init__.py`

- [x] Move files and update imports from the legacy wrapper package to native paths.
- [x] Change dataloader key from legacy `driving_manifest_dataset` to `manifest_dataset`.
- [x] Split the current 12 tests into native test packages.
- [x] Move public fixture into dataset-native folders, starting with `examples/nuScenes/fixtures/manifest_smoke/`.
- [x] Run `python3 -m unittest tests.canonical.test_schema tests.adapters.test_py123d_adapter tests.dataloader.test_manifest_dataset`.
- [x] Run `python3 -m compileall -q starVLA/canonical starVLA/adapters starVLA/dataloader tests`.

**Acceptance:** no runtime imports reference the legacy wrapper package or example folder; the migrated smoke tests still pass.

### M1: Canonical Contract And Manifest Dataset

**Files:**
- Create/modify: `starVLA/canonical/schema.py`
- Create/modify: `starVLA/canonical/manifest.py`
- Create/modify: `starVLA/canonical/coordinates.py`
- Create/modify: `starVLA/canonical/metrics.py`
- Create/modify: `starVLA/dataloader/manifest_dataset.py`
- Create/modify: `starVLA/dataloader/manifest_collate.py`
- Create/modify: `starVLA/dataloader/manifest_transforms.py`
- Create/modify: `starVLA/dataloader/manifest_stats.py`

- [x] Add tests for required fields, read-only arrays, duplicate camera rejection, target/mask shape checks.
- [x] Add tests for world/ego coordinate round trip and yaw normalization.
- [x] Add tests for window JSON round trip and manifest JSONL round trip.
- [x] Add tests for fixture loading into StarVLA sample shape: `image`, `lang`, `action`, `action_mask`, optional `state`.
- [x] Add action statistics save/load behavior compatible with existing training stats.
- [x] Update `starVLA/dataloader/__init__.py` to support `dataset_py=manifest_dataset`.

**Acceptance:** a fixture manifest can produce one StarVLA-compatible batch through the existing `build_dataloader` entrypoint.

### M2: Dataset Adapters

**Files:**
- Create/modify: `starVLA/adapters/py123d_adapter.py`
- Create: `starVLA/adapters/navsim_adapter.py`
- Create: `starVLA/adapters/waymo_e2e_adapter.py`
- Create: `starVLA/adapters/nuscenes_adapter.py`
- Create: `starVLA/adapters/bench2drive_adapter.py`
- Create: `starVLA/tools/validate_manifest.py`
- Create: `starVLA/tools/visualize_window.py`
- Create: `starVLA/tools/build_manifest_from_records.py`
- Create dataset examples under `examples/NAVSIM/`, `examples/nuScenes/`, `examples/WaymoE2E/`, `examples/Bench2Drive/`

- [x] Keep py123d optional: do not import it at module import time.
- [x] Add fake-scene tests for py123d scene export.
- [x] Add NAVSIM fixture adapter test using a minimal synthetic OpenScene-like record.
- [x] Add Waymo E2E fixture adapter test for camera/history/future trajectory conversion.
- [x] Add Bench2Drive fixture adapter test for route command and CARLA measurement conversion.
- [x] Add manifest validator summaries: missing images, empty targets, bad masks, private path leak, unsupported schema.
- [x] Add visualizer smoke that renders camera plus trajectory overlay for one fixture.
- [x] Add a unified JSONL records builder for NAVSIM, nuScenes, Waymo E2E, and Bench2Drive.

**Acceptance:** every P0/P1 dataset has a public fixture, a manifest builder, a validator run, and a documented command.

### M2.5: DWC/PPU Real-Data Gate

**Files:**
- Create: `docs/dwc_ppu_validation.md`

- [x] Document environment-variable based DWC/PPU probes.
- [x] Confirm a fixed DWC dataset root and nuScenes root can be reached from the configured remote host.
- [ ] Confirm the selected py123d environment imports py123d. The default
  remote Python did not contain py123d during the current preflight; keep
  `PY123D_PYTHON` explicit.
- [x] Confirm Torch sees CUDA devices on the remote environment.
- [x] Add a raw nuScenes tiny manifest builder for DWC-mounted official tables.
- [ ] Validate one tiny generated DWC manifest with `starVLA.tools.validate_manifest`.
- [ ] Run one real DWC manifest batch through a registered framework and finite `action_loss` smoke.
- [ ] Add an optional py123d scene export bridge for py123d-converted Arrow datasets.

**Acceptance:** public defaults remain community-safe, while private DWC/PPU runs have a repeatable real-data verification path.

### M3: Trainability Gate

**Files:**
- Modify: `starVLA/training/train_starvla.py` only if needed for clean manifest dataset integration.
- Create: `starVLA/model/framework/reproductions/driving_trajectory_smoke.py`
- Create: `tests/training/test_manifest_train_smoke.py`
- Create: `examples/NAVSIM/train_files/trajectory_smoke.yaml`
- Create: `examples/nuScenes/train_files/qwen_driving_trajectory_smoke.yaml`
- Create: `examples/WaymoE2E/train_files/diffusion_ltf_smoke.yaml`
- Create: `examples/Bench2Drive/train_files/unidrive_vla_compat_smoke.yaml`

- [x] Add a tiny CPU-safe forward smoke using a stub framework or a lightweight registered model.
- [ ] Add a real framework import/build smoke for `QwenOFT` and `QwenPI` configs without requiring private checkpoints.
- [x] Ensure one manifest batch can enter `model.forward(batch)` with `action_loss` returned.
- [x] Ensure NAVSIM, nuScenes, Waymo E2E, and Bench2Drive public manifest smoke configs each load and return finite `action_loss`.
- [x] Save dataset statistics from the manifest dataset in the same location/shape as existing training.
- [x] Add a no-private-path config policy check for all public YAML files.

**Acceptance:** `starVLA/training/train_starvla.py` can consume `dataset_py=manifest_dataset`; at least one CPU-safe train smoke proves batch-to-loss wiring. `DrivingTrajectorySmoke` is a trainability gate only, not a reproduced algorithm.

### M4: Native Scene Encoder And Trajectory Heads

**Files:**
- Create: `starVLA/model/modules/scene_encoder.py`
- Create: `starVLA/model/modules/camera_tokenizer.py`
- Create: `starVLA/model/modules/map_tokenizer.py`
- Create: `starVLA/model/modules/agent_tokenizer.py`
- Create: `starVLA/model/modules/route_tokenizer.py`
- Create: `starVLA/model/modules/trajectory_head.py`
- Create: `starVLA/model/modules/diffusion_trajectory_head.py`

- [x] Add shape tests for camera token, ego token, route token, agent token, and fused scene context.
- [x] Add trajectory head tests for `[B, T, 6]` outputs and masked loss.
- [x] Add diffusion trajectory head tests for noise schedule, timestep conditioning, and masked denoising loss.
- [x] Keep module APIs simple tensors/dicts; no dataset-specific objects inside model modules.

**Acceptance:** model modules can train on canonical manifest batches with no dataset adapter imports.

### M5: Baselines And Key Algorithms

**Files:**
- Modify/create under `starVLA/model/framework/VLM4A/`
- Modify/create under `starVLA/model/framework/WM4A/`
- Create under `starVLA/model/framework/reproductions/`

- [x] Register PDM-style and TransFuser-style native smoke wrappers.
- [x] Register direct VLA trajectory smoke wrapper with Qwen-compatible `framework.name`.
- [x] Register DiffusionLTF-style smoke wrapper using the native diffusion trajectory head.
- [x] Register UniDriveVLA compatibility skeleton and public smoke config.
- [x] Register LaST-VLA latent-token compatibility skeleton and public smoke config.
- [x] Register DriveWorld/CoWorld/VLAWorld WMA world-token skeletons and public smoke configs.
- [x] Register Alpamayo-style reasoning input/output contract skeleton and public smoke config.
- [x] Add structured reproduction-plan metadata with framework name, dataset, adapter, config, claim level, metric gate, and next evidence.
- [x] Add Markdown/JSON reproduction-matrix export command.
- [ ] Add NAVSIM fixture eval for baseline wrappers in M6 before making eval claims.
- [ ] Add released checkpoint/config conversion notes for UniDriveVLA, LaST-VLA, DriveWorld/CoWorld/VLAWorld, and Alpamayo-style variants.

**Acceptance:** each algorithm family has one registered `framework.name`, one config, one import/build test, and one CPU-safe shape or loss smoke.

### M6: Evaluation Harness

**Files:**
- Create: `starVLA/eval/__init__.py`
- Create: `starVLA/eval/metrics.py`
- Create: `starVLA/eval/navsim_eval.py`
- Create: `starVLA/eval/waymo_e2e_export.py`
- Create: `starVLA/eval/nuscenes_open_loop.py`
- Create: `starVLA/eval/bench2drive_eval.py`
- Create eval configs under dataset examples.

- [x] Add shared ADE/FDE fixture proxy metrics with clear limits.
- [x] Add NAVSIM export/eval adapter and fixture smoke.
- [x] Add lazy official NAVSIM script bridge for the future PDMS/EPDMS gate.
- [x] Add `StarVLANAVSIMAgent` official-agent adapter and public NAVSIM agent config.
- [x] Add NAVSIM devkit agent-config installer so official scripts can use `agent=starvla_navsim_agent`.
- [x] Add Waymo E2E prediction export smoke.
- [x] Add nuScenes open-loop smoke for debug only, with docs warning that it is not the final SOTA metric.
- [x] Add Bench2Drive action-schema fixture validation.
- [x] Add latency measurement helper for deployment-facing runs.
- [ ] Run official NAVSIM PDMS/EPDMS on real NAVSIM devkit/data and record the metrics artifact.
- [ ] Add official Waymo RFS/export packaging.
- [ ] Add Bench2Drive CARLA closed-loop agent bridge.

**Acceptance:** every trained baseline has at least one eval/export command;
loss-only claims are not accepted. Current M6 coverage includes fixture
open-loop/export smokes plus a lazy official NAVSIM script bridge and StarVLA
NAVSIM agent adapter, but not a completed official benchmark score.

### M7: Deployment Contract

**Files:**
- Create: `deployment/request.py`
- Create: `deployment/trajectory_to_control.py`
- Modify: `deployment/model_server/server_policy.py` only after keeping existing behavior intact.

- [x] Define request/response schema for camera set, ego state, route command, and trajectory output.
- [x] Add deterministic trajectory-to-control placeholder with explicit limitations.
- [x] Add tests for schema validation and no private path assumptions.

**Acceptance:** inference output is a trajectory first; controls are derived by an explicit adapter.

### M8: Documentation And Open-Source Hygiene

**Files:**
- Modify: `README.md`
- Modify: `docs/starvla_drive.md`
- Create/modify: `docs/canonical_contract.md`
- Create/modify: `docs/dataset_adapters.md`
- Create/modify: `docs/reproduction_matrix.md`
- Create/modify: dataset example READMEs.

- [x] Document all canonical fields and availability flags.
- [x] Document public dataset setup commands and DWC override policy.
- [x] Document reproduction matrix with exact configs and expected smoke artifacts.
- [x] Add machine-checkable dataset trainability matrix in `starVLA/dataset_plan.py`.
- [x] Make reproduction matrix machine-checkable via `starVLA/reproduction_plan.py`.
- [x] Add machine-checkable phase/gate roadmap in `starVLA/roadmap_plan.py`.
- [x] Add machine-checkable requirement traceability in `starVLA/traceability_plan.py`.
- [x] Add unified review packet export in `starVLA/tools/export_review_plan.py`.
- [x] Add review packet validation command in `starVLA/tools/validate_review_plan.py`.
- [ ] Add private-path leak check to validation.
- [x] Inspect diff before commit for datasets, credentials, large files, and private paths.

**Acceptance:** community users can run fixture-based train/eval smoke without DWC access.

## Review Checklist

Approve this plan only if these statements match the intended direction:

- [ ] StarVLA itself becomes the autonomous-driving framework; no `domains/`, `starVLA/driving/`, or similar wrapper package remains after M0.
- [ ] The internal training/eval contract is `CanonicalDrivingWindow + manifest`, not py123d, NAVSIM, Waymo, Bench2Drive, or DWC-specific APIs.
- [ ] The first public action target is ego-frame future trajectory `[T, 6]`; controls are a later adapter/head, not the shared label source.
- [ ] P0 focuses on NAVSIM/OpenScene, nuScenes mini via py123d, and Waymo mini fixtures; P1 adds full Waymo E2E and Bench2Drive; P2 adds broader py123d datasets.
- [ ] NAVSIM PDMS/EPDMS is the first formal public metric gate; Waymo and Bench2Drive start with export/fixture smokes before full-scale claims.
- [ ] Key algorithm coverage starts from baseline planners, Qwen/Gemma/CosmosReason direct VLA, DiffusionLTF-style planners, UniDriveVLA/OpenDriveVLA compatibility, LaST-VLA latent reasoning, and DriveWorld/CoWorld/VLAWorld WMA.
- [ ] First delivery optimizes for trainable, validated vertical slices rather than full SOTA-scale runs.
- [x] Public configs and docs must run without DWC, while local DWC data can be consumed via ignored overrides.

## Review Override Points

These defaults can be changed during review:

1. Rename `CanonicalDrivingWindow` to `CanonicalWindow`.
2. Use `examples/NuScenes/` instead of `examples/nuScenes/`.
3. Start trainability with QwenPI instead of QwenOFT.
4. Promote Waymo or Bench2Drive from export/smoke to a formal P0 metric gate before NAVSIM.
