# StarVLA Native Autonomous Driving Framework

StarVLA is being upgraded into a reproducible autonomous-driving VLA/WMA
framework. Autonomous driving should be native to the repository, not hidden
behind `domains/`, `starVLA/driving/`, or another wrapper package.

## Design Goal

The project should support open-source reproduction across multiple autonomous
driving algorithms and datasets without binding the core framework to any
single raw dataset API or private storage layout.

The intended data flow is:

```text
py123d / NAVSIM / Waymo E2E / nuScenes / Bench2Drive
    -> dataset adapters
    -> CanonicalDrivingWindow + manifest
    -> StarVLA manifest dataloader and transforms
    -> StarVLA VLA/WMA frameworks
    -> NAVSIM, Waymo, nuScenes, or closed-loop evaluators
```

## Native Folder Layout

Use the existing StarVLA package structure directly:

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
      WM4A/
      reproductions/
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
  nuScenes/
  WaymoE2E/
  Bench2Drive/
```

The first vertical slice now lives in the native paths above: canonical records,
the py123d adapter, manifest dataloader helpers, and a small nuScenes fixture.

## Canonical Contract

The canonical in-memory record is `CanonicalDrivingWindow`, defined in:

```text
starVLA/canonical/schema.py
```

It represents one training/evaluation window with:

- identity: dataset, split, scene id, sample id, timestamp
- sensors: one or more camera frames with optional calibration
- ego state: pose, velocity, acceleration, yaw rate, and optional history
- action target: ego-frame future trajectory with values and validity mask
- optional context: map, agents, navigation text, world-model targets, metadata

The serializable dataset index is `ManifestRecord`, defined in:

```text
starVLA/canonical/manifest.py
```

Manifest records point to artifacts instead of embedding large arrays. This
keeps public examples lightweight and prevents private DWC paths from leaking
into committed defaults.

## Manifest Dataset

The manifest-backed training entrypoint should live in:

```text
starVLA/dataloader/manifest_dataset.py
```

It reads `ManifestRecord.window_path`, hydrates a `CanonicalDrivingWindow`, and
returns the current StarVLA sample shape:

```text
image: list[PIL.Image.Image]
lang: str
action: np.ndarray[T, D]
action_mask: np.ndarray[T]
state: np.ndarray[1, 3] when include_state=True
```

The existing dataloader builder should enter this path with:

```text
dataset_py=manifest_dataset
cfg.datasets.vla_data.manifest_path=...
cfg.datasets.vla_data.window_root=...
```

## py123d Boundary

`py123d` is an upstream adapter. Core training and model code should not depend
on py123d directly.

The first adapter surface should live in:

```text
starVLA/adapters/py123d_adapter.py
```

It supports two surfaces:

- `write_manifest_from_py123d_jsonl(...)` converts py123d-style exported rows
  into `ManifestRecord` entries.
- `write_manifest_from_py123d_scenes(...)` converts py123d `SceneAPI`-like
  objects into window JSON files, image files, and a StarVLA manifest.

Community users can run with small JSONL/window fixtures while DWC users can
feed the same adapter from a local py123d reader.

## Local DWC Usage

DWC paths are allowed for development, but not in committed default configs.
Use one of these mechanisms:

- environment variables
- ignored local YAML files
- CLI overrides
- local runbooks outside committed public examples

Committed examples should use placeholders such as:

```text
${STARVLA_DATA_ROOT}
```

or small public fixtures.

The private real-data validation flow is tracked in:

```text
docs/dwc_ppu_validation.md
```

That runbook keeps DWC/PPU as a real integration gate while preserving
community-safe defaults.

Algorithm coverage and reproduction status are tracked in:

```text
docs/starvla_drive_review_plan.md
docs/starvla_drive_review_packet.md
docs/starvla_drive_review_decisions.md
starVLA/dataset_plan.py
starVLA/reproduction_plan.py
starVLA/roadmap_plan.py
starVLA/traceability_plan.py
docs/reproduction_matrix.md
```

`docs/starvla_drive_review_plan.md` is the review-facing source for dataset
trainability gates, DWC/PPU validation order, algorithm scope, and the final
done definition. `starVLA/dataset_plan.py` is the machine-checkable dataset
trainability matrix, and `starVLA/reproduction_plan.py` is the
machine-checkable subset for currently registered smoke/compatibility framework
entries. `starVLA/roadmap_plan.py` is the machine-checkable phase and gate
plan. `starVLA/traceability_plan.py` maps the user-level requirements to
coverage, acceptance evidence, current status, and next evidence.

Export the full review packet with:

```bash
python3 -m starVLA.tools.export_review_plan --format markdown
python3 -m starVLA.tools.validate_review_plan
```

Build the one-command local review evidence bundle with:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.build_review_evidence_bundle \
  --output-dir outputs/review_evidence
```

The bundle writes trainability, leaderboard, official benchmark gates, official
blockers, remediation plan, SOTA readiness, algorithm promotion plan,
traceability, and implementation ledger artifacts.

Export the dataset matrix for review with:

```bash
python3 -m starVLA.tools.export_dataset_matrix --format markdown
```

Smoke framework entries are not SOTA reproduction claims. Export the
structured plan for review with:

```bash
python3 -m starVLA.tools.export_reproduction_matrix --format markdown
```

After DWC trainability and official benchmark artifacts exist, export the
cross-dataset SOTA readiness matrix with:

```bash
python3 -m starVLA.eval.waymo_rfs_artifact "${WAYMO_RFS_RAW_JSON}" \
  --split "${WAYMO_E2E_SPLIT:-unknown}" \
  --claim-scope official \
  --output "${WAYMO_RFS_ARTIFACT}"

python3 -m starVLA.tools.audit_official_blockers \
  --navsim-metrics "${NAVSIM_METRICS_ARTIFACT}" \
  --waymo-rfs "${WAYMO_RFS_ARTIFACT}" \
  --waymo-submission "${WAYMO_SUBMISSION_ARTIFACT}" \
  --bench2drive-score "${BENCH2DRIVE_SCORE_ARTIFACT}" \
  --bench2drive-control-export "${BENCH2DRIVE_CONTROL_EXPORT}" \
  --output-json "${STARVLA_OFFICIAL_BLOCKERS_JSON}" \
  --output-md "${STARVLA_OFFICIAL_BLOCKERS_MD}"

python3 -m starVLA.tools.export_official_remediation_plan \
  --official-blockers "${STARVLA_OFFICIAL_BLOCKERS_JSON}" \
  --output-json "${STARVLA_OFFICIAL_REMEDIATION_JSON}" \
  --output-md "${STARVLA_OFFICIAL_REMEDIATION_MD}"

python3 -m starVLA.tools.audit_dwc_sota_readiness \
  --trainability-artifact "${STARVLA_TRAINABILITY_ARTIFACT}" \
  --leaderboard-artifact "${STARVLA_LEADERBOARD_ARTIFACT}" \
  --official-gates-artifact "${STARVLA_OFFICIAL_GATES_ARTIFACT}" \
  --dwc-audit-artifact "${STARVLA_DWC_AUDIT_ARTIFACT}" \
  --official-blockers-artifact "${STARVLA_OFFICIAL_BLOCKERS_JSON}" \
  --output-json "${STARVLA_DWC_SOTA_READINESS_JSON}" \
  --output-md "${STARVLA_DWC_SOTA_READINESS_MD}"

python3 -m starVLA.tools.export_algorithm_promotion_plan \
  --sota-readiness "${STARVLA_DWC_SOTA_READINESS_JSON}" \
  --official-remediation "${STARVLA_OFFICIAL_REMEDIATION_JSON}" \
  --output-json "${STARVLA_ALGORITHM_PROMOTION_JSON}" \
  --output-md "${STARVLA_ALGORITHM_PROMOTION_MD}"
```

This matrix keeps real trainability, official metric comparability, and
faithful SOTA-claim readiness separate. Dataset rows also expose
`dataset_trainability_status`, so P2 base smokes such as nuPlan or PandaSet can
be compared without pretending they are first-class SOTA reproduction rows. The
official-blocker preflight records external prerequisites such as Waymo E2ED
proto/RFS readiness, Bench2Drive CARLA closed-loop runtime, score artifacts,
validated control exports, and strict AV2/KITTI-360 raw dataset roots. The
remediation plan converts each blocker into ordered
commands, expected artifacts, and done checks for review. The algorithm
promotion plan binds those rows back to every reproduction framework so review
can decide which entries stay smoke/compatibility and which are eligible for
official reproduction work.

The data contract and adapter boundary are documented in:

```text
docs/canonical_contract.md
docs/dataset_adapters.md
```

Dataset bridges that already emit JSONL mapping records should enter through:

```bash
python3 -m starVLA.tools.build_manifest_from_records \
  --dataset navsim \
  --input-jsonl "${STARVLA_RECORDS_JSONL}" \
  --output-dir "${STARVLA_OUTPUT_DIR}" \
  --action-horizon 16 \
  --overwrite
```

The same command supports `navsim`, `nuscenes`, `waymo_e2e`, and
`bench2drive` records and writes trainable canonical windows plus
`manifest.jsonl`.

## Verification

After the native-path migration, the minimum smoke checks should be:

```bash
python3 -m unittest \
  tests.canonical.test_schema \
  tests.adapters.test_py123d_adapter \
  tests.adapters.test_record_adapters \
  tests.dataloader.test_manifest_dataset

python3 -m compileall -q \
  starVLA/canonical \
  starVLA/adapters \
  starVLA/dataloader \
  starVLA/model \
  tests

ruff check AGENTS.md docs starVLA tests
```

The native slice must keep passing local smoke tests before adding more datasets
or algorithms.

## Near-Term Milestones

1. Keep the native canonical and manifest dataloader slice green.
2. Add dataset-native public fixtures under `examples/NAVSIM/`,
   `examples/nuScenes/`, `examples/WaymoE2E/`, and `examples/Bench2Drive/`.
3. Make `starVLA.dataloader.build_dataloader` train from
   `dataset_py=manifest_dataset`.
4. Add NAVSIM/OpenScene adapter, fixture metric smoke, official devkit script
   bridge, and StarVLA NAVSIM agent adapter.
5. Add Qwen OFT/PI trajectory baselines and a Cosmos/Wan WMA baseline.
