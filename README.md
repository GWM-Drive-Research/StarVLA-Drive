<p align="center">
<img src="assets/logo.svg" alt="StarVLA-Drive Logo" width="10%">
</p>

<h1 align="center">StarVLA-Drive: A Lego-like Codebase for Autonomous-Driving VLA/WMA Research</h1>

<p align="center">
An open-source framework for building, adapting, training, evaluating, and
evidence-gating autonomous-driving vision-language-action and world-model-action
systems.
</p>

<p align="center">
<a href="https://github.com/GWM-Drive-Research/StarVLA-Drive"><img src="https://img.shields.io/badge/GitHub-GWM--Drive--Research-blue?style=for-the-badge&logo=github" alt="GitHub repository"></a>
<a href="docs/starvla_drive.md"><img src="https://img.shields.io/badge/Docs-StarVLA--Drive-informational?style=for-the-badge" alt="StarVLA-Drive docs"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License"></a>
</p>

StarVLA-Drive inherits the original StarVLA design philosophy: every major
component is small, pluggable, and directly inspectable. The difference is the
domain contract. Instead of treating autonomous driving as an external wrapper,
StarVLA-Drive makes driving data, trajectory targets, world-model labels,
benchmark exports, and reproduction evidence first-class framework surfaces.

The public repository is not a private GWM training stack. Public examples,
fixtures, tests, and docs must run without hidden datasets, private
checkpoints, or DWC/CPFS storage paths.

## Release Status

StarVLA-Drive is packaged as a public autonomous-driving fork of StarVLA.

- Public fixtures cover NAVSIM/OpenScene, nuScenes, Waymo E2E, Bench2Drive,
  nuPlan, PandaSet, Argoverse 2, and KITTI-360 manifest smoke paths.
- The native driving contract is `CanonicalDrivingWindow + ManifestRecord`.
- Compatibility framework rows are tracked separately from faithful upstream
  reproductions and official benchmark claims.
- DWC/PPU validation is treated as internal evidence unless the artifact is
  explicitly public-safe.

Start review from `docs/starvla_drive_review_brief.md`, then use
`docs/reproduction_matrix.md` for the algorithm x dataset x metric matrix.

## Overview

<details open>
<summary><b>StarVLA core design, specialized for driving</b></summary>

![Overview of the StarVLA framework](assets/starVLA_overview.png)

The original StarVLA stack is kept because its boundaries are useful for
driving research:

- one shared training runtime
- pluggable VLM and WMA backbones
- interchangeable action heads
- dataset-independent dataloaders
- lightweight smoke tests for each module
- explicit deployment and evaluation adapters

StarVLA-Drive maps those same axes onto autonomous driving: cameras and route
context become model inputs, ego-frame future trajectories become the first
public action target, and benchmark-specific SDKs stop at adapter/evaluator
boundaries.

</details>

<details open>
<summary><b>Driving data flow</b></summary>

```text
public raw dataset or public fixture
    -> dataset adapter
    -> CanonicalDrivingWindow JSON/window artifact
    -> ManifestRecord JSONL
    -> manifest dataset, transforms, and collate
    -> StarVLA VLA/WMA framework plugin
    -> benchmark evaluator or deployment export
    -> reviewable evidence artifact
```

Core model code consumes canonical batches. It should not import NAVSIM, Waymo,
nuScenes, Bench2Drive, py123d, DWC, or private dataset APIs directly.

</details>

## Native Layout

```text
starVLA/
  canonical/        # schema, manifest, validators, coordinates, metrics
  adapters/         # NAVSIM, Waymo E2E, nuScenes, Bench2Drive, py123d, etc.
  dataloader/       # manifest dataset, collate, transforms, stats
  model/            # VLM4A/WM4A plus driving modules and reproductions
  eval/             # NAVSIM, Waymo, nuScenes, Bench2Drive, nuPlan gates
  tools/            # manifest builders, validators, evidence exporters
deployment/         # trajectory/control request contracts
examples/           # dataset-native public fixtures and configs
docs/               # public contracts, runbooks, matrices, evidence docs
tests/              # CPU-safe contract, adapter, dataloader, model, eval tests
```

There is intentionally no `domains/` or `starVLA/driving/` wrapper. Driving code
lives in the same native package surfaces as the rest of StarVLA.

## Framework Families

StarVLA-Drive tracks autonomous-driving algorithms as registry-backed framework
plugins. Rows in the matrix may be smoke-compatible, real-data trainable,
official-metric comparable, or faithful reproductions. Those states are not
interchangeable.

<details open>
<summary><b>Planning and VLA families</b></summary>

- PDM-style and TransFuser-style planning baselines
- Qwen/Gemma/CosmosReason-style direct VLA trajectory planners
- Diffusion and flow planners for trajectory generation
- World-model-action planners with BEV, occupancy, latent, or video targets
- Latent reasoning and public explanation-conditioned planners
- Upstream compatibility recipes for released autonomous-driving VLA/WMA repos

The current framework matrix is maintained in
`docs/reproduction_matrix.md`. Framework-specific dossiers and machine-readable
recipes live in `docs/reproductions/`.

</details>

<details open>
<summary><b>Action and world targets</b></summary>

The first public action target is ego-frame future trajectory:

```text
TrajectoryTarget.values: [T, D]
TrajectoryTarget.mask:   [T]
frame: ego
```

Steering, throttle, and brake are deployment-side outputs derived after
trajectory quality and safety boundaries are validated. Optional world targets
such as occupancy, BEV, agent futures, rendered video, and latent world tokens
stay under canonical metadata/world-label fields.

</details>

## Training Recipes

StarVLA-Drive keeps the original StarVLA "swap the component, keep the
pipeline" style, but the evidence gate is driving-specific.

- Public fixture smoke: validates manifest, dataloader, framework build, loss,
  backward pass, and parameter update on small public fixtures.
- Real-data trainability: proves finite loss and update on public full data or
  private validation data without changing the public runtime contract.
- Checkpoint parity: loads released upstream checkpoints through the correct
  tokenizer, processor, normalizer, and model mapping.
- Official metric comparability: runs the official benchmark evaluator for the
  same config/checkpoint/split family.
- Faithful reproduction: combines upstream recipe parity, checkpoint/config
  mapping, license review, and official metric evidence.

Use this ladder before making any public claim:

```text
planned
import_or_shape_smoke
public_fixture_smoke
real_data_trainable
official_metric_comparable
faithful_reproduction
sota_claim_ready
```

## Dataset Entrypoints

Public fixtures and README files live under dataset-native folders:

- `examples/NAVSIM/`
- `examples/nuScenes/`
- `examples/WaymoE2E/`
- `examples/Bench2Drive/`
- `examples/nuPlan/`
- `examples/PandaSet/`
- `examples/Argoverse2/`
- `examples/KITTI360/`

Every adapter should document raw-file requirements, license assumptions,
conversion commands, expected manifest fields, known missing fields, and the
smallest public smoke command.

## Quick Start

Install the package in editable mode:

```bash
python3 -m pip install -e .
```

Validate a public NAVSIM/OpenScene smoke manifest:

```bash
python3 -m starVLA.tools.validate_manifest \
  examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl
```

Run a CPU trainability smoke through the canonical manifest path:

```bash
python3 -m starVLA.tools.run_trainability_smoke \
  --case navsim_fixture \
  --framework DrivingPDMPlanner \
  --device cpu \
  --output outputs/navsim_pdm_trainability_smoke.json
```

Run a broader public fixture smoke:

```bash
python3 -m starVLA.tools.run_trainability_smoke \
  --include-p2 \
  --device cpu \
  --output outputs/public_fixture_trainability.json
```

## Build Your Driving VLA Like Lego

<details open>
<summary><b>1. Add a dataset adapter</b></summary>

Convert raw dataset samples into canonical windows and manifest records. The
adapter is the only layer that should know raw SDK/table/file details.

```text
raw sample -> CanonicalDrivingWindow -> ManifestRecord
```

Validate with:

```bash
python3 -m starVLA.tools.validate_manifest <manifest.jsonl>
```

</details>

<details open>
<summary><b>2. Add or swap a framework plugin</b></summary>

Framework plugins should consume the raw StarVLA sample shape emitted by the
manifest dataloader:

```text
image: list[PIL.Image.Image]
lang: str
action: np.ndarray[T, D]
action_mask: np.ndarray[T]
state: optional ego-state vector
```

The model should not reach back into dataset-native objects. Route, map, agent,
and world-model context should arrive through canonical fields or tensorized
batch metadata.

</details>

<details open>
<summary><b>3. Keep benchmark evidence separate</b></summary>

A decreasing loss is not a benchmark result. A compatibility wrapper is not a
faithful reproduction. A submitted job is not a completed metric gate.

Store each artifact at the right level:

- manifest validation artifact
- trainability smoke artifact
- checkpoint load or conversion artifact
- official evaluator artifact
- reproduction dossier update

</details>

## Verification

Focused public contract tests:

```bash
pytest \
  tests/canonical \
  tests/adapters \
  tests/dataloader \
  tests/eval \
  tests/model/test_algorithm_registry.py \
  tests/tools/test_validate_manifest.py \
  tests/tools/test_run_trainability_smoke.py \
  -q
```

Review-package validation:

```bash
python3 -m starVLA.tools.export_review_package
python3 -m starVLA.tools.validate_review_plan
python3 -m starVLA.eval.official_benchmark_gates
```

Before publishing, scan for private paths, generated datasets, checkpoints,
large artifacts, and unsupported SOTA language.

## Core Docs

- `docs/starvla_drive.md`: native autonomous-driving architecture.
- `docs/canonical_contract.md`: canonical field contract.
- `docs/dataset_adapters.md`: adapter contracts and dataset notes.
- `docs/reproduction_matrix.md`: algorithm, dataset, smoke config, and metric
  matrix.
- `docs/starvla_drive_review_plan.md`: review gates and done definition.
- `docs/starvla_drive_review_brief.md`: concise evidence and blocker summary.
- `docs/reproductions/`: framework-specific reproduction dossiers and recipes.
- `docs/release_packaging.md`: GitHub publication checklist.

## Repository Policy

- Public defaults must not require DWC, CPFS, NFS, GWM internal roots, private
  datasets, or personal filesystem paths.
- Public examples must run with public fixtures or documented public datasets.
- Dataset SDKs stay in adapters and evaluators.
- Invalid samples must be counted and reported, not silently dropped.
- Large checkpoints, downloaded datasets, generated private manifests, and
  non-redistributable artifacts must not be committed.
- Benchmark or SOTA language requires matching official evidence.

## Contributing

Use `docs/CONTRIBUTING.md` for workflow and style. For driving changes, include
the smallest useful verification command and update the relevant public contract
doc when the schema, adapter behavior, evaluator output, or claim level changes.

## License And Citation

StarVLA-Drive inherits the MIT license from StarVLA. Cite the upstream StarVLA
technical reports when using the base framework, and cite dataset/paper
upstreams for any reproduced autonomous-driving method.

```bibtex
@article{community2026starvla,
  title={StarVLA: A Lego-like Codebase for Vision-Language-Action Model Developing},
  author={Community, StarVLA},
  journal={arXiv preprint arXiv:2604.05014},
  year={2026}
}
```

## Acknowledgements

This repository is built on StarVLA and keeps its modular VLA framework design
while making autonomous-driving datasets, trajectory prediction, world-model
targets, benchmark export, and evidence-gated reproduction the first-class
public workflow.
