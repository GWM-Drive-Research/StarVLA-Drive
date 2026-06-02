# StarVLA-Drive Agent Instructions

StarVLA-Drive is a Great Wall Motor (GWM)-led open-source implementation of an
autonomous-driving VLA/WMA framework built on top of the existing StarVLA
robot-VLA codebase.

The repository is not a private GWM training stack. It must remain usable by
community users who only have public datasets, public model checkpoints, and
ordinary local or cloud machines. GWM private data and DWC/CPFS environments may
be used as internal validation gates, but they must never become the public
runtime contract.

## Product Goal

- Build a simple, reproducible, open-source framework for autonomous-driving
  VLA/WMA research.
- Support multiple public datasets and benchmarks through one stable canonical
  driving contract.
- Support multiple SOTA-style algorithm families through StarVLA-native
  registry plugins, not one-off scripts.
- Preserve the existing StarVLA robot-VLA capabilities while making autonomous
  driving a first-class native use case.
- Keep every public claim evidence-gated: fixture smoke, real-data trainability,
  official metric comparability, faithful reproduction, and SOTA claims are
  separate levels.

## Operating Principles

- Open-source first: defaults, docs, fixtures, tests, and examples must run
  without GWM private data or personal filesystem paths.
- Native StarVLA first: place shared autonomous-driving records, adapters,
  dataloaders, models, evaluators, and tools directly in the existing `starVLA/`
  package structure.
- Canonical contract first: models and evaluators depend on
  `CanonicalDrivingWindow + ManifestRecord`, not on dataset-specific APIs.
- Evidence before claims: a finite training loss is not a benchmark result, and
  a compatibility wrapper is not a faithful reproduction.
- Minimal, typed modules: prefer small files with explicit dataclasses, typed
  dictionaries, validators, and direct transformations.
- Safe OEM engineering: trajectory prediction, metric evaluation, and runtime
  control export must stay separated until each boundary is validated.

## Open-Source Release Baseline

Treat this as a public research infrastructure project, not only a paper-code
dump. Public-facing work should keep these artifacts current:

- README quickstart that runs on a small public fixture without private data.
- Dataset READMEs with license, raw-file requirements, conversion commands,
  expected manifest fields, and known missing fields.
- `docs/CONTRIBUTING.md` for contributor workflow, tests, style, and review
  expectations.
- Security reporting guidance for credentials, data leaks, and deployment
  adapters.
- Citation and acknowledgement guidance for StarVLA, GWM, upstream papers,
  datasets, model checkpoints, and benchmark toolkits.
- CI or local verification commands for lint/type/import, manifest validation,
  unit tests, and CPU-safe smoke tests.
- Reproducible configs with explicit seeds, dataset versions, model checkpoint
  references, metric commands, and output artifact paths.
- License-compatible dependencies and optional installs for heavy benchmark SDKs
  such as CARLA, Waymo, NAVSIM, or nuPlan.

Do not merge public examples that require a hidden account, private checkpoint,
private dataset, or undocumented GWM environment to run.

## Architecture Contract

The canonical public data flow is:

```text
public raw datasets or GWM-private validation data
    -> dataset adapter
    -> CanonicalDrivingWindow JSON/window artifacts
    -> ManifestRecord JSONL
    -> manifest dataset, transforms, and collate
    -> StarVLA framework plugin
    -> benchmark evaluator or deployment export
    -> reviewable evidence artifact
```

Non-negotiable boundaries:

- Keep `py123d` as an upstream adapter only. Core training, model, and evaluator
  code must not depend on `py123d` directly.
- Do not add `domains/`, `starVLA/driving/`, or another wrapper package for the
  core driving implementation.
- Do not hard-code DWC, CPFS, NFS, GWM internal, or personal paths in reusable
  code. Use config, environment variables, CLI arguments, or ignored local
  override files.
- Do not silently drop invalid samples. Count skip reasons and report them.
- Do not expose private chain-of-thought, credentials, dataset artifacts, or
  non-redistributable data.

## Native Layout

Use this repository layout for autonomous-driving work:

```text
starVLA/
  canonical/        # schema, manifest, validators, coordinates, metrics
  adapters/         # py123d, NAVSIM, Waymo E2E, nuScenes, Bench2Drive, etc.
  dataloader/       # manifest dataset, collate, transforms, stats, legacy loaders
  model/            # VLM4A/WM4A plus driving modules, heads, reproductions
  eval/             # NAVSIM, Waymo, nuScenes, Bench2Drive, nuPlan metrics/export
  tools/            # manifest builders, validators, visualization, evidence export
deployment/         # trajectory/control request contracts and runtime adapters
examples/           # dataset-native public fixtures, configs, and READMEs
docs/               # public contracts, runbooks, matrices, and evidence summaries
tests/              # CPU-safe contract, adapter, dataloader, model, eval tests
```

Dataset examples should be dataset-native, for example:

```text
examples/NAVSIM/
examples/nuScenes/
examples/WaymoE2E/
examples/Bench2Drive/
examples/nuPlan/
examples/Argoverse2/
examples/PandaSet/
examples/KITTI360/
```

## Canonical Driving Contract

Every driving sample should normalize into `CanonicalDrivingWindow` with at
least these fields when available:

- identity: dataset, split, scene id, sample id, timestamp
- sensors: multi-camera images, camera names, intrinsics, extrinsics, time
  offsets, and image artifact paths
- ego state: pose, velocity, acceleration, yaw rate, and history
- route and map: route command, route polyline, lane/map context, traffic-light
  state, and speed-limit context when available
- agents: tracked boxes, classes, velocities, masks, and optional future labels
- language: navigation text, instruction, scenario prompt, public reasoning
  text, or VQA metadata
- action target: ego-frame future trajectory with shape `[T, D]`
- validity: action masks and per-field availability flags
- optional world targets: future occupancy, BEV, agent futures, latent world
  tokens, video targets, or world-model supervision
- metadata: source dataset version, adapter version, license note, conversion
  timestamp, and provenance fields needed for review

The first public action target is ego-frame future trajectory. Steering,
throttle, and brake targets belong in separate control heads or deployment
adapters after trajectory quality and safety boundaries are validated.

## Dataset Policy

Dataset priority:

- P0 public smoke and core development: NAVSIM/OpenScene, nuScenes mini,
  Waymo E2E fixtures, Bench2Drive fixtures.
- P1 full benchmark support: full NAVSIM/OpenScene, nuScenes, Waymo
  E2E/WOD-E2E, Bench2Drive/CARLA, nuPlan.
- P2 extended coverage: PandaSet, Argoverse 2, KITTI-360, larger VQA,
  world-model, and reasoning datasets when licenses allow.
- Private validation: GWM internal datasets may validate robustness, scale, and
  OEM-specific gaps, but public APIs and default configs must not require them.

Every dataset adapter must provide:

- a small public fixture or deterministic mock sample
- a manifest builder
- a manifest validator
- adapter-level schema validation and clear exceptions
- a dataset README with raw-file expectations, license notes, output fields,
  smoke commands, expected artifacts, and known limits
- at least one CPU-safe test covering construction, conversion, validation, and
  manifest round trip

Never commit downloaded datasets, generated private manifests, large binary
artifacts, credentials, or paths that reveal private storage layout.

## Algorithm Reproduction Policy

All algorithms must be registered through the existing StarVLA framework
registry pattern. Avoid ad hoc training scripts that bypass the canonical
manifest dataset unless the script is only an adapter/export utility.

Upstream-code-first is mandatory for paper or SOTA reproduction work. The model
architecture, losses, training loop choices, and benchmark evaluators for a
named public algorithm should come from the released upstream repository
whenever code is available. StarVLA-native code may provide thin launchers,
data-contract adapters, config overlays, metric collectors, validation gates,
and compatibility smokes, but those compatibility smokes are not faithful
algorithm implementations. If an upstream patch is required for the DWC/PPU
environment, keep it as a small reviewable overlay with the upstream commit,
license note, failure it fixes, and verification artifact.

Supported algorithm families should be tracked explicitly:

- planning baselines: PDM-style, TransFuser-style, StateTransformer-style
- direct VLA planners: Qwen/Gemma/CosmosReason-style backbones with trajectory
  heads
- diffusion and flow planners: DiT, flow matching, WAM-Flow/WAM-Diff-style
  action heads
- WMA planners: world-model backbones with occupancy, BEV, video, or latent
  future supervision
- latent-reasoning planners: public reasoning tokens, latent world tokens,
  retrieval/value models, and explanation heads
- compatibility recipes: paper/repo-specific adapters that map released
  contracts into StarVLA's canonical format

For each algorithm row, keep these separate:

- faithful reproduction code versus StarVLA-native variant
- upstream paper/repo citation and license note
- dataset contract and benchmark metric
- model/config/checkpoint mapping
- public smoke command
- real-data trainability command
- official metric or export command
- evidence artifact path
- known blockers and next evidence

### Open-Source SOTA VLA Integration Workflow

Use one repeatable workflow for every open-source autonomous-driving VLA/WMA
project. A compatibility wrapper is only the first rung; the target is a
reviewable reproduction dossier that explains exactly which public result can
be reproduced, with which code, checkpoint, data split, and evaluator.

1. Source intake and licensing:
   - Record the paper, project page, upstream repo URL, commit SHA, license,
     dataset versions, benchmark splits, official metrics, and all released
     checkpoint or Hugging Face model IDs.
   - Put algorithm-specific evidence in `docs/reproductions/<framework>.md`
     and machine-readable recipe state in
     `docs/reproductions/<framework>.recipe.json`; keep `AGENTS.md` limited to
     process rules.
   - Do not vendor large checkpoints, downloaded datasets, or generated private
     artifacts. Reference them by URL, model ID, checksum, and local env var.

2. Upstream checkpoint parity before migration:
   - Run the released upstream code with the released pretrained checkpoint in
     the upstream layout first.
   - Use the official evaluator and the exact paper split/config/route list.
     Save the raw metric artifact, command, upstream commit, environment, and a
     table diff against the paper number.
   - If the released checkpoint cannot reproduce the paper table, keep the row
     below `official_metric_comparable` and document the exact missing artifact
     or metric gap.

Remote execution rule:

- When DSW/DLC/DWC machines are available, use them for heavyweight upstream
  reproduction instead of stopping at local reasoning. DSW is the interactive
  inspection/debug surface; DLC is the reproducible GPU job surface; DWC/PPU is
  a private validation gate only when the public contract is already isolated.
- Every remote run must record job ID/name, image, resource shape, script path,
  data/checkpoint roots, output directory, exit status, metric artifact path,
  and the exact blocker if it fails.
- Keep remote overlays small and reviewable: record the upstream commit, the
  environment failure being patched, and the verification artifact. Do not turn
  CPFS/DWC paths, patched site-packages, or DLC-only assumptions into public
  defaults.
- If a remote evaluator produces finite outputs but poor metrics, preserve the
  metric artifact and classify the row as metric-gap evidence, not as a
  successful reproduction.

3. Native StarVLA port:
   - Add a StarVLA registry plugin that consumes
     `CanonicalDrivingWindow + ManifestRecord` batches, not dataset-specific
     objects.
   - Keep upstream-specific code under `third_party/<source>` or a small
     reproducible overlay; reusable StarVLA code belongs in the native layout.
   - Port data conversion, model construction, checkpoint loading, evaluator
     export, and smoke configs as separate patches so each gate is reviewable.
   - Add tests for schema conversion, collate shapes/masks, model import/build,
     checkpoint key mapping, and metric/export smoke.

4. Checkpoint conversion and validation:
   - Write an idempotent loader or converter with explicit source checkpoint,
     target framework, expected key mapping, missing/unexpected key policy,
     tensor shape checks, and checksum.
   - Validate with a CPU-safe forward pass and, when feasible, a tiny fixture
     comparing upstream and StarVLA logits, trajectory tensors, or exported
     actions within a documented tolerance.
   - Keep base-model weights, LoRA/adapters, perception heads, planner heads,
     tokenizer/processors, and normalizers as separate artifacts.

5. Metric parity in StarVLA:
   - Load the released checkpoint through the StarVLA path and run the same
     official metric gate used by the paper.
   - Store the artifact path, command, split, seed, route list, evaluator
     version, and paper-vs-StarVLA diff in the reproduction dossier.
   - Do not promote beyond `official_metric_comparable` unless the metric uses
     the official benchmark path, not an internal approximation.

6. Zero-to-one training reproduction:
   - Reconstruct every training stage from the paper and upstream scripts:
     data preprocessing, pretrained base models, stage ordering, seeds,
     optimizer, schedule, batch size, hardware, precision, resume points, and
     evaluation cadence.
   - First prove finite loss, backward pass, and parameter update on a public
     fixture; then prove real-data trainability; then run the full recipe.
   - Evaluate the newly trained checkpoint with the same official metric gate
     and record a paper-vs-retrained diff. A decreasing loss is not evidence of
     reproduction without the metric artifact.

7. Promotion and reporting:
   - Keep the existing claim ladder authoritative. In particular,
     `faithful_reproduction` requires upstream recipe parity, checkpoint/config
     mapping, license review, and official metric evidence; `sota_claim_ready`
     additionally requires a reviewed comparison against the correct benchmark
     split and metric.
   - Report blockers by surface: source/license, checkpoint availability,
     data/split, checkpoint conversion, native model parity, official evaluator,
     full training parity, or metric regression.
   - For each row, make the next action one concrete artifact, not a broad
     promise such as "improve reproduction."

## Claim Ladder

Use this ladder for every dataset and algorithm claim:

1. `planned`: documented target only.
2. `import_or_shape_smoke`: imports, model construction, or tensor shapes pass.
3. `public_fixture_smoke`: public fixture trains/evaluates through the canonical
   manifest path.
4. `real_data_trainable`: real public or private validation data gives finite
   loss, backward pass, and parameter update.
5. `official_metric_comparable`: official benchmark artifact or evaluator
   output exists for the same config family.
6. `faithful_reproduction`: upstream recipe, config/checkpoint mapping, license
   review, and official metric artifact are all present.
7. `sota_claim_ready`: faithful reproduction plus reviewed comparison against
   the correct benchmark split and metric.

Do not call a row "SOTA", "faithful", "benchmark-ready", or "production-ready"
unless the evidence reaches the matching ladder step.

## GWM Implementation Policy

GWM is the primary implementation steward for this open-source project. Treat
that role as an engineering responsibility, not a license to make private
assumptions.

- Public branches must run with public fixtures and documented public datasets.
- GWM internal data should be represented by ignored local configs or
  environment variables such as `STARVLA_GWM_DATA_ROOT`, never by committed
  defaults.
- Private DWC/PPU gates can strengthen confidence, but public docs must state
  which evidence is public and which evidence is private validation.
- Any OEM-specific deployment adapter must keep its request/response schema
  separate from research training code.
- Safety-related outputs must include clear availability flags, masks, units,
  coordinate frames, and failure modes.

## Code Quality

- Keep files focused; prefer small schema, adapter, dataset, collate, transform,
  model, evaluator, metric, and tool modules over monoliths.
- Use structured config for paths, horizons, camera sets, coordinate frames,
  metrics, model variants, and benchmark switches.
- Validate all external data at boundaries: adapters, manifest readers,
  collators, evaluators, deployment request handlers, and CLI tools.
- Return new objects instead of mutating shared records in place.
- Use explicit coordinate-frame conversions and document non-obvious frame,
  timestamp, and benchmark-specific choices.
- Keep dependencies lightweight, justified, license-compatible, and optional
  when tied to a heavy benchmark SDK.
- Preserve robot VLA behavior unless a shared interface must change; add tests
  for compatibility when touching shared paths.

## Testing And Verification

Add tests before or alongside new driving contracts, adapters, and model
surfaces. Minimum tests for new driving modules:

- schema construction and validation
- coordinate and action-target conversion
- manifest read/write round trip
- dataset adapter smoke with mock or tiny public fixture
- collate shape and mask behavior
- CPU-safe model import/build/forward smoke for model changes
- benchmark export or metric smoke for evaluator changes

For readiness reviews, validate at least:

- manifest validation has no missing files, empty targets, or private paths
- visualization or sample inspection proves the converted sample is sane
- trainability smoke reports finite loss, backward pass, and parameter update
- official metric/export gates are separate from training-loss gates
- generated evidence artifacts are committed only when they are small,
  public-safe, and useful

## Documentation Sources Of Truth

Use existing project docs before creating new top-level files:

- `docs/starvla_drive.md`: native architecture and workflow overview
- `docs/canonical_contract.md`: canonical field contract
- `docs/dataset_adapters.md`: adapter contracts and dataset notes
- `docs/reproduction_matrix.md`: algorithm, dataset, smoke config, and metric
  matrix
- `docs/starvla_drive_review_plan.md`: review-facing gates and done definition
- `docs/starvla_drive_review_packet.md`: generated review packet and evidence
- dataset READMEs under `examples/*/README.md`: dataset-specific setup,
  fixtures, smoke commands, and known limits

Docs must be operational: include commands, expected outputs or artifacts,
claim level, known blockers, and license/data assumptions.

## Agent Workflow

Before editing:

- Run `git status --short --branch` and preserve unrelated user changes.
- Read the relevant contract, dataset, algorithm, or review doc before changing
  code.
- Identify whether the work is public framework code, private validation glue,
  docs, or generated evidence.

When implementing:

- Make focused patches in the native StarVLA layout.
- Prefer a minimal vertical slice with tests over a broad unverified
  abstraction.
- Keep public defaults free of private paths and heavyweight required
  dependencies.
- Add or update docs where the public contract changes.

Before finishing:

- Run targeted tests or static checks. If they cannot run, state why and name
  the smallest useful verification command.
- Inspect `git diff` for secrets, private paths, generated datasets, large
  artifacts, accidental binary files, and unsupported SOTA language.
- Summarize the exact claim level reached by the change.

## Hard No List

- No private GWM/DWC/CPFS paths in reusable code or committed defaults.
- No dataset API leakage into model/evaluator internals.
- No `domains/` or `starVLA/driving/` wrapper for the core implementation.
- No benchmark or SOTA claim without official metric evidence.
- No private chain-of-thought or unreleasable annotations in public fixtures.
- No silent sample drops, swallowed adapter errors, or ambiguous coordinate
  frames.
- No broad robot-VLA refactors unless needed for a tested shared interface.
