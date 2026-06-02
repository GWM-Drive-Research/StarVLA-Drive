# NAVSIM Smoke Fixture

This folder contains the public NAVSIM/OpenScene smoke path for the native
StarVLA autonomous-driving manifest contract.

```bash
python3 -m starVLA.tools.validate_manifest examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl
```

## Official NAVSIM Agent Bridge

`examples/NAVSIM/eval_files/starvla_navsim_agent.yaml` is a NAVSIM-devkit
agent config that points to `starVLA.eval.navsim_agent.StarVLANAVSIMAgent`.

It wraps a StarVLA framework and returns a NAVSIM `Trajectory` with ego-frame
poses `[x, y, heading]`. Public defaults use the smoke config and CPU device;
override them when running the official devkit:

```bash
export STARVLA_NAVSIM_AGENT_CONFIG=examples/NAVSIM/train_files/pdm_style_smoke.yaml
export STARVLA_NAVSIM_CHECKPOINT=/path/to/starvla/checkpoint.pt
export STARVLA_NAVSIM_DEVICE=cuda
```

Install the agent config into a checked-out NAVSIM devkit:

```bash
python3 -m starVLA.tools.install_navsim_agent_config \
  --devkit-root "${NAVSIM_DEVKIT_ROOT}" \
  --overwrite
```

Then run the official NAVSIM Python evaluation entrypoint from the NAVSIM
devkit with explicit Hydra overrides:

```bash
cd "${NAVSIM_DEVKIT_ROOT}"
python navsim/planning/script/run_pdm_score.py \
  agent=starvla_navsim_agent \
  experiment_name=starvla_navsim_eval \
  train_test_split=navhard_two_stage \
  metric_cache_path="${NAVSIM_METRIC_CACHE}" \
  synthetic_sensor_path="${DWC_OPENSCENE_ROOT}/navhard_two_stage/sensor_blobs" \
  synthetic_scenes_path="${DWC_OPENSCENE_ROOT}/navhard_two_stage/synthetic_scene_pickles"
```

The bridge is the entrypoint for future PDMS/EPDMS runs; fixture metrics are
still open-loop smokes and are not official NAVSIM scores.
