# Canonical Driving Contract

StarVLA native autonomous-driving code uses `CanonicalDrivingWindow + manifest`
as the internal contract. Dataset readers, VLA/WMA frameworks, evaluators, and
deployment adapters should not depend on raw NAVSIM, Waymo, nuScenes,
Bench2Drive, py123d, or DWC objects.

## Window Identity

Defined in `starVLA/canonical/schema.py`.

Required fields:

- `dataset`: source dataset key, for example `navsim`, `nuscenes`,
  `waymo_e2e`, or `bench2drive`
- `split`: training/eval split
- `scene_id`: source scene/log id
- `sample_id`: stable sample/window id
- `timestamp_ns`: non-negative timestamp

## Sensors

Each `CameraFrame` requires:

- `name`: unique camera name inside the window
- `image_path` or in-memory `image`
- optional `timestamp_ns`
- optional `intrinsics` shaped `[3, 3]`
- optional `extrinsics` shaped `[4, 4]`

Manifest-backed public fixtures store relative `image_path` values so the same
dataset can move across machines.

## Ego State

`EgoState` stores:

- `pose_xy_yaw` shaped `[3]`
- `velocity_mps`
- `acceleration_mps2`
- `yaw_rate_rps`
- `frame`, usually `world`
- optional `timestamp_ns`

Optional `ego_history_xy_yaw` is shaped `[H, 3]`.

## Map, Route, Agents, And Language

Optional context fields:

- `MapContext.route_polyline_xy`: `[P, 2]`
- `MapContext.lane_polylines_xy`: tuple of `[P, 2]` arrays
- `MapContext.traffic_light_states`: string map
- `AgentState.boxes_xy_yaw_lw`: `[A, 5]`
- `AgentState.velocities_xy`: `[A, 2]`
- `navigation_text`: route command, instruction, scenario prompt, or VQA text

Model modules consume tensorized context only. Dataset-native objects should
stop at adapters.

## Action Target

The first public action target is ego-frame future trajectory:

```text
TrajectoryTarget.values: [T, D]
TrajectoryTarget.mask:   [T]
TrajectoryTarget.frame:  ego
default dimensions: x, y, yaw, velocity, acceleration, valid
```

Control commands are not the shared label source. They are derived later by
`deployment/trajectory_to_control.py` when a runtime needs steering, throttle,
or brake.

## Manifest

Defined in `starVLA/canonical/manifest.py`.

`ManifestRecord` indexes window artifacts:

- `sample_id`, `dataset`, `split`, `scene_id`, `timestamp_ns`
- `window_path`: relative path to serialized window JSON
- `sensor_paths`: relative camera artifact paths
- `action_horizon`, `action_dim`
- optional metadata

Validate manifests with:

```bash
python3 -m starVLA.tools.validate_manifest examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl
```
