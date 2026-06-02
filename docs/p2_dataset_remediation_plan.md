# StarVLA-Drive P2 Dataset Remediation Plan

- Datasets: 2
- Ready: 0
- Standard candidates found: 0
- Blocked: 2
- Blocked by candidate summary: 2
- Pretraining-only candidates: 6

| Dataset | Status | Required Layout | Standard Candidates | Non-standard Candidates | Pretraining-only | Audit Reason | Next Step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Argoverse 2 | `blocked_non_standard_candidates` | standard AV2 sensor root with sensor/train, sensor/val, or split dirs train/val/test | 0 | 3 | 1 | `only_pretraining_or_nonstandard_candidates_found` | replace DWC_AV2_ROOT with a standard raw root; current candidates are not trainable |
| KITTI-360 | `blocked_non_standard_candidates` | standard KITTI-360 raw root with data_2d_raw, data_3d_raw, data_poses, and calibration | 0 | 8 | 5 | `only_pretraining_or_nonstandard_candidates_found` | replace DWC_KITTI360_ROOT with a standard raw root; current candidates are not trainable |

## Dataset Details

### Argoverse 2

- Root env: `DWC_AV2_ROOT`
- Search env: `DWC_AV2_SEARCH_ROOT`
- Manifest env: `STARVLA_DWC_ARGOVERSE2_MANIFEST`
- Window root env: `STARVLA_DWC_ARGOVERSE2_WINDOW_ROOT`
- Blockers: `dwc_audit_missing_dataset:argoverse2`<br>`candidate_summary_blocked_reason:only_pretraining_or_nonstandard_candidates_found`<br>`no_standard_candidate:argoverse2`<br>`empty_candidate_root`<br>`missing_av2_standard_sensor_split`<br>`non_standard_dataset_container`<br>`trajectory_action_labels_missing`<br>`non_standard_av2_vqa_image_archive`
- Candidate kinds: `empty_root`<br>`dataset_container`<br>`vqa_image_archive`
- Audit candidate summary: `3` candidates, `0` trajectory-action ready, standard root found `False`, blocked reason `only_pretraining_or_nonstandard_candidates_found`

Commands:

```bash
python3 -m starVLA.tools.audit_dwc_gate_inputs --av2-root "$DWC_AV2_ROOT" --candidate-search-root "$DWC_AV2_SEARCH_ROOT" --py123d-python "$PY123D_PYTHON" --output "$STARVLA_DWC_WORKDIR/audits/dwc_gate_inputs_p2_latest.json"
python3 -m starVLA.tools.probe_archive "<argoverse2-candidate-3>/argoverse_train_shard_0000.tar" --limit 80
python3 -m starVLA.tools.probe_archive "<argoverse2-candidate-3>/argoverse_train_shard_0001.tar" --limit 80
PYTHONPATH="$STARVLA_REPO" "$PY123D_PYTHON" -m starVLA.tools.build_py123d_manifest --dataset argoverse2 --data-root "$DWC_AV2_ROOT" --output-dir "$STARVLA_DWC_WORKDIR/argoverse2-py123d" --split train --action-horizon 3 --action-dim 6 --limit 2 --overwrite
python3 -m starVLA.tools.run_trainability_smoke --include-p2 --case argoverse2_fixture --framework DriveWorldVLACompat --device auto --argoverse2-manifest "$STARVLA_DWC_WORKDIR/argoverse2-py123d/manifest.jsonl" --argoverse2-root "$STARVLA_DWC_WORKDIR/argoverse2-py123d" --output "$STARVLA_DWC_WORKDIR/argoverse2-py123d/trainability.json"
python3 -m starVLA.tools.build_p2_pretraining_manifest --dataset argoverse2 --candidate-root "${DWC_AV2_PRETRAINING_CANDIDATE_ROOT}" --candidate-kind "vqa_image_archive" --output-dir "$STARVLA_DWC_WORKDIR/p2-pretraining/argoverse2-vqa" --limit 1 --overwrite
python3 -m starVLA.tools.run_trainability_smoke --include-p2-pretraining --case argoverse2_pretraining --framework DrivingPretrainingSmoke --device auto --argoverse2-pretraining-manifest "$STARVLA_DWC_WORKDIR/p2-pretraining/argoverse2-vqa/manifest.jsonl" --argoverse2-pretraining-root "$STARVLA_DWC_WORKDIR/p2-pretraining/argoverse2-vqa" --output "$STARVLA_DWC_WORKDIR/p2-pretraining/argoverse2-vqa/trainability.json"
# Current pretraining-only candidates must not be counted as trajectory-action trainability.
# Do not run conversion commands until the root audit reports a standard_root candidate.
```

Candidate evidence:

- `candidate_non_standard` `<argoverse2-candidate-1>` kind=`empty_root` scope=`none` issues=`empty_candidate_root`<br>`missing_av2_standard_sensor_split` probes=none
- `candidate_non_standard` `<argoverse2-candidate-2>` kind=`dataset_container` scope=`none` issues=`missing_av2_standard_sensor_split`<br>`non_standard_dataset_container`<br>`trajectory_action_labels_missing` probes=none
- `candidate_non_standard` `<argoverse2-candidate-3>` kind=`vqa_image_archive` scope=`pretraining_only` issues=`missing_av2_standard_sensor_split`<br>`non_standard_av2_vqa_image_archive`<br>`trajectory_action_labels_missing` probes=`python3 -m starVLA.tools.probe_archive "<argoverse2-candidate-3>/argoverse_train_shard_0000.tar" --limit 80`<br>`python3 -m starVLA.tools.probe_archive "<argoverse2-candidate-3>/argoverse_train_shard_0001.tar" --limit 80`

### KITTI-360

- Root env: `DWC_KITTI360_ROOT`
- Search env: `DWC_KITTI360_SEARCH_ROOT`
- Manifest env: `STARVLA_DWC_KITTI360_MANIFEST`
- Window root env: `STARVLA_DWC_KITTI360_WINDOW_ROOT`
- Blockers: `dwc_audit_missing_dataset:kitti360`<br>`candidate_summary_blocked_reason:only_pretraining_or_nonstandard_candidates_found`<br>`no_standard_candidate:kitti360`<br>`missing_kitti360_standard_dir:data_2d_raw`<br>`missing_kitti360_standard_dir:data_3d_raw`<br>`missing_kitti360_standard_dir:data_poses`<br>`missing_kitti360_standard_dir:calibration`<br>`empty_candidate_root`<br>`trajectory_action_labels_missing`<br>`non_standard_kitti360_preprocessed_world_model_features`<br>`non_standard_dataset_container`<br>`non_standard_kitti360_semantic_scene_completion_pretraining`<br>`non_standard_kitti360_fallback_data_dir`<br>`non_standard_kitti360_pointcloud_segmentation_pretraining`
- Candidate kinds: `empty_root`<br>`unknown_non_standard`<br>`preprocessed_world_model_features`<br>`dataset_container`<br>`semantic_scene_completion_pretraining`<br>`pointcloud_segmentation_pretraining`
- Audit candidate summary: `8` candidates, `0` trajectory-action ready, standard root found `False`, blocked reason `only_pretraining_or_nonstandard_candidates_found`

Commands:

```bash
python3 -m starVLA.tools.audit_dwc_gate_inputs --kitti360-root "$DWC_KITTI360_ROOT" --candidate-search-root "$DWC_KITTI360_SEARCH_ROOT" --py123d-python "$PY123D_PYTHON" --output "$STARVLA_DWC_WORKDIR/audits/dwc_gate_inputs_p2_latest.json"
# Export KITTI-360 py123d rows to $STARVLA_DWC_WORKDIR/kitti360-py123d/records.jsonl using a py123d KITTI-360 parser in $PY123D_PYTHON.
python3 -m starVLA.tools.build_manifest_from_records --dataset kitti360 --input-jsonl "$STARVLA_DWC_WORKDIR/kitti360-py123d/records.jsonl" --output-dir "$STARVLA_DWC_WORKDIR/kitti360-py123d" --split train --action-horizon 3 --action-dim 6 --limit 2 --overwrite
python3 -m starVLA.tools.run_trainability_smoke --include-p2 --case kitti360_fixture --framework DriveWorldVLACompat --device auto --kitti360-manifest "$STARVLA_DWC_WORKDIR/kitti360-py123d/manifest.jsonl" --kitti360-root "$STARVLA_DWC_WORKDIR/kitti360-py123d" --output "$STARVLA_DWC_WORKDIR/kitti360-py123d/trainability.json"
python3 -m starVLA.tools.build_p2_pretraining_manifest --dataset kitti360 --candidate-root "${DWC_KITTI360_PRETRAINING_CANDIDATE_ROOT}" --candidate-kind "preprocessed_world_model_features" --output-dir "$STARVLA_DWC_WORKDIR/p2-pretraining/kitti360-world-features" --limit 1 --overwrite
python3 -m starVLA.tools.run_trainability_smoke --include-p2-pretraining --case kitti360_pretraining --framework DrivingPretrainingSmoke --device auto --kitti360-pretraining-manifest "$STARVLA_DWC_WORKDIR/p2-pretraining/kitti360-world-features/manifest.jsonl" --kitti360-pretraining-root "$STARVLA_DWC_WORKDIR/p2-pretraining/kitti360-world-features" --output "$STARVLA_DWC_WORKDIR/p2-pretraining/kitti360-world-features/trainability.json"
# Current pretraining-only candidates must not be counted as trajectory-action trainability.
# Do not run conversion commands until the root audit reports a standard_root candidate.
```

Candidate evidence:

- `candidate_non_standard` `<kitti360-candidate-1>` kind=`empty_root` scope=`none` issues=`missing_kitti360_standard_dir:data_2d_raw`<br>`missing_kitti360_standard_dir:data_3d_raw`<br>`missing_kitti360_standard_dir:data_poses`<br>`missing_kitti360_standard_dir:calibration`<br>`empty_candidate_root` probes=none
- `candidate_non_standard` `<kitti360-candidate-2>` kind=`unknown_non_standard` scope=`none` issues=`missing_kitti360_standard_dir:data_2d_raw`<br>`missing_kitti360_standard_dir:data_3d_raw`<br>`missing_kitti360_standard_dir:data_poses`<br>`missing_kitti360_standard_dir:calibration`<br>`trajectory_action_labels_missing` probes=none
- `candidate_non_standard` `<kitti360-candidate-3>` kind=`preprocessed_world_model_features` scope=`pretraining_only` issues=`missing_kitti360_standard_dir:data_2d_raw`<br>`missing_kitti360_standard_dir:data_3d_raw`<br>`missing_kitti360_standard_dir:data_poses`<br>`missing_kitti360_standard_dir:calibration`<br>`non_standard_kitti360_preprocessed_world_model_features`<br>`trajectory_action_labels_missing` probes=none
- `candidate_non_standard` `<kitti360-candidate-4>` kind=`dataset_container` scope=`none` issues=`missing_kitti360_standard_dir:data_2d_raw`<br>`missing_kitti360_standard_dir:data_3d_raw`<br>`missing_kitti360_standard_dir:data_poses`<br>`missing_kitti360_standard_dir:calibration`<br>`non_standard_dataset_container`<br>`trajectory_action_labels_missing` probes=none
- `candidate_non_standard` `<kitti360-candidate-5>` kind=`semantic_scene_completion_pretraining` scope=`pretraining_only` issues=`missing_kitti360_standard_dir:data_2d_raw`<br>`missing_kitti360_standard_dir:data_3d_raw`<br>`missing_kitti360_standard_dir:data_poses`<br>`missing_kitti360_standard_dir:calibration`<br>`non_standard_kitti360_semantic_scene_completion_pretraining`<br>`trajectory_action_labels_missing` probes=none
- `candidate_non_standard` `<kitti360-candidate-6>` kind=`preprocessed_world_model_features` scope=`pretraining_only` issues=`missing_kitti360_standard_dir:data_2d_raw`<br>`missing_kitti360_standard_dir:data_3d_raw`<br>`missing_kitti360_standard_dir:data_poses`<br>`missing_kitti360_standard_dir:calibration`<br>`non_standard_kitti360_preprocessed_world_model_features`<br>`trajectory_action_labels_missing` probes=none
- `candidate_non_standard` `<kitti360-candidate-7>` kind=`pointcloud_segmentation_pretraining` scope=`pretraining_only` issues=`missing_kitti360_standard_dir:data_2d_raw`<br>`missing_kitti360_standard_dir:data_3d_raw`<br>`missing_kitti360_standard_dir:data_poses`<br>`missing_kitti360_standard_dir:calibration`<br>`non_standard_kitti360_fallback_data_dir`<br>`non_standard_kitti360_pointcloud_segmentation_pretraining`<br>`trajectory_action_labels_missing` probes=none
- `candidate_non_standard` `<kitti360-candidate-8>` kind=`preprocessed_world_model_features` scope=`pretraining_only` issues=`missing_kitti360_standard_dir:data_2d_raw`<br>`missing_kitti360_standard_dir:data_3d_raw`<br>`missing_kitti360_standard_dir:data_poses`<br>`missing_kitti360_standard_dir:calibration`<br>`non_standard_kitti360_preprocessed_world_model_features`<br>`trajectory_action_labels_missing` probes=none

## Claim Boundary

This plan only resolves P2 raw-root availability. Fixture trainability remains separate, and no AV2/KITTI-360 real trainability claim is allowed until a standard root is converted to a canonical manifest and passes run_trainability_smoke.
