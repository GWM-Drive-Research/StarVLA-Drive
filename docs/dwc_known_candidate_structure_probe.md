# DWC Known Candidate Structure Probe

- Candidate roots: 6
- Existing roots: 6
- AV2 standard sensor roots: 0
- KITTI-360 standard raw roots: 0
- KITTI-360 partial raw roots: 0
- Trajectory-action ready roots: 0
- Blocked reason: `known_candidates_not_standard_raw_layout`

| Dataset | Candidate | Exists | Sample Entries | AV2 Standard Roots | KITTI-360 Standard Roots | KITTI-360 Partial Roots |
| --- | --- | --- | --- | --- | --- | --- |
| argoverse2 | `<argoverse2-candidate-1>` | `True` | none | 0 | 0 | 0 |
| argoverse2 | `<argoverse2-candidate-2>` | `True` | `argoverse` | 0 | 0 | 0 |
| kitti360 | `<kitti360-candidate-1>` | `True` | none | 0 | 0 | 0 |
| kitti360 | `<kitti360-candidate-2>` | `True` | `_test` | 0 | 0 | 0 |
| kitti360 | `<kitti360-candidate-3>` | `True` | `SSCBench-KITTI360`<br>`kitti360_chunk_mini_val_set_suite`<br>`kitti360_sample`<br>`kitti_360_subset_chunk_gs_preprocessed` | 0 | 0 | 0 |
| kitti360 | `<kitti360-candidate-4>` | `True` | none | 0 | 0 | 0 |

## Claim Boundary

This probe only checks whether known candidate roots expose standard raw layouts. A dataset still needs canonical manifest conversion and run_trainability_smoke before it can count as trajectory-action trainability evidence.
