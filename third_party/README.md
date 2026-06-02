# Third-Party Source Policy

This directory stores source-only upstream checkouts used for faithful
autonomous-driving reproduction work.

Do not commit datasets, generated manifests, checkpoints, model weights, or
private filesystem symlinks here. Runtime jobs should receive those artifacts
through documented environment variables, artifact roots, or ignored local
mirrors.

Source sync rejects private absolute path markers such as `/nfs`, `/mnt/data`,
`/mnt/workspace`, and personal home/workspace names. If an upstream checkout
contains author-local defaults, replace them with relative paths under `data/`,
`ckpts/`, or `outputs/` before treating the vendored source as public-ready.

## ColaVLA

- Source: https://github.com/pqh22/ColaVLA
- Local path: `third_party/colavla`
- Source metadata: `third_party/colavla/STARVLA_SOURCE.json`
- StarVLA recipe: `starVLA/model/framework/reproductions/upstream_nuscenes_recipes.py`
- Launcher: `starVLA/tools/submit_upstream_nuscenes_dlc.py`
- Local source policy: upstream code is retained, but author-private absolute
  path defaults have been rewritten to relative artifact paths. The original
  `docs/environment.yml` was not vendored because it contained machine-local
  wheel and editable-install paths.

For DLC jobs, first sync the code-only checkout into the CPFS code snapshot:

```bash
python3 -m starVLA.tools.sync_upstream_source \
  --algorithm colavla \
  --source-root "$STARVLA_REPO_ROOT" \
  --destination-root "$STARVLA_INTERNAL_CODE_SNAPSHOT_ROOT/colavla_upstream" \
  --clean
```

Then submit/evaluate through `submit_upstream_nuscenes_dlc.py`. The released
`colavla_iter8790.pth` checkpoint may be used only for evaluator sanity; full
training runs must use a training artifact root that does not expose the final
released checkpoint.
