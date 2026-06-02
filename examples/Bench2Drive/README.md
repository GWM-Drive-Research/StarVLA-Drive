# Bench2Drive Smoke Fixture

This folder contains the public Bench2Drive smoke path for the native StarVLA
autonomous-driving manifest contract.

```bash
python3 -m starVLA.tools.validate_manifest examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl
```

To build a tiny manifest from a local Bench2Drive route archive:

```bash
python3 -m starVLA.tools.build_bench2drive_manifest \
  --archive "${BENCH2DRIVE_ROUTE_ARCHIVE}" \
  --output-dir "${STARVLA_OUTPUT_DIR}/bench2drive-route" \
  --action-horizon 3 \
  --action-dim 6 \
  --limit 2 \
  --overwrite
```

The generated output is the normal StarVLA canonical format:

```text
bench2drive-route/
  manifest.jsonl
  windows/*.json
  images/*.jpg
```
