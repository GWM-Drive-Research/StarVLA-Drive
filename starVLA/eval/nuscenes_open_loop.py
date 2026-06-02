"""nuScenes open-loop debug eval smoke."""

from __future__ import annotations

from pathlib import Path

from starVLA.eval.metrics import open_loop_oracle_metrics


def evaluate_nuscenes_open_loop(manifest_path: str | Path) -> dict[str, object]:
    return {
        "benchmark": "nuscenes",
        "metric_scope": "fixture_open_loop_debug",
        "debug_only": True,
        **open_loop_oracle_metrics(manifest_path),
    }
