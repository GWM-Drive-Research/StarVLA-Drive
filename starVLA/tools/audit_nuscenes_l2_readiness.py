"""Audit whether nuScenes planning L2 beats simple trajectory baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from starVLA.eval.nuscenes_planning_eval import (
    load_manifest_action_arrays,
    planning_l2_baseline_metrics,
    planning_l2_readiness_gate,
)

FORMAT_VERSION = "starvla_nuscenes_l2_readiness_v1"


def audit_nuscenes_l2_readiness(
    *,
    train_manifest: str | Path,
    val_manifest: str | Path,
    metric_artifacts: list[str | Path],
    train_window_root: str | Path | None = None,
    val_window_root: str | Path | None = None,
    min_relative_improvement: float = 0.05,
) -> dict[str, Any]:
    """Return a strict L2 readiness report for one or more metric artifacts."""

    train_targets, train_masks = load_manifest_action_arrays(train_manifest, window_root=train_window_root)
    val_targets, val_masks = load_manifest_action_arrays(val_manifest, window_root=val_window_root)
    baselines = planning_l2_baseline_metrics(
        train_targets=train_targets,
        train_masks=train_masks,
        val_targets=val_targets,
        val_masks=val_masks,
    )
    rows: list[dict[str, Any]] = []
    for artifact in metric_artifacts:
        artifact_path = Path(artifact)
        metrics = _read_json(artifact_path)
        gate = planning_l2_readiness_gate(
            metrics,
            baselines,
            min_relative_improvement=min_relative_improvement,
        )
        rows.append(
            {
                "artifact_path": str(artifact_path),
                "framework": str(metrics.get("framework", "")),
                "run_id": str(metrics.get("run_id", "")),
                "records": int(metrics.get("records", 0) or 0),
                "l2_1s": metrics.get("l2_1s"),
                "l2_2s": metrics.get("l2_2s"),
                "l2_3s": metrics.get("l2_3s"),
                "l2_avg": metrics.get("l2_avg"),
                "gate": gate,
                "status": gate["status"],
            }
        )
    failed = [row for row in rows if row["status"] != "pass"]
    return {
        "format": FORMAT_VERSION,
        "metric": "nuScenes open-loop planning L2",
        "metric_direction": "lower_is_better",
        "claim_boundary": (
            "This gate checks StarVLA open-loop L2 against train-only trajectory baselines. "
            "It is not an official nuScenes collision leaderboard claim."
        ),
        "min_relative_improvement": float(min_relative_improvement),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "baselines": baselines,
        "rows": rows,
        "summary": {
            "total": len(rows),
            "passed": len(rows) - len(failed),
            "failed": len(failed),
            "status": "pass" if not failed and rows else "fail",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--train-window-root")
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--val-window-root")
    parser.add_argument("--metric-artifact", action="append", required=True)
    parser.add_argument("--min-relative-improvement", type=float, default=0.05)
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)

    report = audit_nuscenes_l2_readiness(
        train_manifest=args.train_manifest,
        train_window_root=args.train_window_root,
        val_manifest=args.val_manifest,
        val_window_root=args.val_window_root,
        metric_artifacts=list(args.metric_artifact),
        min_relative_improvement=args.min_relative_improvement,
    )
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"]["status"] == "pass" else 1


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"metric artifact must be a JSON object: {path}")
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
