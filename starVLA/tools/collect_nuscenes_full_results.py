"""Collect full nuScenes StarVLA training metrics into one comparison artifact."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.eval.unified_leaderboard import (
    UnifiedEvalRecord,
    pending_nuscenes_planning_record,
    record_from_nuscenes_planning_metrics,
    render_markdown_board,
)
from starVLA.formal_training_plan import FORMAL_TRAINING_PLAN, FormalTrainingPlanEntry

FORMAT_VERSION = "starvla_nuscenes_full_results_v1"


def collect_nuscenes_full_results(
    *,
    run_root: str | Path,
    run_suffix: str = "",
    entries: Sequence[FormalTrainingPlanEntry] = FORMAL_TRAINING_PLAN,
) -> dict[str, Any]:
    """Collect expected full-run metric artifacts into a stable report."""

    root = Path(run_root)
    records: list[UnifiedEvalRecord] = []
    expected_runs = [_expected_run(entry, run_suffix=run_suffix) for entry in entries]
    for entry, run_id in expected_runs:
        artifact_path = root / run_id / entry.metric_artifact
        if artifact_path.exists():
            metrics = _read_metric_artifact(artifact_path)
            original_run_id = metrics.get("run_id")
            if original_run_id and original_run_id != run_id:
                metrics.setdefault("config_run_id", original_run_id)
            metrics["run_id"] = run_id
            metrics.setdefault("framework", entry.framework_name)
            metrics.setdefault("dataset", "nuScenes full trainval")
            records.append(record_from_nuscenes_planning_metrics(metrics, artifact_path=artifact_path))
        else:
            records.append(
                pending_nuscenes_planning_record(
                    framework=entry.framework_name,
                    run_id=run_id,
                    artifact_path=artifact_path,
                    algorithm=entry.framework_name.replace("Compat", " compatibility"),
                )
            )

    rows = [record.to_dict() for record in records]
    return {
        "format": FORMAT_VERSION,
        "run_root": str(root),
        "run_suffix": run_suffix,
        "summary": _summary(rows),
        "paper_alignment": _paper_alignment(rows),
        "rows": rows,
        "claim_boundary": (
            "Rows compare StarVLA-native nuScenes open-loop L2 artifacts only. "
            "They are not official nuScenes collision-rate or leaderboard claims."
        ),
    }


def render_nuscenes_full_results_markdown(report: Mapping[str, Any]) -> str:
    """Render the full nuScenes report as a compact Markdown document."""

    summary = report["summary"]
    lines = [
        "# StarVLA nuScenes Full Results",
        "",
        f"- Expected runs: {summary['expected_runs']}",
        f"- Metrics found: {summary['metrics_found']}",
        f"- Pending runs: {summary['pending_runs']}",
        f"- Best open-loop L2 avg: {_format_best(summary.get('best_l2_avg'))}",
        f"- Collision rate: {report['paper_alignment']['collision_rate']}",
        "",
        "## Leaderboard",
        "",
        render_markdown_board(report["rows"]),
        "",
        "## Claim Boundary",
        "",
        str(report["claim_boundary"]),
    ]
    return "\n".join(lines)


def write_nuscenes_full_results(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
    output_leaderboard_json: str | Path | None = None,
) -> None:
    """Write report and optional leaderboard-only JSON artifacts."""

    if output_json is not None:
        _write_json(Path(output_json), report)
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_nuscenes_full_results_markdown(report) + "\n", encoding="utf-8")
    if output_leaderboard_json is not None:
        _write_json(Path(output_leaderboard_json), report["rows"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--run-suffix", default="")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    parser.add_argument("--output-leaderboard-json")
    args = parser.parse_args(argv)

    report = collect_nuscenes_full_results(run_root=args.run_root, run_suffix=args.run_suffix)
    write_nuscenes_full_results(
        report,
        output_json=args.output_json,
        output_md=args.output_md,
        output_leaderboard_json=args.output_leaderboard_json,
    )
    print(
        json.dumps(
            {
                "best_l2_avg": report["summary"]["best_l2_avg"],
                "metrics_found": report["summary"]["metrics_found"],
                "pending_runs": report["summary"]["pending_runs"],
                "status": "pass" if report["summary"]["metrics_found"] else "pending",
            },
            sort_keys=True,
        )
    )
    return 0


def _expected_run(entry: FormalTrainingPlanEntry, *, run_suffix: str) -> tuple[FormalTrainingPlanEntry, str]:
    suffix = run_suffix.strip()
    run_id = f"{entry.run_id}_{suffix}" if suffix else entry.run_id
    return entry, run_id


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    passed = [row for row in rows if row.get("status") == "pass" and row.get("primary_metric") is not None]
    best = min(passed, key=lambda row: float(row["primary_metric"])) if passed else None
    return {
        "expected_runs": len(rows),
        "metrics_found": len(passed),
        "pending_runs": sum(1 for row in rows if row.get("status") == "pending"),
        "failed_runs": sum(1 for row in rows if row.get("status") == "fail"),
        "best_framework": best.get("framework") if best else None,
        "best_l2_avg": float(best["primary_metric"]) if best else None,
    }


def _paper_alignment(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    metric_rows = [row for row in rows if row.get("status") == "pass"]
    failed_l2_rows = [
        row
        for row in rows
        if row.get("status") == "fail"
        and isinstance(row.get("metrics"), Mapping)
        and isinstance(row["metrics"].get("l2_gate"), Mapping)
        and row["metrics"]["l2_gate"].get("passed") is False
    ]
    collision_rows = [
        row for row in metric_rows if bool(row.get("metrics", {}).get("collision_available"))
    ]
    if rows and len(collision_rows) == len(rows):
        collision_status = "covered_by_future_agent_bev_collision_rate"
    elif collision_rows:
        collision_status = "partially_covered_by_future_agent_bev_collision_rate"
    else:
        collision_status = "unavailable_without_future_agent_occupancy_or_official_evaluator_artifact"
    if failed_l2_rows:
        l2_status = f"failed_l2_gate:{len(failed_l2_rows)}"
    elif metric_rows:
        l2_status = "covered_by_nuscenes_val_planning_metrics"
    else:
        l2_status = "pending"
    return {
        "planning_l2_1s_2s_3s_avg": l2_status,
        "collision_rate": collision_status,
        "official_leaderboard": "not_claimed",
    }


def _read_metric_artifact(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"nuScenes metric artifact must be a JSON object: {path}")
    return dict(payload)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _format_best(value: object) -> str:
    if value is None:
        return "pending"
    return f"{float(value):.6g}"


if __name__ == "__main__":
    raise SystemExit(main())
