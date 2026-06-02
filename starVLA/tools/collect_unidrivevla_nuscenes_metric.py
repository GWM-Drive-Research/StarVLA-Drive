"""Collect UniDriveVLA nuScenes released-checkpoint metrics into one artifact."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_unidrivevla_nuscenes_metric_v1"
TRACKING_BOUNDARY_CLAIM = "tracking_motfix_nonzero_not_paper_comparable"
PLANNING_BOUNDARY_CLAIM = "strict_planning_artifact_exists_bev_parity_missing"

PAPER_BASE_TARGETS = {
    "detection": {"mean_ap": 0.397, "nd_score": 0.434},
    "map": {"mAP_normal": 0.520},
    "planning": {"avg_L2": 0.54, "avg_col": 0.17},
}

DETECTION_KEYS = {
    "mAP": ("mean_ap", None),
    "NDS": ("nd_score", None),
    "mATE": ("trans_err", "tp_errors"),
    "mASE": ("scale_err", "tp_errors"),
    "mAOE": ("orient_err", "tp_errors"),
    "mAVE": ("vel_err", "tp_errors"),
    "mAAE": ("attr_err", "tp_errors"),
}


def parse_detection_eval_log(path: str | Path) -> dict[str, Any]:
    """Parse the compact nuScenes detection summary from an eval log."""

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"UniDriveVLA eval log does not exist: {source}")
    metrics: dict[str, Any] = {"tp_errors": {}}
    pattern = re.compile(r"^(mAP|NDS|mATE|mASE|mAOE|mAVE|mAAE):\s*([-+0-9.eE]+)\s*$")
    for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line.strip())
        if match is None:
            continue
        raw_key, raw_value = match.groups()
        key, parent = DETECTION_KEYS[raw_key]
        value = float(raw_value)
        if parent is None:
            metrics[key] = value
        else:
            metrics[parent][key] = value
    if "mean_ap" not in metrics or "nd_score" not in metrics:
        raise ValueError(f"UniDriveVLA eval log has no mAP/NDS summary: {source}")
    return metrics


def collect_unidrivevla_nuscenes_metric(
    *,
    evidence_summary: str | Path | None = None,
    eval_log: str | Path | None = None,
    finite_scan: str | Path | None = None,
    tracking_metrics: str | Path | None = None,
    map_ret: str | Path | None = None,
    motion_ret: str | Path | None = None,
    planning_ret: str | Path | None = None,
    artifact_origin: str = "upstream_released_stage3_remote_run",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a normalized released-checkpoint nuScenes metric artifact."""

    evidence = _read_optional_json(evidence_summary)
    metrics_from_evidence = _mapping(evidence.get("metrics")) if evidence else {}
    detection = _detection_metrics(metrics_from_evidence, eval_log)
    map_metrics = _map_metrics(map_ret, metrics_from_evidence)
    tracking = _tracking_metrics(tracking_metrics, metrics_from_evidence)
    motion = _motion_metrics(motion_ret, metrics_from_evidence)
    planning = _planning_metrics(planning_ret, metrics_from_evidence)
    finite = _read_optional_json(finite_scan)
    if not finite and evidence:
        finite = _mapping(evidence.get("finite_scan_summary"))

    comparable_surfaces = []
    not_comparable_surfaces = []
    if detection and _within(detection["mean_ap"], PAPER_BASE_TARGETS["detection"]["mean_ap"], tolerance=0.005):
        comparable_surfaces.append("detection")
    elif detection:
        not_comparable_surfaces.append("detection")
    if map_metrics and _within(map_metrics["mAP_normal"], PAPER_BASE_TARGETS["map"]["mAP_normal"], tolerance=0.005):
        comparable_surfaces.append("map")
    elif map_metrics:
        not_comparable_surfaces.append("map")
    if tracking:
        not_comparable_surfaces.append("tracking")
    if planning:
        not_comparable_surfaces.append("planning")

    claim_level = "official_metric_comparable_partial" if comparable_surfaces else "metric_artifact_recorded"
    payload: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "framework": "UniDriveVLACompat",
        "upstream_framework": "UniDriveVLA",
        "dataset": "nuScenes",
        "benchmark": "nuScenes val",
        "artifact_origin": artifact_origin,
        "claim_level": claim_level,
        "claim_boundary": (
            "Released Stage3 checkpoint metric artifact. Detection and map can be "
            "official-metric-comparable when they are within tolerance of the paper Base "
            "targets, but this is not faithful reproduction because 0-1 Stage1/2/3 "
            "training parity and all paper surfaces are not proven."
        ),
        "faithful_reproduction_ready": False,
        "fidelity_audit": {
            "claim_level": claim_level,
            "faithful_reproduction_ready": False,
            "official_metric_comparable_surfaces": comparable_surfaces,
            "not_paper_comparable_surfaces": not_comparable_surfaces,
            "blockers": [
                "tracking_motfix_nonzero_but_not_paper_comparable",
                "strict_planning_artifact_exists_but_bev_planning_parity_missing",
                "0-1_stage1_stage2_stage3_training_parity_not_reviewed",
            ],
        },
        "official_metric_comparable_surfaces": comparable_surfaces,
        "not_paper_comparable_surfaces": not_comparable_surfaces,
        "paper_base_targets": PAPER_BASE_TARGETS,
        "metrics": {
            "detection": _with_detection_delta(detection) if detection else None,
            "tracking": tracking,
            "map": _with_map_delta(map_metrics) if map_metrics else None,
            "motion": motion,
            "planning": _with_planning_delta(planning) if planning else None,
        },
        "finite_scan": finite,
        "source_paths": {
            "evidence_summary": str(evidence_summary) if evidence_summary is not None else "",
            "eval_log": str(eval_log) if eval_log is not None else "",
            "finite_scan": str(finite_scan) if finite_scan is not None else "",
            "tracking_metrics": str(tracking_metrics) if tracking_metrics is not None else "",
            "map_ret": str(map_ret) if map_ret is not None else "",
            "motion_ret": str(motion_ret) if motion_ret is not None else "",
            "planning_ret": str(planning_ret) if planning_ret is not None else "",
        },
        "stage3_eval_job": _mapping(evidence.get("stage3_eval_job")) if evidence else {},
        "upstream_revision": str(evidence.get("upstream_revision", "")) if evidence else "",
    }
    if output_path is not None:
        _write_json(Path(output_path), payload)
    return payload


def _detection_metrics(metrics: Mapping[str, Any], eval_log: str | Path | None) -> dict[str, Any] | None:
    detection = _mapping(metrics.get("detection"))
    if detection:
        return {
            "mean_ap": float(detection["mean_ap"]),
            "nd_score": float(detection["nd_score"]),
            "tp_errors": dict(_mapping(detection.get("tp_errors"))),
        }
    if eval_log is None:
        return None
    return parse_detection_eval_log(eval_log)


def _map_metrics(path: str | Path | None, metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    if path is not None:
        payload = _read_json(path)
        nested = _mapping(payload.get("metrics"))
        return {
            "mAP_normal": float(nested.get("mAP_normal", payload.get("mAP_normal"))),
            "ped_crossing": _optional_float(nested.get("ped_crossing")),
            "divider": _optional_float(nested.get("divider")),
            "boundary": _optional_float(nested.get("boundary")),
            "elapsed_seconds": _optional_float(payload.get("elapsed_seconds")),
            "workers": payload.get("workers"),
        }
    from_evidence = _mapping(metrics.get("map"))
    if not from_evidence or from_evidence.get("mAP_normal") is None:
        return None
    return {"mAP_normal": float(from_evidence["mAP_normal"])}


def _tracking_metrics(path: str | Path | None, metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    payload = _read_optional_json(path) if path is not None else _mapping(metrics.get("tracking"))
    if not payload:
        return None
    amota = _optional_float(payload.get("amota"))
    recall = _optional_float(payload.get("recall"))
    mota = _optional_float(payload.get("mota"))
    tp = _optional_float(payload.get("tp"))
    source_claim = str(payload.get("claim", ""))
    return {
        "amota": amota,
        "amotp": _optional_float(payload.get("amotp")),
        "recall": recall,
        "mota": mota,
        "motp": _optional_float(payload.get("motp")),
        "tp": tp,
        "fp": _optional_float(payload.get("fp")),
        "fn": _optional_float(payload.get("fn")),
        "ids": _optional_float(payload.get("ids")),
        "frag": _optional_float(payload.get("frag")),
        "motfix_required": True,
        "metric_nonzero_after_motfix": _has_nonzero_metric([amota, recall, mota, tp]),
        "paper_comparable": False,
        "paper_comparable_reason": (
            "motfix recovers non-zero tracking metrics, but the compatibility overlay, "
            "runtime contract, and metric deltas have not been reviewed as paper parity"
        ),
        "claim": TRACKING_BOUNDARY_CLAIM,
        "source_claim": source_claim or "tracking_metric_recorded_but_not_paper_comparable",
    }


def _motion_metrics(path: str | Path | None, metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    payload = _read_optional_json(path) if path is not None else _mapping(metrics.get("motion", {}).get("script_ret"))
    return dict(payload) if payload else None


def _planning_metrics(path: str | Path | None, metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    payload = _read_optional_json(path) if path is not None else _mapping(metrics.get("planning", {}).get("script_ret"))
    if not payload:
        return None
    return {
        "L2": _optional_float(payload.get("L2")),
        "obj_col": _optional_float(payload.get("obj_col")),
        "obj_box_col": _optional_float(payload.get("obj_box_col")),
        "surface": "SparseDrive strict 3D-box planning metric; not the full paper BEV planning surface",
        "strict_planning_artifact_exists": True,
        "bev_planning_parity_ready": False,
        "paper_comparable": False,
        "paper_comparable_reason": (
            "strict 3D-box planning artifact exists, but full BEV planning parity is "
            "blocked until the paper planning BEV segmentation artifact is available"
        ),
        "missing_parity_artifacts": [
            "nuScenes planning BEV segmentation PKL required for full paper planning parity"
        ],
        "claim": PLANNING_BOUNDARY_CLAIM,
    }


def _with_detection_delta(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **dict(metrics),
        "delta_vs_paper": {
            "mean_ap": float(metrics["mean_ap"]) - PAPER_BASE_TARGETS["detection"]["mean_ap"],
            "nd_score": float(metrics["nd_score"]) - PAPER_BASE_TARGETS["detection"]["nd_score"],
        },
    }


def _with_map_delta(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **dict(metrics),
        "delta_vs_paper": {
            "mAP_normal": float(metrics["mAP_normal"]) - PAPER_BASE_TARGETS["map"]["mAP_normal"],
        },
    }


def _with_planning_delta(metrics: Mapping[str, Any]) -> dict[str, Any]:
    output = dict(metrics)
    if metrics.get("L2") is not None:
        output["delta_vs_paper"] = {"avg_L2": float(metrics["L2"]) - PAPER_BASE_TARGETS["planning"]["avg_L2"]}
    return output


def _within(value: object, target: float, *, tolerance: float) -> bool:
    try:
        return abs(float(value) - target) <= tolerance
    except (TypeError, ValueError):
        return False


def _read_optional_json(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    return _read_json(path)


def _read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"UniDriveVLA metric artifact does not exist: {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"UniDriveVLA metric artifact must be a JSON object: {source}")
    return payload


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _has_nonzero_metric(values: list[float | None]) -> bool:
    return any(value is not None and abs(value) > 0.0 for value in values)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-summary")
    parser.add_argument("--eval-log")
    parser.add_argument("--finite-scan")
    parser.add_argument("--tracking-metrics")
    parser.add_argument("--map-ret")
    parser.add_argument("--motion-ret")
    parser.add_argument("--planning-ret")
    parser.add_argument("--artifact-origin", default="upstream_released_stage3_remote_run")
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    payload = collect_unidrivevla_nuscenes_metric(
        evidence_summary=args.evidence_summary,
        eval_log=args.eval_log,
        finite_scan=args.finite_scan,
        tracking_metrics=args.tracking_metrics,
        map_ret=args.map_ret,
        motion_ret=args.motion_ret,
        planning_ret=args.planning_ret,
        artifact_origin=args.artifact_origin,
        output_path=args.output,
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
