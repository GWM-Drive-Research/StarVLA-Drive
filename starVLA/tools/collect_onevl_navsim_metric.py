"""Collect OneVL NAVSIM metric evidence into a StarVLA artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from starVLA.eval.navsim_score_artifact import summarize_navsim_score_csv

FORMAT_VERSION = "starvla_onevl_navsim_metric_v1"

STARVLA_OFFICIAL_ORIGIN = "starvla_official_run"
STARVLA_PARALLEL_OFFICIAL_ORIGIN = "starvla_parallel_official_navsim_functions"
STARVLA_PROMOTABLE_ORIGINS = {
    STARVLA_OFFICIAL_ORIGIN,
    STARVLA_PARALLEL_OFFICIAL_ORIGIN,
}
REFERENCE_ORIGINS = {
    "upstream_bundled_sample",
    "upstream_external_run",
}
ARTIFACT_ORIGINS = {*STARVLA_PROMOTABLE_ORIGINS, *REFERENCE_ORIGINS}


def parse_navsim_score_txt(path: str | Path) -> dict[str, Any]:
    """Parse OneVL's compact NAVSIM eval txt sidecar."""

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"OneVL NAVSIM score txt does not exist: {source}")
    lines = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    pdms: float | None = None
    pdms_line: str | None = None
    for line in lines:
        try:
            pdms = float(line)
            pdms_line = line
            break
        except ValueError:
            continue
    if pdms is None:
        raise ValueError(f"OneVL NAVSIM score txt has no standalone float metric: {source}")

    valid_records: int | None = None
    metric_index: int | None = None
    for line in lines:
        if "_" not in line:
            continue
        left, right = line.split("_", 1)
        if left.isdigit() and right.isdigit():
            valid_records = int(left)
            metric_index = int(right)
            break

    return {
        "source_txt": str(source),
        "run_path": lines[0] if lines else "",
        "pdms": pdms,
        "pdms_line": pdms_line,
        "valid_records": valid_records,
        "metric_index": metric_index,
    }


def collect_onevl_navsim_metric(
    *,
    score_csv: str | Path,
    score_txt: str | Path | None = None,
    predictions_json: str | Path | None = None,
    eval_json: str | Path | None = None,
    split: str = "navsim",
    artifact_origin: str = STARVLA_OFFICIAL_ORIGIN,
    min_valid_records: int | None = None,
    output_path: str | Path | None = None,
    upstream_inference_commit: str = "",
    upstream_training_commit: str = "",
) -> dict[str, Any]:
    """Build a OneVL-specific NAVSIM metric artifact.

    Only artifacts from ``starvla_official_run`` can promote the StarVLA row.
    Upstream bundled or external metrics remain reference evidence even when
    their nested NAVSIM scorer output is official.
    """

    if artifact_origin not in ARTIFACT_ORIGINS:
        raise ValueError(f"artifact_origin must be one of: {sorted(ARTIFACT_ORIGINS)}")

    navsim_metrics = summarize_navsim_score_csv(
        score_csv,
        split=split,
        claim_scope="official",
        min_valid_records=min_valid_records,
    )
    promotable = (
        artifact_origin in STARVLA_PROMOTABLE_ORIGINS
        and navsim_metrics.get("metric_scope") == "official_navsim"
        and navsim_metrics.get("claim_scope") == "official"
        and navsim_metrics.get("pdms") is not None
    )
    score_txt_payload = parse_navsim_score_txt(score_txt) if score_txt is not None else None
    pdms = _optional_float(navsim_metrics.get("pdms"))
    txt_pdms = _optional_float(score_txt_payload.get("pdms")) if score_txt_payload is not None else None
    payload: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "framework": "OneVLCompat",
        "upstream_framework": "OneVL",
        "dataset": "NAVSIM/OpenScene",
        "benchmark": "navsim",
        "split": split,
        "artifact_origin": artifact_origin,
        "metric_scope": "official_navsim" if promotable else "onevl_upstream_reference_navsim",
        "claim_scope": "official" if promotable else "reference",
        "claim_boundary": "official_metric_comparable" if promotable else "upstream_metric_reference",
        "starvla_promotable": promotable,
        "primary_metric_name": "pdms",
        "primary_metric": pdms,
        "pdms": pdms,
        "records": int(navsim_metrics.get("records", 0) or 0),
        "valid_records": int(navsim_metrics.get("valid_records", 0) or 0),
        "valid_scenario_records": int(navsim_metrics.get("valid_scenario_records", 0) or 0),
        "score_mean": navsim_metrics.get("score_mean"),
        "pdms_source": navsim_metrics.get("pdms_source"),
        "navsim_metrics": navsim_metrics,
        "source_paths": {
            "score_csv": str(score_csv),
            "score_txt": str(score_txt) if score_txt is not None else "",
            "predictions_json": str(predictions_json) if predictions_json is not None else "",
            "eval_json": str(eval_json) if eval_json is not None else "",
        },
        "source_contract": {
            "inference_repo": "https://github.com/xiaomi-research/onevl",
            "training_repo": "https://github.com/GeorgeLuImmortal/OneVL_training",
            "inference_commit": upstream_inference_commit,
            "training_commit": upstream_training_commit,
        },
        "claim_note": (
            "Promotable only when this artifact is produced by a StarVLA-run OneVL "
            "checkpoint through the official NAVSIM evaluator functions."
        ),
    }
    if score_txt_payload is not None:
        payload["upstream_score_txt"] = score_txt_payload
        payload["upstream_reported_pdms"] = txt_pdms
        if pdms is not None and txt_pdms is not None:
            payload["metric_delta_vs_txt"] = pdms - txt_pdms
    if predictions_json is not None:
        payload["prediction_records"] = _json_record_count(Path(predictions_json), key="predictions")
    if eval_json is not None:
        payload["eval_prediction_records"] = _json_record_count(Path(eval_json), key="predictions")
    if output_path is not None:
        _write_json(Path(output_path), payload)
    return payload


def _json_record_count(path: Path, *, key: str) -> int:
    if not path.exists():
        raise FileNotFoundError(f"OneVL evidence JSON does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict) and isinstance(payload.get(key), list):
        return len(payload[key])
    return 0


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect OneVL NAVSIM metric evidence.")
    parser.add_argument("score_csv")
    parser.add_argument("--score-txt")
    parser.add_argument("--predictions-json")
    parser.add_argument("--eval-json")
    parser.add_argument("--split", default="navsim")
    parser.add_argument("--artifact-origin", choices=sorted(ARTIFACT_ORIGINS), default=STARVLA_OFFICIAL_ORIGIN)
    parser.add_argument("--min-valid-records", type=int)
    parser.add_argument("--upstream-inference-commit", default="")
    parser.add_argument("--upstream-training-commit", default="")
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    payload = collect_onevl_navsim_metric(
        score_csv=args.score_csv,
        score_txt=args.score_txt,
        predictions_json=args.predictions_json,
        eval_json=args.eval_json,
        split=args.split,
        artifact_origin=args.artifact_origin,
        min_valid_records=args.min_valid_records,
        output_path=args.output,
        upstream_inference_commit=args.upstream_inference_commit,
        upstream_training_commit=args.upstream_training_commit,
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
