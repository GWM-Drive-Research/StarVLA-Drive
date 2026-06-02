"""Normalize Waymo E2ED/RFS score JSON into StarVLA metrics JSON."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_waymo_rfs_artifact_v1"
WAYMO_RFS_MIN_OFFICIAL_RECORDS = 1

_SUMMARY_KEYS = ("summary", "overall", "global", "metrics", "scores", "result", "results")
_RFS_KEYS = ("rfs", "RFS", "realism_factor_score", "realism factor score")
_RECORD_KEYS = ("records", "num_records", "scenarios", "scenario_count", "num_scenarios")


def summarize_waymo_rfs_json(
    json_path: str | Path,
    *,
    split: str = "unknown",
    claim_scope: str = "official",
    max_records: int | None = None,
    min_records: int | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Summarize an official Waymo RFS output into a StarVLA artifact.

    Use `claim_scope="smoke"` for local or capped scoring checks. Use
    `claim_scope="official"` only for score JSON produced by the official
    Waymo E2ED/RFS evaluation tooling for the selected split.
    """

    if claim_scope not in {"smoke", "official"}:
        raise ValueError("claim_scope must be one of: smoke, official")
    if claim_scope == "official" and max_records is not None:
        raise ValueError("official Waymo RFS artifacts must not set max_records")

    source = Path(json_path)
    payload = _read_json_object(source)
    rfs = _required_float(payload, _RFS_KEYS, "rfs")
    records = _record_count(payload, max_records=max_records)
    official_min_records = int(min_records) if min_records is not None else WAYMO_RFS_MIN_OFFICIAL_RECORDS
    if claim_scope == "official" and records < official_min_records:
        raise ValueError(f"Waymo official RFS artifact has too few records: {records} < {official_min_records}")

    metrics: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "benchmark": "waymo_e2e",
        "metric_scope": "official_waymo_rfs" if claim_scope == "official" else "official_waymo_rfs_smoke",
        "claim_scope": claim_scope,
        "split": split,
        "source_format": "waymo_e2ed_rfs_json",
        "source_json": str(source),
        "records": records,
        "rfs": rfs,
    }
    if max_records is not None:
        metrics["max_records"] = int(max_records)
    if claim_scope == "official":
        metrics["official_min_records"] = official_min_records
    if output_path is not None:
        _write_json(Path(output_path), metrics)
    return metrics


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Waymo RFS score JSON does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Waymo RFS score JSON is invalid: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Waymo RFS score JSON must be an object: {path}")
    return payload


def _required_float(payload: Mapping[str, Any], aliases: Sequence[str], label: str) -> float:
    value = _optional_float(payload, aliases)
    if value is None:
        expected = ", ".join(aliases)
        raise ValueError(f"Waymo RFS score JSON is missing `{label}`; expected one of: {expected}")
    return value


def _optional_float(payload: Mapping[str, Any], aliases: Sequence[str]) -> float | None:
    raw = _find_value(payload, aliases)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        expected = ", ".join(aliases)
        raise ValueError(f"Waymo RFS score JSON field must be numeric for one of: {expected}") from exc


def _record_count(payload: Mapping[str, Any], *, max_records: int | None) -> int:
    raw = _find_value(payload, _RECORD_KEYS)
    if raw is None:
        if max_records is not None:
            return int(max_records)
        raise ValueError("Waymo RFS score JSON is missing record count; expected records or scenarios")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Waymo RFS record count must be numeric: {raw!r}") from exc


def _find_value(payload: Mapping[str, Any], aliases: Sequence[str]) -> Any:
    normalized = {_normalize_key(key): value for key, value in payload.items()}
    for alias in aliases:
        key = _normalize_key(alias)
        if key in normalized:
            return normalized[key]
    for summary_key in _SUMMARY_KEYS:
        nested = normalized.get(_normalize_key(summary_key))
        if isinstance(nested, Mapping):
            value = _find_value(nested, aliases)
            if value is not None:
                return value
    return None


def _normalize_key(key: Any) -> str:
    return str(key).strip().lower().replace(" ", "_").replace("-", "_")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Waymo E2ED/RFS score JSON to a StarVLA artifact.")
    parser.add_argument("json_path")
    parser.add_argument("--split", default="unknown")
    parser.add_argument("--claim-scope", choices=("smoke", "official"), default="official")
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--min-records", type=int)
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    payload = summarize_waymo_rfs_json(
        args.json_path,
        split=args.split,
        claim_scope=args.claim_scope,
        max_records=args.max_records,
        min_records=args.min_records,
        output_path=args.output,
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
