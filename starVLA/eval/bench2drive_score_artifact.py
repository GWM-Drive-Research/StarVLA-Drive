"""Normalize Bench2Drive closed-loop score JSON into StarVLA metrics JSON."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_bench2drive_score_artifact_v1"
BENCH2DRIVE_MIN_OFFICIAL_ROUTES = 1

_SUMMARY_KEYS = ("summary", "overall", "global", "metrics", "scores", "result", "results")
_DRIVING_SCORE_KEYS = ("driving_score", "closed_loop_driving_score", "driving score", "score")
_ROUTE_COMPLETION_KEYS = ("route_completion", "route_completion_score", "route completion", "rc")
_INFRACTION_SCORE_KEYS = ("infraction_score", "infraction_penalty", "infraction score", "is")
_SUCCESS_RATE_KEYS = ("success_rate", "success rate", "route_success_rate")
_ROUTE_COUNT_KEYS = ("routes", "route_count", "num_routes", "records", "num_records", "scenarios")


def summarize_bench2drive_score_json(
    json_path: str | Path,
    *,
    split: str = "unknown",
    claim_scope: str = "smoke",
    max_routes: int | None = None,
    min_routes: int | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Summarize a Bench2Drive/CARLA closed-loop score into a claim artifact.

    `claim_scope="smoke"` keeps capped or local-route checks out of official
    promotion. Use `claim_scope="official"` only for a benchmark runtime output
    that should be eligible for the official Bench2Drive gate.
    """

    if claim_scope not in {"smoke", "official"}:
        raise ValueError("claim_scope must be one of: smoke, official")
    if claim_scope == "official" and max_routes is not None:
        raise ValueError("official Bench2Drive score artifacts must not set max_routes")

    source = Path(json_path)
    payload = _read_json_object(source)
    driving_score = _required_float(payload, _DRIVING_SCORE_KEYS, "driving_score")
    route_completion = _required_float(payload, _ROUTE_COMPLETION_KEYS, "route_completion")
    infraction_score = _required_float(payload, _INFRACTION_SCORE_KEYS, "infraction_score")
    routes = _route_count(payload, max_routes=max_routes)
    official_min_routes = int(min_routes) if min_routes is not None else BENCH2DRIVE_MIN_OFFICIAL_ROUTES
    if claim_scope == "official" and routes < official_min_routes:
        raise ValueError(
            "Bench2Drive official score artifact has too few routes: "
            f"{routes} < {official_min_routes}"
        )

    metrics: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "benchmark": "bench2drive",
        "metric_scope": (
            "official_bench2drive_closed_loop"
            if claim_scope == "official"
            else "official_bench2drive_closed_loop_smoke"
        ),
        "claim_scope": claim_scope,
        "split": split,
        "source_format": "bench2drive_carla_closed_loop_json",
        "source_json": str(source),
        "records": routes,
        "routes": routes,
        "driving_score": driving_score,
        "route_completion": route_completion,
        "infraction_score": infraction_score,
    }
    success_rate = _optional_float(payload, _SUCCESS_RATE_KEYS)
    if success_rate is not None:
        metrics["success_rate"] = success_rate
    if max_routes is not None:
        metrics["max_routes"] = int(max_routes)
    if claim_scope == "official":
        metrics["official_min_routes"] = official_min_routes
    if output_path is not None:
        _write_json(Path(output_path), metrics)
    return metrics


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Bench2Drive score JSON does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Bench2Drive score JSON is invalid: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Bench2Drive score JSON must be an object: {path}")
    return payload


def _required_float(payload: Mapping[str, Any], aliases: Sequence[str], label: str) -> float:
    value = _optional_float(payload, aliases)
    if value is None:
        expected = ", ".join(aliases)
        raise ValueError(f"Bench2Drive score JSON is missing `{label}`; expected one of: {expected}")
    return value


def _optional_float(payload: Mapping[str, Any], aliases: Sequence[str]) -> float | None:
    raw = _find_value(payload, aliases)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        expected = ", ".join(aliases)
        raise ValueError(f"Bench2Drive score JSON field must be numeric for one of: {expected}") from exc


def _route_count(payload: Mapping[str, Any], *, max_routes: int | None) -> int:
    raw = _find_value(payload, _ROUTE_COUNT_KEYS)
    if raw is None:
        if max_routes is not None:
            return int(max_routes)
        raise ValueError("Bench2Drive score JSON is missing route count; expected routes or records")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Bench2Drive route count must be numeric: {raw!r}") from exc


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
    parser = argparse.ArgumentParser(
        description="Convert Bench2Drive/CARLA closed-loop score JSON to a StarVLA artifact."
    )
    parser.add_argument("json_path")
    parser.add_argument("--split", default="unknown")
    parser.add_argument("--claim-scope", choices=("smoke", "official"), default="smoke")
    parser.add_argument("--max-routes", type=int)
    parser.add_argument("--min-routes", type=int)
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    payload = summarize_bench2drive_score_json(
        args.json_path,
        split=args.split,
        claim_scope=args.claim_scope,
        max_routes=args.max_routes,
        min_routes=args.min_routes,
        output_path=args.output,
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
