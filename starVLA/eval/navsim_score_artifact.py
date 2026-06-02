"""Convert NAVSIM official scorer CSV output into StarVLA metrics JSON."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_navsim_score_artifact_v1"
NAVSIM_MIN_OFFICIAL_VALID_RECORDS = 100
_VALID_TRUE = {"1", "true", "yes", "y"}


def summarize_navsim_score_csv(
    csv_path: str | Path,
    *,
    split: str = "unknown",
    claim_scope: str = "smoke",
    max_scenes: int | None = None,
    min_valid_records: int | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Summarize a NAVSIM run_pdm_score CSV into a metrics artifact.

    `claim_scope="smoke"` keeps the artifact out of official PDMS promotion.
    Use `claim_scope="official"` only for full benchmark scoring artifacts.
    """

    if claim_scope not in {"smoke", "official"}:
        raise ValueError("claim_scope must be one of: smoke, official")

    source = Path(csv_path)
    rows = _read_rows(source)
    scenario_rows = [row for row in rows if not _is_summary_row(row)]
    summary_rows = [row for row in rows if _is_summary_row(row)]
    valid_scores = [_score(row, index) for index, row in enumerate(rows) if _valid(row)]
    valid_scenario_scores = [
        _score(row, index)
        for index, row in enumerate(scenario_rows)
        if _valid(row)
    ]
    scoring_scores = valid_scenario_scores or valid_scores
    if not scoring_scores:
        raise ValueError(f"NAVSIM score CSV has no valid score rows: {source}")
    official_min_valid_records = (
        int(min_valid_records)
        if min_valid_records is not None
        else NAVSIM_MIN_OFFICIAL_VALID_RECORDS
    )
    official_valid_records = len(valid_scenario_scores) or len(valid_scores)
    if claim_scope == "official" and official_valid_records < official_min_valid_records:
        raise ValueError(
            "NAVSIM official score artifact has too few valid rows: "
            f"{official_valid_records} < {official_min_valid_records}"
        )

    score_mean = sum(scoring_scores) / len(scoring_scores)
    pdms_value, pdms_source = _official_pdms(rows, score_mean)
    payload: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "benchmark": "navsim",
        "metric_scope": "official_navsim" if claim_scope == "official" else "official_navsim_smoke",
        "claim_scope": claim_scope,
        "split": split,
        "source_format": "navsim_run_pdm_score_csv",
        "source_csv": str(source),
        "records": len(rows),
        "valid_records": len(valid_scores),
        "scenario_records": len(scenario_rows),
        "valid_scenario_records": len(valid_scenario_scores),
        "summary_records": len(summary_rows),
        "invalid_records": len(rows) - len(valid_scores),
        "score_mean": score_mean,
        "score_min": min(scoring_scores),
        "score_max": max(scoring_scores),
    }
    if max_scenes is not None:
        payload["max_scenes"] = int(max_scenes)
    if claim_scope == "official":
        payload["official_min_valid_records"] = official_min_valid_records
        payload["pdms"] = pdms_value
        payload["pdms_source"] = pdms_source
    if output_path is not None:
        _write_json(Path(output_path), payload)
    return payload


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"NAVSIM score CSV does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"NAVSIM score CSV is missing a header: {path}")
        if "score" not in reader.fieldnames:
            raise ValueError(f"NAVSIM score CSV is missing required `score` column: {path}")
        if "valid" not in reader.fieldnames:
            raise ValueError(f"NAVSIM score CSV is missing required `valid` column: {path}")
        return [dict(row) for row in reader]


def _valid(row: dict[str, str]) -> bool:
    return str(row.get("valid", "")).strip().lower() in _VALID_TRUE


def _is_summary_row(row: dict[str, str]) -> bool:
    token = str(row.get("token", "")).strip()
    return token == "average" or token.startswith("extended_pdm_score_")


def _official_pdms(rows: list[dict[str, str]], fallback_score: float) -> tuple[float, str]:
    for index, row in enumerate(rows):
        if str(row.get("token", "")).strip() == "extended_pdm_score_combined" and _valid(row):
            return _score(row, index), "extended_pdm_score_combined"
    for index, row in enumerate(rows):
        if str(row.get("token", "")).strip() == "average":
            return _score(row, index), "average"
    return fallback_score, "score_mean_no_summary_row"


def _score(row: dict[str, str], index: int) -> float:
    raw = row.get("score")
    try:
        return float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"NAVSIM score row {index} has invalid score: {raw!r}") from exc


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert a NAVSIM run_pdm_score CSV to StarVLA metrics JSON.")
    parser.add_argument("csv_path")
    parser.add_argument("--split", default="unknown")
    parser.add_argument("--claim-scope", choices=("smoke", "official"), default="smoke")
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--min-valid-records", type=int)
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    payload = summarize_navsim_score_csv(
        args.csv_path,
        split=args.split,
        claim_scope=args.claim_scope,
        max_scenes=args.max_scenes,
        min_valid_records=args.min_valid_records,
        output_path=args.output,
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
