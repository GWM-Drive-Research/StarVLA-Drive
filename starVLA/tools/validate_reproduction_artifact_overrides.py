"""Validate reproduction artifact overrides before registry/fidelity audits.

This gate protects the SOTA claim path. It accepts planned templates, but only
marks a row `ready_for_registry` when the override points at real recipe,
configuration, official metric, license, upstream revision, and review evidence.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, REPRODUCTION_PLAN
from starVLA.tools.audit_reproduction_fidelity import REQUIRED_ARTIFACT_FIELDS

FORMAT_VERSION = "starvla_reproduction_artifact_override_validation_v1"
APPROVED_REVIEW_STATUSES = {"approved", "locked"}
VERIFIED_ARTIFACT_STATUSES = {"verified", "approved", "locked"}
DATASET_BENCHMARK = {
    "NAVSIM/OpenScene": "navsim",
    "Waymo E2E/WOD-E2E": "waymo_e2e",
    "Bench2Drive": "bench2drive",
    "nuScenes mini": "nuscenes",
}


def build_reproduction_artifact_override_validation(
    overrides: Mapping[str, Any],
    *,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Validate override rows and return reviewer-facing status."""

    root = Path(repo_root)
    plan_by_framework = {entry.framework_name: entry for entry in REPRODUCTION_PLAN}
    rows = [
        _validate_row(row, plan_by_framework=plan_by_framework, repo_root=root)
        for row in _override_rows(overrides)
    ]
    status_counts = Counter(row["verification_status"] for row in rows)
    return {
        "format": FORMAT_VERSION,
        "summary": {
            "frameworks": len(rows),
            "ready_for_registry": status_counts.get("ready_for_registry", 0),
            "pending_evidence": status_counts.get("pending_evidence", 0),
            "blocked_missing_evidence": status_counts.get("blocked_missing_evidence", 0),
            "invalid": status_counts.get("invalid_framework", 0) + status_counts.get("invalid_override", 0),
        },
        "required_artifact_fields": list(REQUIRED_ARTIFACT_FIELDS),
        "framework_rows": rows,
        "claim_boundary": (
            "Only rows with verification_status=ready_for_registry should be used to promote "
            "a framework toward faithful reproduction. Planned or pending rows can stay in the "
            "registry, but they must not be treated as SOTA evidence."
        ),
    }


def render_markdown_validation(report: Mapping[str, Any]) -> str:
    """Render override validation as Markdown."""

    summary = report["summary"]
    lines = [
        "# StarVLA-Drive Reproduction Artifact Override Validation",
        "",
        f"- Frameworks: {summary['frameworks']}",
        f"- Ready for registry: {summary['ready_for_registry']}",
        f"- Pending evidence: {summary['pending_evidence']}",
        f"- Blocked missing evidence: {summary['blocked_missing_evidence']}",
        f"- Invalid: {summary['invalid']}",
        "",
        "| Framework | Dataset | Status | Artifact Status | Claim Review | Blockers |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in report.get("framework_rows", ()):
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['verification_status'])}` | "
            f"`{_escape(row['artifact_status'])}` | "
            f"`{_escape(row['claim_review_status'])}` | "
            f"{_inline_code_list(row['blockers'])} |"
        )
    lines.extend(("", "## Claim Boundary", "", str(report["claim_boundary"])))
    return "\n".join(lines)


def write_reproduction_artifact_override_validation(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write validation JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_validation(report) + "\n", encoding="utf-8")


def _validate_row(
    row: Mapping[str, Any],
    *,
    plan_by_framework: Mapping[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    framework = str(row.get("framework", "")).strip()
    entry = plan_by_framework.get(framework)
    dataset = entry.dataset if entry is not None else str(row.get("dataset", "unknown"))
    blockers: list[str] = []
    if entry is None:
        blockers.append("unknown_framework")
    blockers.extend(_missing_required_fields(row))
    blockers.extend(_placeholder_blockers(row))
    blockers.extend(_review_blockers(row))
    if entry is not None:
        blockers.extend(_file_blockers(row, entry=entry, repo_root=repo_root))
    status = _verification_status(blockers, row)
    return {
        "framework": framework or "missing_framework",
        "dataset": dataset,
        "verification_status": status,
        "artifact_status": str(row.get("artifact_status", "missing")),
        "approved_claim_level": str(row.get("approved_claim_level", "")),
        "claim_review_status": str(row.get("claim_review_status", "missing")),
        "blockers": _dedupe(blockers),
        "artifact_fields": {
            field: str(row.get(field, ""))
            for field in (*REQUIRED_ARTIFACT_FIELDS, "artifact_status", "approved_claim_level", "claim_review_status")
        },
    }


def _missing_required_fields(row: Mapping[str, Any]) -> list[str]:
    return [f"missing_{field}" for field in REQUIRED_ARTIFACT_FIELDS if not str(row.get(field, "")).strip()]


def _placeholder_blockers(row: Mapping[str, Any]) -> list[str]:
    blockers: list[str] = []
    for field in REQUIRED_ARTIFACT_FIELDS:
        value = str(row.get(field, "")).strip().lower()
        if not value:
            continue
        if value.startswith("pending_") or value in {"tbd", "todo", "none"}:
            blockers.append(f"placeholder_{field}")
        if "$" in value:
            blockers.append(f"unresolved_{field}")
    return blockers


def _review_blockers(row: Mapping[str, Any]) -> list[str]:
    blockers: list[str] = []
    artifact_status = str(row.get("artifact_status", "missing"))
    if artifact_status not in VERIFIED_ARTIFACT_STATUSES:
        blockers.append("artifact_status_not_verified")
    if str(row.get("approved_claim_level", "")) != OFFICIAL_REPRODUCTION:
        blockers.append("claim_level_not_official_reproduction")
    if str(row.get("claim_review_status", "missing")) not in APPROVED_REVIEW_STATUSES:
        blockers.append("claim_review_not_approved")
    return blockers


def _file_blockers(row: Mapping[str, Any], *, entry: Any, repo_root: Path) -> list[str]:
    blockers: list[str] = []
    config_path = _resolve_artifact_path(row.get("config_mapping"), repo_root)
    recipe_doc_path = _resolve_artifact_path(row.get("recipe_doc"), repo_root)
    training_recipe_path = _resolve_artifact_path(row.get("checkpoint_or_training_recipe"), repo_root)
    metric_path = _resolve_artifact_path(row.get("official_metric_artifact"), repo_root)
    blockers.extend(_path_exists_blocker(config_path, "config_mapping_file"))
    blockers.extend(_path_exists_blocker(recipe_doc_path, "recipe_doc_file"))
    blockers.extend(_path_exists_blocker(training_recipe_path, "checkpoint_or_training_recipe_file"))
    blockers.extend(_path_exists_blocker(metric_path, "official_metric_artifact_file"))
    if training_recipe_path is not None and training_recipe_path.exists() and training_recipe_path.suffix == ".json":
        blockers.extend(_recipe_json_blockers(training_recipe_path, row))
    if metric_path is not None and metric_path.exists():
        blockers.extend(_metric_json_blockers(metric_path, dataset=entry.dataset))
    return blockers


def _path_exists_blocker(path: Path | None, label: str) -> list[str]:
    if path is None:
        return [f"missing_{label}"]
    if not path.exists():
        return [f"missing_{label}"]
    return []


def _recipe_json_blockers(path: Path, row: Mapping[str, Any]) -> list[str]:
    payload = _read_json_object(path, label="training recipe")
    blockers: list[str] = []
    if str(payload.get("framework", "")) != str(row.get("framework", "")):
        blockers.append("recipe_framework_mismatch")
    if str(payload.get("config_mapping", "")) != str(row.get("config_mapping", "")):
        blockers.append("recipe_config_mapping_mismatch")
    if str(payload.get("status", "planned")) in {"planned", "pending", "template"}:
        blockers.append("recipe_status_not_verified")
    return blockers


def _metric_json_blockers(path: Path, *, dataset: str) -> list[str]:
    payload = _read_json_object(path, label="official metric")
    blockers: list[str] = []
    expected_benchmark = DATASET_BENCHMARK.get(dataset)
    if expected_benchmark is not None and str(payload.get("benchmark", "")) != expected_benchmark:
        blockers.append("metric_benchmark_mismatch")
    if str(payload.get("claim_scope", "")) != "official":
        blockers.append("metric_claim_scope_not_official")
    metric_scope = str(payload.get("metric_scope", ""))
    if metric_scope.endswith("_smoke"):
        blockers.append("metric_scope_is_smoke")
    return blockers


def _verification_status(blockers: Sequence[str], row: Mapping[str, Any]) -> str:
    blocker_set = set(blockers)
    if "unknown_framework" in blocker_set:
        return "invalid_framework"
    if str(row.get("artifact_status", "")) == "planned" or str(row.get("claim_review_status", "")) == "pending_review":
        return "pending_evidence"
    if any(blocker.startswith("missing_") for blocker in blocker_set):
        return "blocked_missing_evidence"
    if not blockers:
        return "ready_for_registry"
    return "blocked_missing_evidence"


def _override_rows(overrides: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    rows = overrides.get("framework_rows", ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return ()
    return tuple(row for row in rows if isinstance(row, Mapping))


def _resolve_artifact_path(value: object, repo_root: Path) -> Path | None:
    raw = str(value or "").strip()
    if not raw or "$" in raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        return path
    return repo_root / path


def _read_json_object(path: Path, *, label: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} JSON is invalid: {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} JSON must be an object: {path}")
    return payload


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def _inline_code_list(values: object) -> str:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _read_json(path: str | Path) -> Mapping[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"override validation input must be a JSON object: {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate StarVLA-Drive reproduction artifact overrides.")
    parser.add_argument("--overrides", required=True)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--require-ready", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    report = build_reproduction_artifact_override_validation(
        _read_json(args.overrides),
        repo_root=args.repo_root,
    )
    write_reproduction_artifact_override_validation(
        report,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    if not args.output_json and not args.output_md:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(json.dumps(report["summary"], sort_keys=True))
    if args.require_ready and report["summary"]["ready_for_registry"] != report["summary"]["frameworks"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
