"""Export planned and verified reproduction artifacts for driving algorithms.

The registry is the input surface for `audit_reproduction_fidelity`. By
default it is conservative: every row is `planned` and `pending_review`, even
though it contains useful pointers to the StarVLA-native smoke config and the
upstream paper/repo reference. A row only counts as faithful reproduction
evidence after an override marks its artifacts verified and its claim approved.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.reproduction_plan import REPRODUCTION_PLAN, ReproductionPlanEntry

FORMAT_VERSION = "starvla_reproduction_artifact_registry_v1"


def build_reproduction_artifact_registry(
    *,
    overrides: Mapping[str, Any] | None = None,
    recipe_root: str = "docs/reproductions",
    metric_root: str = "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics",
) -> dict[str, Any]:
    """Build a planned reproduction artifact registry for every framework."""

    override_rows = _rows_by_framework(overrides)
    rows = [
        _framework_row(
            entry,
            override=override_rows.get(entry.framework_name, {}),
            recipe_root=recipe_root,
            metric_root=metric_root,
        )
        for entry in REPRODUCTION_PLAN
    ]
    return {
        "format": FORMAT_VERSION,
        "summary": {
            "frameworks": len(rows),
            "planned": sum(row["artifact_status"] == "planned" for row in rows),
            "verified": sum(row["artifact_status"] in {"verified", "approved", "locked"} for row in rows),
            "pending_review": sum(row["claim_review_status"] == "pending_review" for row in rows),
            "approved": sum(row["claim_review_status"] in {"approved", "locked"} for row in rows),
        },
        "framework_rows": rows,
        "claim_boundary": (
            "This registry is not a SOTA claim. Planned rows document required evidence only. "
            "A framework can pass faithful reproduction only when artifact_status is verified/approved/locked, "
            "approved_claim_level is official_reproduction, and claim_review_status is approved/locked."
        ),
    }


def render_markdown_registry(registry: Mapping[str, Any]) -> str:
    """Render the registry as Markdown."""

    summary = registry["summary"]
    lines = [
        "# StarVLA-Drive Reproduction Artifact Registry",
        "",
        f"- Frameworks: {summary['frameworks']}",
        f"- Planned: {summary['planned']}",
        f"- Verified: {summary['verified']}",
        f"- Pending review: {summary['pending_review']}",
        f"- Approved: {summary['approved']}",
        "",
        "| Framework | Dataset | Artifact Status | Claim Review | Upstream | Recipe | Metric Artifact |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in registry.get("framework_rows", ()):
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['artifact_status'])}` | "
            f"`{_escape(row['claim_review_status'])}` | "
            f"{_escape(row['upstream_reference_url'])} @ `{_escape(row['upstream_revision'])}` | "
            f"`{_escape(row['recipe_doc'])}` | "
            f"`{_escape(row['official_metric_artifact'])}` |"
        )
    lines.extend(("", "## Claim Boundary", "", str(registry["claim_boundary"])))
    return "\n".join(lines)


def write_reproduction_artifact_registry(
    registry: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write registry JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_registry(registry) + "\n", encoding="utf-8")


def _framework_row(
    entry: ReproductionPlanEntry,
    *,
    override: Mapping[str, Any],
    recipe_root: str,
    metric_root: str,
) -> dict[str, Any]:
    slug = slugify_framework_name(entry.framework_name)
    row = {
        "framework": entry.framework_name,
        "family": entry.family,
        "dataset": entry.dataset,
        "adapter": entry.adapter,
        "upstream_reference_url": entry.upstream_reference_url,
        "upstream_revision": "pending_upstream_revision",
        "recipe_doc": f"{recipe_root}/{slug}.md",
        "config_mapping": entry.smoke_config,
        "checkpoint_or_training_recipe": f"{recipe_root}/{slug}.recipe.json",
        "official_metric_artifact": f"{metric_root}/{slug}.json",
        "license_note": "pending_license_review",
        "artifact_status": "planned",
        "approved_claim_level": entry.claim_level,
        "claim_review_status": "pending_review",
        "metric_gate": entry.public_metric_gate,
        "next_evidence": list(entry.next_evidence),
    }
    return {**row, **{str(key): value for key, value in override.items() if key != "framework"}}


def _rows_by_framework(payload: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        return {}
    rows = payload.get("framework_rows", ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return {}
    return {
        str(row.get("framework", "")): row
        for row in rows
        if isinstance(row, Mapping) and str(row.get("framework", "")).strip()
    }


def slugify_framework_name(value: str) -> str:
    """Return the stable filesystem slug used for reproduction artifacts."""

    output: list[str] = []
    for char in value:
        if char.isalnum():
            output.append(char.lower())
        else:
            output.append("_")
    return "".join(output).strip("_")


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _load_optional_json(path: str | Path | None) -> Mapping[str, Any] | None:
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export StarVLA-Drive reproduction artifact registry.")
    parser.add_argument("--overrides")
    parser.add_argument("--recipe-root", default="docs/reproductions")
    parser.add_argument(
        "--metric-root",
        default="${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics",
    )
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    registry = build_reproduction_artifact_registry(
        overrides=_load_optional_json(args.overrides),
        recipe_root=args.recipe_root,
        metric_root=args.metric_root,
    )
    write_reproduction_artifact_registry(registry, output_json=args.output_json, output_md=args.output_md)
    if not args.output_json and not args.output_md:
        print(json.dumps(registry, indent=2, sort_keys=True))
    else:
        print(json.dumps(registry["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
