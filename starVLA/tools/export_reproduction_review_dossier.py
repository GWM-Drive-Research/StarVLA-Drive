"""Export reviewer-facing dossiers for driving algorithm reproductions.

The dossier directory is a public-safe bridge between the implementation plan
and future SOTA claims. It documents exactly which upstream revision, training
recipe, checkpoint, metric artifact, license note, and review approval are still
needed for each framework row.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.reproduction_plan import REPRODUCTION_PLAN, ReproductionPlanEntry
from starVLA.tools.audit_reproduction_fidelity import REQUIRED_ARTIFACT_FIELDS
from starVLA.tools.export_reproduction_artifact_registry import slugify_framework_name
from starVLA.tools.export_training_launch_matrix import build_training_launch_matrix

FORMAT_VERSION = "starvla_reproduction_review_dossier_v1"
OVERRIDES_TEMPLATE_FORMAT = "starvla_reproduction_artifact_overrides_template_v1"
DEFAULT_DOSSIER_DIR = "docs/reproductions"
DEFAULT_METRIC_ROOT = "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}/official_metrics"
REVIEW_FIELDS = ("artifact_status", "approved_claim_level", "claim_review_status")


def build_reproduction_review_dossier(
    *,
    output_dir: str | Path = DEFAULT_DOSSIER_DIR,
    metric_root: str = DEFAULT_METRIC_ROOT,
) -> dict[str, Any]:
    """Build one reproduction review dossier row per planned framework."""

    launch_rows = _launch_rows_by_framework()
    rows = [
        _dossier_row(
            entry,
            output_dir=str(output_dir),
            metric_root=metric_root,
            launch_row=launch_rows.get(entry.framework_name, {}),
        )
        for entry in REPRODUCTION_PLAN
    ]
    return {
        "format": FORMAT_VERSION,
        "summary": {
            "frameworks": len(rows),
            "verified": 0,
            "pending_review": len(rows),
            "required_artifact_fields": len(REQUIRED_ARTIFACT_FIELDS),
        },
        "index_doc": str(Path(output_dir) / "README.md"),
        "override_template": str(Path(output_dir) / "reproduction_artifact_overrides.template.json"),
        "framework_rows": rows,
        "claim_boundary": _claim_boundary(),
    }


def build_reproduction_artifact_overrides_template(
    *,
    output_dir: str | Path = DEFAULT_DOSSIER_DIR,
    metric_root: str = DEFAULT_METRIC_ROOT,
) -> dict[str, Any]:
    """Build a conservative overrides template accepted by the registry tool."""

    rows = [
        _override_row(entry, output_dir=str(output_dir), metric_root=metric_root)
        for entry in REPRODUCTION_PLAN
    ]
    return {
        "format": OVERRIDES_TEMPLATE_FORMAT,
        "summary": {
            "frameworks": len(rows),
            "verified": 0,
            "pending_review": len(rows),
        },
        "framework_rows": rows,
        "claim_boundary": _claim_boundary(),
    }


def write_reproduction_review_dossier(
    dossier: Mapping[str, Any],
    *,
    output_dir: str | Path = DEFAULT_DOSSIER_DIR,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Write dossier index, override template, framework docs, and JSON index."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    index_path = output / "README.md"
    template_path = output / "reproduction_artifact_overrides.template.json"
    index_json_path = Path(output_json) if output_json is not None else output / "reproduction_review_dossier.json"

    rows = [row for row in dossier.get("framework_rows", ()) if isinstance(row, Mapping)]
    template = build_reproduction_artifact_overrides_template(
        output_dir=output_dir,
        metric_root=_metric_root_from_rows(rows),
    )

    index_path.write_text(render_index_markdown(dossier), encoding="utf-8")
    template_path.write_text(json.dumps(template, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    index_json_path.parent.mkdir(parents=True, exist_ok=True)
    index_json_path.write_text(json.dumps(dossier, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    written_docs = 0
    written_recipes = 0
    for row in rows:
        doc_path = output / Path(str(row["dossier_doc"])).name
        doc_path.write_text(render_framework_dossier_markdown(row), encoding="utf-8")
        written_docs += 1
        recipe_path = output / Path(str(row["checkpoint_or_training_recipe"])).name
        recipe_path.write_text(
            json.dumps(render_framework_recipe_template(row), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written_recipes += 1

    return {
        "index_md": str(index_path),
        "index_json": str(index_json_path),
        "override_template_json": str(template_path),
        "framework_docs": written_docs,
        "recipe_templates": written_recipes,
    }


def render_index_markdown(dossier: Mapping[str, Any]) -> str:
    """Render the dossier index as Markdown."""

    summary = dossier["summary"]
    lines = [
        "# StarVLA-Drive Reproduction Review Dossiers",
        "",
        f"- Frameworks: {summary['frameworks']}",
        f"- Verified: {summary['verified']}",
        f"- Pending review: {summary['pending_review']}",
        "",
        "Use `reproduction_artifact_overrides.template.json` as a starting point only. "
        "Rows must stay `planned` and `pending_review` until real training, official metrics, "
        "license review, and claim review are all complete.",
        "",
        "| Framework | Dataset | Family | Dossier | Metric Gate | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in dossier.get("framework_rows", ()):
        if not isinstance(row, Mapping):
            continue
        path = Path(str(row["dossier_doc"])).name
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"{_escape(row['family'])} | "
            f"[{_escape(path)}]({path}) | "
            f"{_escape(row['metric_gate'])} | "
            f"`{_escape(row['claim_review_status'])}` |"
        )
    lines.extend(("", "## Claim Boundary", "", str(dossier["claim_boundary"])))
    return "\n".join(lines) + "\n"


def render_framework_dossier_markdown(row: Mapping[str, Any]) -> str:
    """Render one framework reproduction dossier as Markdown."""

    override = _override_snippet(row)
    lines = [
        f"# {row['framework']} Reproduction Dossier",
        "",
        "## Scope",
        "",
        f"- Family: {row['family']}",
        f"- Dataset: {row['dataset']}",
        f"- Adapter: `{row['adapter']}`",
        f"- StarVLA config: `{row['config_mapping']}`",
        f"- Manifest: `{row['manifest_path']}`",
        f"- Window root: `{row['window_root']}`",
        f"- Recipe template: `{Path(str(row['checkpoint_or_training_recipe'])).name}`",
        f"- Upstream reference: {row['upstream_reference_url']}",
        f"- Current status: {row['current_status']}",
        "",
        "## Required Evidence",
        "",
        _bullet_lines(row["required_artifacts"]),
        "",
        "## Metric Gate",
        "",
        f"- Public metric gate: {row['metric_gate']}",
        f"- Official metric artifact: `{row['official_metric_artifact']}`",
        f"- Official metric command: `{row['official_metric_command']}`",
        "",
        "## Next Evidence",
        "",
        _bullet_lines(row["next_evidence"]),
        "",
        "## Review Fields",
        "",
        _bullet_lines(row["review_fields"]),
        "",
        "## Training Commands",
        "",
        f"- Public trainability: `{row['public_trainability_command']}`",
        f"- DWC trainability: `{row['dwc_trainability_command']}`",
        f"- DWC train: `{row['dwc_train_command']}`",
        "",
        "## Override Snippet",
        "",
        "Keep this snippet conservative until the artifacts are actually verified.",
        "",
        "```json",
        json.dumps(override, indent=2, sort_keys=True),
        "```",
        "",
        "## Claim Boundary",
        "",
        str(row["claim_boundary"]),
        "",
    ]
    return "\n".join(lines)


def render_framework_recipe_template(row: Mapping[str, Any]) -> dict[str, Any]:
    """Render one conservative training recipe template as JSON payload."""

    return {
        "format": "starvla_reproduction_training_recipe_template_v1",
        "framework": row["framework"],
        "dataset": row["dataset"],
        "adapter": row["adapter"],
        "claim_level": row["approved_claim_level"],
        "status": "planned",
        "config_mapping": row["config_mapping"],
        "manifest_path": row["manifest_path"],
        "window_root": row["window_root"],
        "upstream_reference_url": row["upstream_reference_url"],
        "upstream_revision": row["upstream_revision"],
        "commands": {
            "public_train": row["public_train_command"],
            "public_trainability": row["public_trainability_command"],
            "dwc_train": row["dwc_train_command"],
            "dwc_trainability": row["dwc_trainability_command"],
            "official_metric": row["official_metric_command"],
        },
        "expected_artifacts": {
            "checkpoint_or_training_recipe": row["checkpoint_or_training_recipe"],
            "official_metric_artifact": row["official_metric_artifact"],
            "license_note": row["license_note"],
        },
        "next_evidence": row["next_evidence"],
        "claim_boundary": row["claim_boundary"],
    }


def _dossier_row(
    entry: ReproductionPlanEntry,
    *,
    output_dir: str,
    metric_root: str,
    launch_row: Mapping[str, Any],
) -> dict[str, Any]:
    override = _override_row(entry, output_dir=output_dir, metric_root=metric_root)
    return {
        **override,
        "dossier_doc": override["recipe_doc"],
        "family": entry.family,
        "adapter": entry.adapter,
        "dataset": entry.dataset,
        "manifest_path": entry.manifest_path,
        "window_root": entry.window_root,
        "metric_gate": entry.public_metric_gate,
        "upstream_reference_url": entry.upstream_reference_url,
        "official_metric_command": entry.official_metric_command or "pending_official_metric_command",
        "public_train_command": str(launch_row.get("public_train_command", "")),
        "public_trainability_command": str(launch_row.get("public_trainability_command", "")),
        "dwc_train_command": str(launch_row.get("dwc_train_command", "")),
        "dwc_trainability_command": str(launch_row.get("dwc_trainability_command", "")),
        "current_status": entry.current_status,
        "next_evidence": list(entry.next_evidence),
        "required_artifacts": list(REQUIRED_ARTIFACT_FIELDS),
        "review_fields": list(REVIEW_FIELDS),
        "claim_boundary": _claim_boundary(),
    }


def _override_row(entry: ReproductionPlanEntry, *, output_dir: str, metric_root: str) -> dict[str, Any]:
    slug = slugify_framework_name(entry.framework_name)
    return {
        "framework": entry.framework_name,
        "upstream_revision": "pending_upstream_revision",
        "recipe_doc": str(Path(output_dir) / f"{slug}.md"),
        "config_mapping": entry.smoke_config,
        "checkpoint_or_training_recipe": str(Path(output_dir) / f"{slug}.recipe.json"),
        "official_metric_artifact": f"{metric_root}/{slug}.json",
        "license_note": "pending_license_review",
        "artifact_status": "planned",
        "approved_claim_level": entry.claim_level,
        "claim_review_status": "pending_review",
    }


def _override_snippet(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "framework": row["framework"],
        "upstream_revision": row["upstream_revision"],
        "recipe_doc": row["recipe_doc"],
        "config_mapping": row["config_mapping"],
        "checkpoint_or_training_recipe": row["checkpoint_or_training_recipe"],
        "official_metric_artifact": row["official_metric_artifact"],
        "license_note": row["license_note"],
        "artifact_status": row["artifact_status"],
        "approved_claim_level": row["approved_claim_level"],
        "claim_review_status": row["claim_review_status"],
    }


def _metric_root_from_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return DEFAULT_METRIC_ROOT
    artifact = str(rows[0].get("official_metric_artifact", ""))
    marker = "/" + Path(artifact).name
    if artifact.endswith(marker):
        return artifact[: -len(marker)]
    return DEFAULT_METRIC_ROOT


def _launch_rows_by_framework() -> dict[str, Mapping[str, Any]]:
    matrix = build_training_launch_matrix()
    rows = matrix.get("algorithm_rows", ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return {}
    return {
        str(row.get("framework", "")): row
        for row in rows
        if isinstance(row, Mapping) and str(row.get("framework", "")).strip()
    }


def _claim_boundary() -> str:
    return (
        "A dossier row is planning evidence, not a SOTA claim. Promote a row only after the "
        "same framework/config has strict real-data training evidence, a dataset official metric "
        "artifact, a reviewed upstream recipe, a license note, and approved or locked claim review."
    )


def _bullet_lines(values: object) -> str:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        return "- none"
    return "\n".join(f"- `{value}`" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export StarVLA-Drive reproduction review dossiers.")
    parser.add_argument("--output-dir", default=DEFAULT_DOSSIER_DIR)
    parser.add_argument("--metric-root", default=DEFAULT_METRIC_ROOT)
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)

    dossier = build_reproduction_review_dossier(output_dir=args.output_dir, metric_root=args.metric_root)
    artifacts = write_reproduction_review_dossier(
        dossier,
        output_dir=args.output_dir,
        output_json=args.output_json,
    )
    print(json.dumps({"summary": dossier["summary"], "artifacts": artifacts}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
