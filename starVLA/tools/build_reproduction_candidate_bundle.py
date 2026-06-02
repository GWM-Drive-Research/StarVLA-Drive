"""Build a verified reproduction candidate bundle for one framework row.

This tool turns a reviewed upstream recipe, metric artifact, license note, and
claim review into the exact artifacts consumed by the registry, strict SOTA
matrix, fidelity audit, and final DWC confirmation gate. It is intentionally
single-row: every algorithm should be promoted only with its own evidence.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, REPRODUCTION_PLAN, ReproductionPlanEntry
from starVLA.tools.audit_reproduction_fidelity import (
    build_reproduction_fidelity_audit,
    write_reproduction_fidelity_audit,
)
from starVLA.tools.confirm_dwc_sota_suite import (
    build_dwc_sota_suite_confirmation,
    write_dwc_sota_suite_confirmation,
)
from starVLA.tools.export_reproduction_artifact_registry import (
    build_reproduction_artifact_registry,
    slugify_framework_name,
    write_reproduction_artifact_registry,
)
from starVLA.tools.export_sota_training_matrix import (
    build_sota_training_matrix,
    write_sota_training_matrix,
)
from starVLA.tools.validate_reproduction_artifact_overrides import (
    build_reproduction_artifact_override_validation,
    write_reproduction_artifact_override_validation,
)

FORMAT_VERSION = "starvla_reproduction_candidate_bundle_v1"
OVERRIDES_FORMAT = "starvla_reproduction_artifact_overrides_v1"
RECIPE_FORMAT = "starvla_reproduction_training_recipe_template_v1"


def build_reproduction_candidate_bundle(
    *,
    framework: str,
    output_dir: str | Path,
    upstream_revision: str,
    recipe_doc: str | Path,
    official_metric_artifact: str | Path,
    license_note: str,
    repo_root: str | Path = ".",
    config_mapping: str | None = None,
    created_at: str | None = None,
    sota_readiness: str | Path | Mapping[str, Any] | None = None,
    launch_environment: str | Path | Mapping[str, Any] | None = None,
    algorithm_promotion: str | Path | Mapping[str, Any] | None = None,
    official_gates: str | Path | Mapping[str, Any] | None = None,
    leaderboard: str | Path | Sequence[Mapping[str, Any]] | None = None,
    goal_readiness: str | Path | Mapping[str, Any] | None = None,
    p2_pretraining_trainability: str | Path | Mapping[str, Any] | None = None,
    output_root: str = "${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}",
    device: str = "cuda_if_available",
) -> dict[str, Any]:
    """Write candidate artifacts and return a summary payload."""

    entry = _entry_for_framework(framework)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    slug = slugify_framework_name(entry.framework_name)
    selected_config = config_mapping or entry.smoke_config
    recipe_path = output / f"{slug}.verified.recipe.json"
    overrides_path = output / f"{slug}.override.json"
    validation_path = output / f"{slug}.override_validation.json"
    validation_md_path = output / f"{slug}.override_validation.md"
    registry_path = output / "reproduction_artifact_registry.json"
    registry_md_path = output / "reproduction_artifact_registry.md"

    recipe = _verified_recipe(
        entry,
        upstream_revision=upstream_revision,
        config_mapping=selected_config,
        official_metric_artifact=official_metric_artifact,
        recipe_path=recipe_path,
        license_note=license_note,
        created_at=created_at,
    )
    overrides = _override_payload(
        entry,
        upstream_revision=upstream_revision,
        recipe_doc=recipe_doc,
        config_mapping=selected_config,
        training_recipe=recipe_path,
        official_metric_artifact=official_metric_artifact,
        license_note=license_note,
        created_at=created_at,
    )
    _write_json(recipe_path, recipe)
    _write_json(overrides_path, overrides)

    validation = build_reproduction_artifact_override_validation(overrides, repo_root=repo_root)
    write_reproduction_artifact_override_validation(
        validation,
        output_json=validation_path,
        output_md=validation_md_path,
    )

    registry = build_reproduction_artifact_registry(overrides=overrides)
    write_reproduction_artifact_registry(registry, output_json=registry_path, output_md=registry_md_path)

    artifacts: dict[str, str] = {
        "training_recipe": str(recipe_path),
        "overrides_json": str(overrides_path),
        "override_validation_json": str(validation_path),
        "override_validation_md": str(validation_md_path),
        "artifact_registry_json": str(registry_path),
        "artifact_registry_md": str(registry_md_path),
    }
    optional_reports = _optional_strict_reports(
        output=output,
        registry=registry,
        artifacts=artifacts,
        sota_readiness=sota_readiness,
        launch_environment=launch_environment,
        algorithm_promotion=algorithm_promotion,
        official_gates=official_gates,
        leaderboard=leaderboard,
        goal_readiness=goal_readiness,
        p2_pretraining_trainability=p2_pretraining_trainability,
        output_root=output_root,
        device=device,
    )
    artifacts.update(optional_reports["artifacts"])

    summary = _summary(
        framework=entry.framework_name,
        validation=validation,
        registry=registry,
        optional_reports=optional_reports,
    )
    payload = {
        "format": FORMAT_VERSION,
        "framework": entry.framework_name,
        "dataset": entry.dataset,
        "adapter": entry.adapter,
        "output_dir": str(output),
        "created_at": created_at,
        "artifacts": artifacts,
        "summary": summary,
        "claim_boundary": (
            "This bundle promotes only the named framework row. It does not prove other "
            "planned algorithms are faithful SOTA reproductions."
        ),
    }
    summary_json = output / "candidate_summary.json"
    summary_md = output / "candidate_summary.md"
    _write_json(summary_json, payload)
    summary_md.write_text(render_candidate_summary_markdown(payload), encoding="utf-8")
    payload["artifacts"]["candidate_summary_json"] = str(summary_json)
    payload["artifacts"]["candidate_summary_md"] = str(summary_md)
    _write_json(summary_json, payload)
    return payload


def render_candidate_summary_markdown(payload: Mapping[str, Any]) -> str:
    """Render a compact candidate bundle summary."""

    summary = _mapping(payload.get("summary"))
    lines = [
        "# StarVLA-Drive Reproduction Candidate Bundle",
        "",
        f"- Framework: `{_escape(payload.get('framework', ''))}`",
        f"- Dataset: {_escape(payload.get('dataset', ''))}",
        f"- Ready for registry: {summary.get('ready_for_registry', 0)}",
        f"- Verified registry rows: {summary.get('registry_verified', 0)}",
        f"- Strict SOTA training ready: {summary.get('sota_training_ready', 'not_run')}",
        f"- Faithful reproduction ready: {summary.get('faithful_reproduction_ready', 'not_run')}",
        f"- Confirmation status: `{_escape(summary.get('confirmation_status', 'not_run'))}`",
        "",
        "## Artifacts",
        "",
    ]
    for name, path in _mapping(payload.get("artifacts")).items():
        lines.append(f"- {name}: `{_escape(path)}`")
    lines.extend(("", "## Claim Boundary", "", str(payload.get("claim_boundary", ""))))
    return "\n".join(lines) + "\n"


def _verified_recipe(
    entry: ReproductionPlanEntry,
    *,
    upstream_revision: str,
    config_mapping: str,
    official_metric_artifact: str | Path,
    recipe_path: Path,
    license_note: str,
    created_at: str | None,
) -> dict[str, Any]:
    return {
        "format": RECIPE_FORMAT,
        "framework": entry.framework_name,
        "family": entry.family,
        "dataset": entry.dataset,
        "adapter": entry.adapter,
        "status": "verified",
        "claim_level": OFFICIAL_REPRODUCTION,
        "config_mapping": config_mapping,
        "manifest_path": entry.manifest_path,
        "window_root": entry.window_root,
        "upstream_reference_url": entry.upstream_reference_url,
        "upstream_revision": upstream_revision,
        "official_metric_artifact": str(official_metric_artifact),
        "commands": {
            "public_trainability": (
                "python3 -m starVLA.tools.run_trainability_smoke "
                f"--framework {entry.framework_name}"
            ),
            "official_metric": entry.official_metric_command or "see official_metric_artifact",
        },
        "expected_artifacts": {
            "training_recipe": str(recipe_path),
            "official_metric_artifact": str(official_metric_artifact),
            "license_note": license_note,
        },
        "created_at": created_at,
    }


def _override_payload(
    entry: ReproductionPlanEntry,
    *,
    upstream_revision: str,
    recipe_doc: str | Path,
    config_mapping: str,
    training_recipe: str | Path,
    official_metric_artifact: str | Path,
    license_note: str,
    created_at: str | None,
) -> dict[str, Any]:
    return {
        "format": OVERRIDES_FORMAT,
        "created_at": created_at,
        "framework_rows": [
            {
                "framework": entry.framework_name,
                "upstream_revision": upstream_revision,
                "recipe_doc": str(recipe_doc),
                "config_mapping": config_mapping,
                "checkpoint_or_training_recipe": str(training_recipe),
                "official_metric_artifact": str(official_metric_artifact),
                "license_note": license_note,
                "artifact_status": "verified",
                "approved_claim_level": OFFICIAL_REPRODUCTION,
                "claim_review_status": "approved",
            }
        ],
    }


def _optional_strict_reports(
    *,
    output: Path,
    registry: Mapping[str, Any],
    artifacts: Mapping[str, str],
    sota_readiness: str | Path | Mapping[str, Any] | None,
    launch_environment: str | Path | Mapping[str, Any] | None,
    algorithm_promotion: str | Path | Mapping[str, Any] | None,
    official_gates: str | Path | Mapping[str, Any] | None,
    leaderboard: str | Path | Sequence[Mapping[str, Any]] | None,
    goal_readiness: str | Path | Mapping[str, Any] | None,
    p2_pretraining_trainability: str | Path | Mapping[str, Any] | None,
    output_root: str,
    device: str,
) -> dict[str, Any]:
    output_artifacts: dict[str, str] = {}
    summaries: dict[str, Mapping[str, Any]] = {}
    if sota_readiness is None:
        return {"artifacts": output_artifacts, "summaries": summaries}

    matrix_path = output / "sota_training_matrix.json"
    matrix_md_path = output / "sota_training_matrix.md"
    matrix = build_sota_training_matrix(
        sota_readiness=_read_json_object_or_mapping(sota_readiness),
        launch_environment=_read_optional_json_object_or_mapping(launch_environment),
        algorithm_promotion=_read_optional_json_object_or_mapping(algorithm_promotion),
        artifact_registry=registry,
        output_root=output_root,
        device=device,
    )
    write_sota_training_matrix(matrix, output_json=matrix_path, output_md=matrix_md_path)
    output_artifacts.update(
        {
            "sota_training_matrix_json": str(matrix_path),
            "sota_training_matrix_md": str(matrix_md_path),
        }
    )
    summaries["sota_training_matrix"] = _mapping(matrix.get("summary"))

    official_gates_payload = _read_optional_json_object_or_mapping(official_gates)
    if official_gates_payload is None:
        return {"artifacts": output_artifacts, "summaries": summaries}

    fidelity_path = output / "reproduction_fidelity.json"
    fidelity_md_path = output / "reproduction_fidelity.md"
    fidelity = build_reproduction_fidelity_audit(
        sota_training_matrix=matrix,
        official_gates=official_gates_payload,
        artifact_registry=registry,
    )
    write_reproduction_fidelity_audit(fidelity, output_json=fidelity_path, output_md=fidelity_md_path)
    output_artifacts.update(
        {
            "reproduction_fidelity_json": str(fidelity_path),
            "reproduction_fidelity_md": str(fidelity_md_path),
        }
    )
    summaries["reproduction_fidelity"] = _mapping(fidelity.get("summary"))

    if leaderboard is None:
        return {"artifacts": output_artifacts, "summaries": summaries}

    confirmation_path = output / "dwc_sota_suite_confirmation.json"
    confirmation_md_path = output / "dwc_sota_suite_confirmation.md"
    confirmation = build_dwc_sota_suite_confirmation(
        sota_training_matrix=matrix,
        leaderboard=_read_leaderboard_or_rows(leaderboard),
        official_gates=official_gates_payload,
        reproduction_fidelity=fidelity,
        goal_readiness=_read_optional_json_object_or_mapping(goal_readiness),
        p2_pretraining_trainability=_read_optional_json_object_or_mapping(p2_pretraining_trainability),
    )
    write_dwc_sota_suite_confirmation(confirmation, output_json=confirmation_path, output_md=confirmation_md_path)
    output_artifacts.update(
        {
            "dwc_sota_suite_confirmation_json": str(confirmation_path),
            "dwc_sota_suite_confirmation_md": str(confirmation_md_path),
        }
    )
    summaries["dwc_sota_suite_confirmation"] = _mapping(confirmation.get("summary"))
    summaries["dwc_sota_suite_confirmation_status"] = {"status": str(confirmation.get("status", ""))}
    return {"artifacts": output_artifacts, "summaries": summaries}


def _summary(
    *,
    framework: str,
    validation: Mapping[str, Any],
    registry: Mapping[str, Any],
    optional_reports: Mapping[str, Any],
) -> dict[str, Any]:
    validation_summary = _mapping(validation.get("summary"))
    registry_summary = _mapping(registry.get("summary"))
    report_summaries = _mapping(optional_reports.get("summaries"))
    matrix_summary = _mapping(report_summaries.get("sota_training_matrix"))
    fidelity_summary = _mapping(report_summaries.get("reproduction_fidelity"))
    confirmation_summary = _mapping(report_summaries.get("dwc_sota_suite_confirmation"))
    confirmation_status = _mapping(report_summaries.get("dwc_sota_suite_confirmation_status"))
    return {
        "framework": framework,
        "ready_for_registry": int(validation_summary.get("ready_for_registry", 0) or 0),
        "pending_evidence": int(validation_summary.get("pending_evidence", 0) or 0),
        "registry_verified": int(registry_summary.get("verified", 0) or 0),
        "registry_approved": int(registry_summary.get("approved", 0) or 0),
        "sota_training_ready": matrix_summary.get("sota_training_ready"),
        "official_metric_comparable": matrix_summary.get("official_metric_comparable"),
        "faithful_reproduction_ready": fidelity_summary.get("faithful_reproduction_ready"),
        "confirmation_status": confirmation_status.get("status"),
        "confirmation_standard_sota_training_ready": confirmation_summary.get("standard_sota_training_ready"),
    }


def _entry_for_framework(framework: str) -> ReproductionPlanEntry:
    for entry in REPRODUCTION_PLAN:
        if entry.framework_name == framework:
            return entry
    known = ", ".join(entry.framework_name for entry in REPRODUCTION_PLAN)
    raise ValueError(f"unknown framework {framework!r}; expected one of: {known}")


def _read_json_object_or_mapping(value: str | Path | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    payload = json.loads(Path(value).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object in {value}")
    return payload


def _read_optional_json_object_or_mapping(
    value: str | Path | Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if value is None:
        return None
    return _read_json_object_or_mapping(value)


def _read_leaderboard_or_rows(value: str | Path | Sequence[Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
    if isinstance(value, (str, Path)):
        payload = json.loads(Path(value).read_text(encoding="utf-8"))
    else:
        payload = value
    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes)):
        raise ValueError("leaderboard must be a JSON array")
    return [row for row in payload if isinstance(row, Mapping)]


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a verified reproduction candidate bundle.")
    parser.add_argument("--framework", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--upstream-revision", required=True)
    parser.add_argument("--recipe-doc", required=True)
    parser.add_argument("--official-metric-artifact", required=True)
    parser.add_argument("--license-note", required=True)
    parser.add_argument("--config-mapping")
    parser.add_argument("--created-at")
    parser.add_argument("--sota-readiness")
    parser.add_argument("--launch-environment")
    parser.add_argument("--algorithm-promotion")
    parser.add_argument("--official-gates")
    parser.add_argument("--leaderboard")
    parser.add_argument("--goal-readiness")
    parser.add_argument("--p2-pretraining-trainability")
    parser.add_argument("--output-root", default="${STARVLA_OUTPUT_ROOT:-outputs/starvla_drive}")
    parser.add_argument("--device", default="cuda_if_available")
    args = parser.parse_args(argv)

    bundle = build_reproduction_candidate_bundle(
        framework=args.framework,
        output_dir=args.output_dir,
        repo_root=args.repo_root,
        upstream_revision=args.upstream_revision,
        recipe_doc=args.recipe_doc,
        official_metric_artifact=args.official_metric_artifact,
        license_note=args.license_note,
        config_mapping=args.config_mapping,
        created_at=args.created_at,
        sota_readiness=args.sota_readiness,
        launch_environment=args.launch_environment,
        algorithm_promotion=args.algorithm_promotion,
        official_gates=args.official_gates,
        leaderboard=args.leaderboard,
        goal_readiness=args.goal_readiness,
        p2_pretraining_trainability=args.p2_pretraining_trainability,
        output_root=args.output_root,
        device=args.device,
    )
    print(json.dumps(bundle["summary"], sort_keys=True))
    return 0 if int(bundle["summary"]["ready_for_registry"]) == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
