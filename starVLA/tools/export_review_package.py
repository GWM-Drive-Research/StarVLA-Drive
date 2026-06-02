"""Export the public-safe StarVLA-Drive review package in one command."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from starVLA.tools.audit_external_vla_sources import (
    build_external_vla_source_audit,
    write_external_vla_source_audit,
)
from starVLA.tools.audit_drive_goal_readiness import (
    build_drive_goal_readiness,
    write_drive_goal_readiness,
)
from starVLA.tools.audit_review_plan_completeness import (
    build_review_plan_completeness,
    write_review_plan_completeness,
)
from starVLA.tools.audit_upstream_reproduction_readiness import (
    build_upstream_reproduction_readiness,
    write_upstream_reproduction_readiness,
)
from starVLA.tools.export_current_review_state import (
    build_current_review_state,
    write_current_review_state,
)
from starVLA.tools.export_execution_runbook import render_execution_runbook
from starVLA.tools.export_latest_source_discovery import (
    build_latest_source_discovery,
    write_latest_source_discovery,
)
from starVLA.tools.export_reproduction_artifact_registry import (
    build_reproduction_artifact_registry,
    write_reproduction_artifact_registry,
)
from starVLA.tools.export_reproduction_matrix import render_reproduction_matrix
from starVLA.tools.export_reproduction_review_dossier import (
    build_reproduction_review_dossier,
    write_reproduction_review_dossier,
)
from starVLA.tools.export_review_acceptance_matrix import render_review_acceptance_matrix
from starVLA.tools.export_review_artifact_index import (
    build_review_artifact_index,
    render_review_artifact_index_json,
    render_review_artifact_index_markdown,
)
from starVLA.tools.export_review_brief import render_review_brief
from starVLA.tools.export_review_checklist import (
    build_review_checklist,
    write_review_checklist,
)
from starVLA.tools.export_review_handoff import render_review_handoff
from starVLA.tools.export_review_master_plan import render_review_master_plan
from starVLA.tools.export_review_plan import render_review_plan
from starVLA.tools.export_training_launch_matrix import (
    build_training_launch_matrix,
    write_training_launch_matrix,
)

FORMAT_VERSION = "starvla_drive_review_package_v1"
DEFAULT_DOCS_DIR = "docs"
DEFAULT_REVIEW_PACKAGE_SUMMARY_JSON_PATH = "docs/starvla_drive_review_package_summary.json"
DEFAULT_REVIEW_PACKAGE_SUMMARY_MD_PATH = "docs/starvla_drive_review_package_summary.md"


@dataclass(frozen=True)
class PackageArtifact:
    """One generated or static artifact in the review package."""

    relative_path: str
    role: str
    generator: str
    required_for_review: bool
    regenerated: bool


GENERATED_ARTIFACTS: tuple[PackageArtifact, ...] = (
    PackageArtifact(
        "starvla_drive_review_package_summary.json",
        "machine-readable one-command package summary",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_package_summary.md",
        "human-readable one-command package summary",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_acceptance_matrix.md",
        "objective-level acceptance matrix",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_artifact_index.json",
        "machine-readable review artifact index",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_artifact_index.md",
        "human-readable review artifact index",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_brief.md",
        "concise current evidence state",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_handoff.md",
        "one-page approval handoff",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_plan.md",
        "reviewer-facing master plan",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_plan.json",
        "machine-readable full review packet payload",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_packet.md",
        "full generated dataset, algorithm, gate, evidence, and traceability packet",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_packet.json",
        "machine-readable full review packet payload",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_checklist.json",
        "machine-readable human review checklist",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_review_checklist.md",
        "human review checklist",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_current_review_state.json",
        "machine-readable current review state",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_current_review_state.md",
        "human-readable current review state",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_plan_completeness.json",
        "machine-readable planning completeness gate",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_plan_completeness.md",
        "human-readable planning completeness gate",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_goal_readiness.json",
        "machine-readable active-goal readiness audit",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_goal_readiness.md",
        "human-readable active-goal readiness audit",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "latest_autodrive_vla_source_discovery.json",
        "machine-readable latest company/university source discovery",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "latest_autodrive_vla_source_discovery.md",
        "human-readable latest company/university source discovery",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "reproduction_matrix.json",
        "structured autonomous-driving reproduction matrix",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "reproduction_matrix.md",
        "human-readable autonomous-driving reproduction matrix",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_training_launch_matrix.json",
        "machine-readable dataset/framework launch matrix",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_training_launch_matrix.md",
        "human-readable dataset/framework launch matrix",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "third_party_vla_sources.json",
        "machine-readable public upstream source audit",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "third_party_vla_sources.md",
        "human-readable public upstream source audit",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "upstream_reproduction_readiness.json",
        "machine-readable faithful-reproduction readiness audit",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "upstream_reproduction_readiness.md",
        "human-readable faithful-reproduction readiness audit",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "reproduction_artifact_registry.json",
        "planned reproduction artifact registry",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "reproductions/reproduction_artifact_registry.json",
        "dossier-local reproduction artifact registry",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "reproductions/reproduction_artifact_registry.md",
        "human-readable dossier-local reproduction artifact registry",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_execution_runbook.md",
        "recommended execution preview",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "starvla_drive_locked_execution_runbook.md",
        "post-lock execution runbook snapshot",
        "python3 -m starVLA.tools.export_review_package",
        False,
        True,
    ),
)

DOSSIER_ARTIFACTS: tuple[PackageArtifact, ...] = (
    PackageArtifact(
        "reproductions/README.md",
        "reproduction dossier index",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "reproductions/reproduction_review_dossier.json",
        "machine-readable reproduction dossier index",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
    PackageArtifact(
        "reproductions/reproduction_artifact_overrides.template.json",
        "conservative override template for future faithful-reproduction review",
        "python3 -m starVLA.tools.export_review_package",
        True,
        True,
    ),
)

STATIC_ARTIFACTS: tuple[PackageArtifact, ...] = (
    PackageArtifact(
        "starvla_drive_review_decisions.md",
        "manual review lock values and reviewer notes",
        "edited by reviewer, not regenerated by package export",
        True,
        False,
    ),
    PackageArtifact(
        "superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md",
        "task-by-task full trainability and algorithm execution plan",
        "maintained as the human-review execution plan",
        True,
        False,
    ),
    PackageArtifact(
        "dwc_ppu_validation.md",
        "DWC/PPU evidence and blocker runbook",
        "maintained from DWC/PPU artifacts; no private paths in committed defaults",
        True,
        False,
    ),
    PackageArtifact(
        "dwc_known_candidate_structure_probe.json",
        "public-safe DWC candidate structure probe",
        "generated from explicit DWC candidate roots",
        True,
        False,
    ),
    PackageArtifact(
        "dwc_known_candidate_structure_probe.md",
        "human-readable DWC candidate structure probe",
        "generated from explicit DWC candidate roots",
        True,
        False,
    ),
    PackageArtifact(
        "p2_dataset_remediation_plan.json",
        "public-safe AV2/KITTI-360 remediation evidence",
        "generated from latest DWC audit artifact",
        True,
        False,
    ),
    PackageArtifact(
        "p2_dataset_remediation_plan.md",
        "human-readable AV2/KITTI-360 remediation plan",
        "generated from latest DWC audit artifact",
        True,
        False,
    ),
)


def export_review_package(
    *,
    docs_dir: str | Path = DEFAULT_DOCS_DIR,
    repo_root: str | Path = ".",
    require_clones: bool = True,
    upstream_max_depth: int = 5,
    upstream_max_files: int = 3000,
    include_dossiers: bool = True,
) -> dict[str, Any]:
    """Write the review package and return its deterministic summary payload."""

    docs_root = Path(docs_dir)
    written_paths: list[str] = []

    def write(relative_path: str, content: str) -> None:
        path = docs_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content + "\n", encoding="utf-8")
        written_paths.append(str(path))

    write("starvla_drive_review_acceptance_matrix.md", render_review_acceptance_matrix())
    write("starvla_drive_review_artifact_index.json", render_review_artifact_index_json())
    write("starvla_drive_review_artifact_index.md", render_review_artifact_index_markdown())
    write("starvla_drive_review_brief.md", render_review_brief())
    write("starvla_drive_review_handoff.md", render_review_handoff())
    write("starvla_drive_review_plan.md", render_review_master_plan())
    write("starvla_drive_review_plan.json", render_review_plan(output_format="json"))
    write("starvla_drive_review_packet.md", render_review_plan(output_format="markdown"))
    write("starvla_drive_review_packet.json", render_review_plan(output_format="json"))
    write_review_checklist(
        output_json=docs_root / "starvla_drive_review_checklist.json",
        output_md=docs_root / "starvla_drive_review_checklist.md",
    )
    written_paths.extend(
        (
            str(docs_root / "starvla_drive_review_checklist.json"),
            str(docs_root / "starvla_drive_review_checklist.md"),
        )
    )
    write_review_plan_completeness(
        output_json=docs_root / "starvla_drive_plan_completeness.json",
        output_md=docs_root / "starvla_drive_plan_completeness.md",
    )
    written_paths.extend(
        (
            str(docs_root / "starvla_drive_plan_completeness.json"),
            str(docs_root / "starvla_drive_plan_completeness.md"),
        )
    )

    latest_source_discovery = build_latest_source_discovery()
    write_latest_source_discovery(
        latest_source_discovery,
        output_json=docs_root / "latest_autodrive_vla_source_discovery.json",
        output_md=docs_root / "latest_autodrive_vla_source_discovery.md",
    )
    written_paths.extend(
        (
            str(docs_root / "latest_autodrive_vla_source_discovery.json"),
            str(docs_root / "latest_autodrive_vla_source_discovery.md"),
        )
    )

    write("reproduction_matrix.json", render_reproduction_matrix(output_format="json"))
    write("reproduction_matrix.md", render_reproduction_matrix(output_format="markdown"))

    launch_matrix = build_training_launch_matrix()
    write_training_launch_matrix(
        launch_matrix,
        output_json=docs_root / "starvla_drive_training_launch_matrix.json",
        output_md=docs_root / "starvla_drive_training_launch_matrix.md",
    )
    written_paths.extend(
        (
            str(docs_root / "starvla_drive_training_launch_matrix.json"),
            str(docs_root / "starvla_drive_training_launch_matrix.md"),
        )
    )

    external_audit = build_external_vla_source_audit(
        repo_root=repo_root,
        require_clones=require_clones,
    )
    write_external_vla_source_audit(
        external_audit,
        output_json=docs_root / "third_party_vla_sources.json",
        output_md=docs_root / "third_party_vla_sources.md",
    )
    written_paths.extend(
        (
            str(docs_root / "third_party_vla_sources.json"),
            str(docs_root / "third_party_vla_sources.md"),
        )
    )

    upstream_readiness = build_upstream_reproduction_readiness(
        repo_root=repo_root,
        max_depth=upstream_max_depth,
        max_files=upstream_max_files,
    )
    write_upstream_reproduction_readiness(
        upstream_readiness,
        output_json=docs_root / "upstream_reproduction_readiness.json",
        output_md=docs_root / "upstream_reproduction_readiness.md",
    )
    written_paths.extend(
        (
            str(docs_root / "upstream_reproduction_readiness.json"),
            str(docs_root / "upstream_reproduction_readiness.md"),
        )
    )

    registry = build_reproduction_artifact_registry()
    write_reproduction_artifact_registry(
        registry,
        output_json=docs_root / "reproduction_artifact_registry.json",
    )
    write_reproduction_artifact_registry(
        registry,
        output_json=docs_root / "reproductions" / "reproduction_artifact_registry.json",
        output_md=docs_root / "reproductions" / "reproduction_artifact_registry.md",
    )
    written_paths.extend(
        (
            str(docs_root / "reproduction_artifact_registry.json"),
            str(docs_root / "reproductions" / "reproduction_artifact_registry.json"),
            str(docs_root / "reproductions" / "reproduction_artifact_registry.md"),
        )
    )

    dossier_result: dict[str, Any] = {}
    if include_dossiers:
        dossier_dir = docs_root / "reproductions"
        dossier = build_reproduction_review_dossier(output_dir=dossier_dir)
        dossier_result = write_reproduction_review_dossier(
            dossier,
            output_dir=dossier_dir,
            output_json=dossier_dir / "reproduction_review_dossier.json",
        )
        written_paths.extend(str(path) for path in _dossier_written_paths(dossier_dir, dossier_result))

    write("starvla_drive_execution_runbook.md", render_execution_runbook(use_recommended_preview=True))
    write("starvla_drive_locked_execution_runbook.md", render_execution_runbook())
    write_current_review_state(
        output_json=docs_root / "starvla_drive_current_review_state.json",
        output_md=docs_root / "starvla_drive_current_review_state.md",
    )
    written_paths.extend(
        (
            str(docs_root / "starvla_drive_current_review_state.json"),
            str(docs_root / "starvla_drive_current_review_state.md"),
        )
    )
    current_review_state = build_current_review_state()
    goal_readiness = build_drive_goal_readiness(review_state=current_review_state)
    write_drive_goal_readiness(
        goal_readiness,
        output_json=docs_root / "starvla_drive_goal_readiness.json",
        output_md=docs_root / "starvla_drive_goal_readiness.md",
    )
    written_paths.extend(
        (
            str(docs_root / "starvla_drive_goal_readiness.json"),
            str(docs_root / "starvla_drive_goal_readiness.md"),
        )
    )

    summary_json_path = docs_root / "starvla_drive_review_package_summary.json"
    summary_md_path = docs_root / "starvla_drive_review_package_summary.md"
    summary_written_paths = (
        *written_paths,
        str(summary_json_path),
        str(summary_md_path),
    )
    summary = build_review_package_summary(
        docs_dir=docs_root,
        repo_root=repo_root,
        require_clones=require_clones,
        upstream_max_depth=upstream_max_depth,
        upstream_max_files=upstream_max_files,
        include_dossiers=include_dossiers,
        external_audit=external_audit,
        upstream_readiness=upstream_readiness,
        latest_source_discovery=latest_source_discovery,
        training_launch_matrix=launch_matrix,
        reproduction_registry=registry,
        dossier_result=dossier_result,
        goal_readiness=goal_readiness,
        written_paths=summary_written_paths,
    )
    summary_json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_md_path.write_text(render_review_package_summary_markdown(summary) + "\n", encoding="utf-8")
    summary = build_review_package_summary(
        docs_dir=docs_root,
        repo_root=repo_root,
        require_clones=require_clones,
        upstream_max_depth=upstream_max_depth,
        upstream_max_files=upstream_max_files,
        include_dossiers=include_dossiers,
        external_audit=external_audit,
        upstream_readiness=upstream_readiness,
        latest_source_discovery=latest_source_discovery,
        training_launch_matrix=launch_matrix,
        reproduction_registry=registry,
        dossier_result=dossier_result,
        goal_readiness=goal_readiness,
        written_paths=summary_written_paths,
    )
    summary_json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_md_path.write_text(render_review_package_summary_markdown(summary) + "\n", encoding="utf-8")
    return summary


def build_review_package_summary(
    *,
    docs_dir: str | Path = DEFAULT_DOCS_DIR,
    repo_root: str | Path = ".",
    require_clones: bool = True,
    upstream_max_depth: int = 5,
    upstream_max_files: int = 3000,
    include_dossiers: bool = True,
    external_audit: Mapping[str, Any] | None = None,
    upstream_readiness: Mapping[str, Any] | None = None,
    latest_source_discovery: Mapping[str, Any] | None = None,
    training_launch_matrix: Mapping[str, Any] | None = None,
    reproduction_registry: Mapping[str, Any] | None = None,
    dossier_result: Mapping[str, Any] | None = None,
    goal_readiness: Mapping[str, Any] | None = None,
    written_paths: Sequence[str] = (),
) -> dict[str, Any]:
    """Build the package summary without writing files."""

    docs_root = Path(docs_dir)
    artifact_index = build_review_artifact_index()
    checklist = build_review_checklist()
    current_state = build_current_review_state()
    goal_readiness = goal_readiness or build_drive_goal_readiness(review_state=current_state)
    plan_completeness = build_review_plan_completeness()
    latest_source_discovery = latest_source_discovery or build_latest_source_discovery()
    training_launch_matrix = training_launch_matrix or build_training_launch_matrix()
    external_audit = external_audit or build_external_vla_source_audit(
        repo_root=repo_root,
        require_clones=require_clones,
    )
    upstream_readiness = upstream_readiness or build_upstream_reproduction_readiness(
        repo_root=repo_root,
        max_depth=upstream_max_depth,
        max_files=upstream_max_files,
    )
    reproduction_registry = reproduction_registry or build_reproduction_artifact_registry()
    dossier_result = dict(dossier_result or {})
    generated_artifacts = _artifact_rows(
        docs_root,
        GENERATED_ARTIFACTS + (DOSSIER_ARTIFACTS if include_dossiers else ()),
    )
    static_artifacts = _artifact_rows(docs_root, STATIC_ARTIFACTS)
    status = _package_status(
        plan_completeness=plan_completeness,
        latest_source_discovery=latest_source_discovery,
        external_audit=external_audit,
    )
    return {
        "format": FORMAT_VERSION,
        "status": status,
        "counts": {
            **checklist["counts"],
            "review_artifacts": len(artifact_index["review_artifacts"]),
            "generated_package_artifacts": len(generated_artifacts),
            "static_review_artifacts": len(static_artifacts),
            "package_artifact_paths": len(generated_artifacts),
            "external_clones_present": external_audit["summary"]["clones_present"],
            "external_clones_missing": external_audit["summary"]["clones_missing"],
            "upstream_faithful_candidates": upstream_readiness["summary"]["faithful_candidates"],
            "upstream_partial_candidates": upstream_readiness["summary"]["partial_candidates"],
            "reproduction_registry_frameworks": reproduction_registry["summary"]["frameworks"],
            "dossier_framework_docs": _dossier_framework_doc_count(
                docs_root,
                dossier_result=dossier_result,
            ),
            "goal_blocking_items": len(goal_readiness["blocking_items"]),
        },
        "review_status": current_state["review_status"],
        "goal_readiness_status": goal_readiness["overall_status"],
        "plan_completeness_status": plan_completeness["status"],
        "latest_source_discovery_status": latest_source_discovery["status"],
        "external_source_status": external_audit["status"],
        "upstream_readiness_status": upstream_readiness["status"],
        "training_launch_summary": training_launch_matrix["summary"],
        "generated_artifacts": generated_artifacts,
        "static_artifacts": static_artifacts,
        "package_artifact_paths": [row["path"] for row in generated_artifacts],
        "validation_commands": [
            "python3 -m starVLA.tools.export_review_package",
            "python3 -m starVLA.tools.validate_review_plan --require-lock",
            "python3 -m starVLA.tools.resolve_implementation_plan",
            "python3 -m starVLA.tools.audit_drive_goal_readiness",
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest discover tests",
        ],
        "claim_boundary": [
            "This package is a review synchronization artifact, not a SOTA claim.",
            "Public fixture trainability, DWC real trainability, official metric comparability, and faithful reproduction stay separate.",
            "DWC-derived remediation artifacts are indexed but not regenerated unless their private input artifacts are supplied to the dedicated tools.",
        ],
    }


def render_review_package_summary_json() -> str:
    """Render the default package summary as JSON."""

    return json.dumps(build_review_package_summary(), indent=2, sort_keys=True)


def render_review_package_summary_markdown(payload: Mapping[str, Any] | None = None) -> str:
    """Render a package summary payload as Markdown."""

    summary = payload or build_review_package_summary()
    counts = summary["counts"]
    generated_rows = "\n".join(_artifact_markdown_row(row) for row in summary["generated_artifacts"])
    static_rows = "\n".join(_artifact_markdown_row(row) for row in summary["static_artifacts"])
    commands = "\n".join(str(command) for command in summary["validation_commands"])
    boundaries = "\n".join(f"- {item}" for item in summary["claim_boundary"])
    return "\n\n".join(
        (
            "# StarVLA-Drive Review Package Summary",
            "This file is generated by `python3 -m starVLA.tools.export_review_package`. "
            "It records which public-safe review artifacts were refreshed together.",
            "## Status\n\n"
            f"- Package status: `{summary['status']}`\n"
            f"- Review ready: `{str(summary['review_status']['review_ready']).lower()}`\n"
            f"- Implementation locked: `{str(summary['review_status']['implementation_locked']).lower()}`\n"
            f"- Next action: `{summary['review_status']['next_action']}`\n"
            f"- Goal readiness: `{summary['goal_readiness_status']}`\n"
            f"- Plan completeness: `{summary['plan_completeness_status']}`\n"
            f"- Latest source discovery: `{summary['latest_source_discovery_status']}`\n"
            f"- External source audit: `{summary['external_source_status']}`",
            "## Counts\n\n"
            f"- Planned frameworks: `{counts['planned_frameworks']}`\n"
            f"- Ready algorithm rows: `{counts['ready_algorithm_rows']}/{counts['planned_frameworks']}`\n"
            f"- Public VLA/WMA source rows: `{counts['public_source_rows']}`\n"
            f"- Pending no-public-code rows: `{counts['pending_no_public_code_rows']}`\n"
            f"- DWC real trainability: `{counts['dwc_real_trainable_frameworks']}/"
            f"{counts['dwc_real_trainable_total']}`\n"
            f"- Faithful SOTA claims: `{counts['faithful_sota_claims']}`\n"
            f"- Generated package artifacts: `{counts['generated_package_artifacts']}`\n"
            f"- Static indexed artifacts: `{counts['static_review_artifacts']}`\n"
            f"- Goal blocking items: `{counts['goal_blocking_items']}`\n"
            f"- Upstream faithful candidates: `{counts['upstream_faithful_candidates']}`\n"
            f"- Upstream partial candidates: `{counts['upstream_partial_candidates']}`",
            "## Generated Artifacts\n\n"
            + "\n".join(
                (
                    "| Path | Role | Required |",
                    "| --- | --- | --- |",
                    generated_rows,
                )
            ),
            "## Static Or DWC-Derived Artifacts\n\n"
            + "\n".join(
                (
                    "| Path | Role | Required |",
                    "| --- | --- | --- |",
                    static_rows,
                )
            ),
            "## Validation Commands\n\n```bash\n" + commands + "\n```",
            "## Claim Boundary\n\n" + boundaries,
        )
    )


def _artifact_rows(docs_root: Path, artifacts: Sequence[PackageArtifact]) -> list[dict[str, Any]]:
    return [
        {
            **asdict(artifact),
            "path": str(docs_root / artifact.relative_path),
            "exists": (docs_root / artifact.relative_path).exists(),
        }
        for artifact in artifacts
    ]


def _artifact_markdown_row(row: Mapping[str, Any]) -> str:
    required = "yes" if row["required_for_review"] else "no"
    return f"| `{row['path']}` | {row['role']} | {required} |"


def _package_status(
    *,
    plan_completeness: Mapping[str, Any],
    latest_source_discovery: Mapping[str, Any],
    external_audit: Mapping[str, Any],
) -> str:
    if (
        plan_completeness.get("status") == "review_ready"
        and latest_source_discovery.get("status") == "pass"
        and external_audit.get("status") == "pass"
    ):
        return "ready_for_review"
    return "needs_attention"


def _dossier_written_paths(dossier_dir: Path, result: Mapping[str, Any]) -> tuple[Path, ...]:
    static_paths = [
        Path(str(result[key]))
        for key in ("index_md", "index_json", "override_template_json")
        if key in result
    ]
    framework_docs = sorted(dossier_dir.glob("*.md"))
    recipe_templates = sorted(dossier_dir.glob("*.recipe.json"))
    return tuple(static_paths + framework_docs + recipe_templates)


def _dossier_framework_doc_count(
    docs_root: Path,
    *,
    dossier_result: Mapping[str, Any],
) -> int:
    if "framework_docs" in dossier_result:
        return int(dossier_result["framework_docs"])
    dossier_dir = docs_root / "reproductions"
    if not dossier_dir.exists():
        return 0
    excluded = {"README.md", "reproduction_artifact_registry.md"}
    return sum(
        1
        for path in dossier_dir.glob("*.md")
        if path.name not in excluded and (dossier_dir / f"{path.stem}.recipe.json").exists()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA-Drive review package.")
    parser.add_argument("--docs-dir", default=DEFAULT_DOCS_DIR)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--no-require-clones", action="store_true")
    parser.add_argument("--upstream-max-depth", type=int, default=5)
    parser.add_argument("--upstream-max-files", type=int, default=3000)
    parser.add_argument("--skip-dossiers", action="store_true")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero when the package summary is not ready_for_review.",
    )
    args = parser.parse_args(argv)

    summary = export_review_package(
        docs_dir=args.docs_dir,
        repo_root=args.repo_root,
        require_clones=not args.no_require_clones,
        upstream_max_depth=args.upstream_max_depth,
        upstream_max_files=args.upstream_max_files,
        include_dossiers=not args.skip_dossiers,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "summary_json": str(Path(args.docs_dir) / "starvla_drive_review_package_summary.json"),
                "summary_md": str(Path(args.docs_dir) / "starvla_drive_review_package_summary.md"),
                **summary["counts"],
            },
            sort_keys=True,
        )
    )
    return 1 if args.strict and summary["status"] != "ready_for_review" else 0


if __name__ == "__main__":
    raise SystemExit(main())
