"""Export a reviewer-facing StarVLA-Drive approval checklist."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from starVLA.roadmap_plan import review_decision_impacts
from starVLA.tools.export_review_artifact_index import build_review_artifact_index
from starVLA.tools.export_training_launch_matrix import build_training_launch_matrix

FORMAT_VERSION = "starvla_drive_review_checklist_v1"
DEFAULT_REVIEW_CHECKLIST_JSON_PATH = "docs/starvla_drive_review_checklist.json"
DEFAULT_REVIEW_CHECKLIST_MD_PATH = "docs/starvla_drive_review_checklist.md"


def build_review_checklist() -> dict[str, Any]:
    """Return the current human-review checklist payload."""

    artifact_index = build_review_artifact_index()
    launch_matrix = build_training_launch_matrix()
    counts = artifact_index["counts"]
    blockers = tuple(artifact_index["current_blockers"])
    return {
        "format": FORMAT_VERSION,
        "status": "ready_for_review",
        "counts": {
            "planned_frameworks": counts["planned_trainable_frameworks"],
            "ready_algorithm_rows": launch_matrix["summary"]["ready_algorithm_rows"],
            "public_dataset_fixture_families": counts["public_dataset_families"],
            "public_source_rows": counts["public_source_rows"],
            "pending_no_public_code_rows": counts["pending_no_public_code_rows"],
            "dwc_real_trainable_frameworks": counts["dwc_real_trainable_frameworks"],
            "dwc_real_trainable_total": counts["dwc_real_trainable_total"],
            "dwc_trajectory_ready_datasets": launch_matrix["summary"]["dwc_trajectory_ready_datasets"],
            "dwc_trajectory_blocked_datasets": launch_matrix["summary"]["dwc_trajectory_blocked_datasets"],
            "faithful_sota_claims": counts["faithful_sota_claims"],
        },
        "decision_locks": [
            {
                "key": impact.key,
                "recommended_value": impact.recommended_value,
                "alternatives": list(impact.alternatives),
                "implementation_effect": impact.implementation_effect,
                "change_cost": impact.change_cost,
            }
            for impact in review_decision_impacts()
        ],
        "review_items": _review_items(blockers),
        "remaining_blockers": list(blockers),
        "non_claims": [
            "Public fixture trainability is not DWC real-data trainability.",
            "DWC finite-loss trainability is not an official benchmark metric.",
            "Cloned third_party source is not faithful reproduction.",
            "Faithful SOTA claims require upstream recipe, checkpoint/config mapping, license note, and official metrics.",
        ],
        "approval_files": [
            "docs/starvla_drive_review_decisions.md",
            "docs/starvla_drive_review_handoff.md",
            "docs/starvla_drive_review_plan.md",
            "docs/starvla_drive_review_packet.md",
            "docs/starvla_drive_execution_runbook.md",
        ],
        "validation_commands": [
            "python3 -m starVLA.tools.export_review_package",
            "python3 -m starVLA.tools.validate_review_plan --require-lock",
            "python3 -m starVLA.tools.resolve_implementation_plan",
            "KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest discover tests",
        ],
    }


def render_review_checklist_json() -> str:
    return json.dumps(build_review_checklist(), indent=2, sort_keys=True)


def render_review_checklist_markdown() -> str:
    payload = build_review_checklist()
    counts = payload["counts"]
    decision_rows = "\n".join(_decision_row(row) for row in payload["decision_locks"])
    review_items = "\n".join(_review_item_section(item) for item in payload["review_items"])
    blockers = "\n".join(f"- {blocker}" for blocker in payload["remaining_blockers"])
    non_claims = "\n".join(f"- {non_claim}" for non_claim in payload["non_claims"])
    approval_files = "\n".join(f"- `{path}`" for path in payload["approval_files"])
    commands = "\n".join(payload["validation_commands"])
    return "\n\n".join(
        (
            "# StarVLA-Drive Human Review Checklist",
            "This checklist is generated from the current review plans. Tick an item only after inspecting "
            "the listed evidence. Approval moves the plan into broad execution; it is not a faithful SOTA "
            "or official benchmark claim.",
            "## Current Counts\n\n"
            f"- Planned frameworks: `{counts['planned_frameworks']}`\n"
            f"- Ready algorithm rows: `{counts['ready_algorithm_rows']}/{counts['planned_frameworks']}`\n"
            f"- Public dataset fixture families: `{counts['public_dataset_fixture_families']}`\n"
            f"- Public VLA/WMA source rows: `{counts['public_source_rows']}`\n"
            f"- Pending no-public-code rows: `{counts['pending_no_public_code_rows']}`\n"
            f"- DWC real trainability: `{counts['dwc_real_trainable_frameworks']}/"
            f"{counts['dwc_real_trainable_total']}`\n"
            f"- DWC trajectory-action ready datasets: `{counts['dwc_trajectory_ready_datasets']}`\n"
            f"- DWC trajectory-action blocked datasets: `{counts['dwc_trajectory_blocked_datasets']}`\n"
            f"- Faithful SOTA claims: `{counts['faithful_sota_claims']}`",
            "## Decision Locks To Review\n\n"
            + "\n".join(
                (
                    "| Decision | Recommended | Alternatives | Effect | Cost If Changed |",
                    "| --- | --- | --- | --- | --- |",
                    decision_rows,
                )
            ),
            "## Checklist\n\n" + review_items,
            "## Remaining Blockers\n\n" + blockers,
            "## Non-Claims\n\n" + non_claims,
            "## Approval Files\n\n" + approval_files,
            "## Validation Commands\n\n```bash\n" + commands + "\n```",
        )
    )


def write_review_checklist(*, output_json: str | Path, output_md: str | Path) -> None:
    json_path = Path(output_json)
    md_path = Path(output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(render_review_checklist_json() + "\n", encoding="utf-8")
    md_path.write_text(render_review_checklist_markdown() + "\n", encoding="utf-8")


def _review_items(blockers: Sequence[str]) -> list[dict[str, Any]]:
    return [
        _item(
            "native_layout",
            "Approve native autonomous-driving layout under `starVLA/` without a `domains/` wrapper.",
            (
                "docs/starvla_drive_review_plan.md",
                "docs/starvla_drive_review_packet.md",
                "starVLA/native_layout_plan.py",
            ),
            "Reject if new runtime code routes driving through `domains/` or `starVLA/driving/`.",
        ),
        _item(
            "dataset_trainability",
            "Approve the dataset trainability plan for NAVSIM, nuScenes, Waymo E2E, Bench2Drive, AV2, nuPlan, KITTI-360, and PandaSet.",
            (
                "docs/starvla_drive_training_launch_matrix.md",
                "docs/starvla_drive_current_review_state.md",
                "starVLA/dataset_plan.py",
                "starVLA/tools/run_trainability_smoke.py",
            ),
            "Approve with visible blockers: AV2 and KITTI-360 still need standard trajectory-action roots.",
        ),
        _item(
            "latest_source_gate",
            "Approve the 27-row latest public-source DWC gate covering NAVSIM, nuScenes, Bench2Drive, nuPlan, and KITTI-360.",
            (
                "docs/dwc_ppu_validation.md",
                "docs/starvla_drive_execution_runbook.md",
                "starVLA/tools/run_latest_public_source_dwc_gate.py",
            ),
            "Public-fixture execution is review smoke only; real DWC evidence still excludes pending blockers.",
        ),
        _item(
            "algorithm_scope",
            "Approve the 82-row VLA/WMA/planner algorithm matrix and source-only treatment for non-executable repos.",
            (
                "docs/reproduction_matrix.md",
                "docs/latest_autodrive_vla_source_discovery.md",
                "docs/upstream_reproduction_readiness.md",
                "starVLA/reproduction_plan.py",
                "starVLA/algorithm_execution_plan.py",
            ),
            "Compatibility rows are not faithful reproductions until recipes, checkpoints/configs, licenses, and official metrics are reviewed.",
        ),
        _item(
            "official_metrics",
            "Approve the official metric boundary for NAVSIM PDMS/EPDMS, Waymo RFS/export, and Bench2Drive CARLA.",
            (
                "docs/starvla_drive_review_artifact_index.md",
                "docs/starvla_drive_plan_completeness.md",
                "starVLA/eval/official_benchmark_gates.py",
            ),
            "Do not approve SOTA claims while official blockers remain: " + "; ".join(blockers),
        ),
        _item(
            "public_hygiene",
            "Approve public-source hygiene: no private roots in committed defaults, py123d optional, datasets external.",
            (
                "AGENTS.md",
                "docs/dataset_adapters.md",
                "docs/dwc_ppu_validation.md",
                "docs/third_party_vla_sources.md",
            ),
            "Reject if generated manifests, downloaded datasets, credentials, or concrete DWC/CPFS paths are committed.",
        ),
        _item(
            "execution_lock",
            "Approve the six decision locks before broad DWC/PPU execution continues.",
            (
                "docs/starvla_drive_review_decisions.md",
                "docs/starvla_drive_execution_runbook.md",
                "docs/starvla_drive_locked_execution_runbook.md",
            ),
            "Changing a lock is allowed, but the runbook and validation packet must be regenerated afterward.",
        ),
    ]


def _item(
    key: str,
    prompt: str,
    evidence: Sequence[str],
    boundary: str,
) -> dict[str, Any]:
    return {
        "key": key,
        "prompt": prompt,
        "evidence": list(evidence),
        "boundary": boundary,
    }


def _decision_row(row: Mapping[str, Any]) -> str:
    alternatives = "<br>".join(f"`{value}`" for value in row["alternatives"]) or "none"
    return (
        "| "
        f"`{row['key']}` | "
        f"`{row['recommended_value']}` | "
        f"{alternatives} | "
        f"{row['implementation_effect']} | "
        f"{row['change_cost']} |"
    )


def _review_item_section(item: Mapping[str, Any]) -> str:
    evidence = "\n".join(f"  - `{path}`" for path in item["evidence"])
    return "\n".join(
        (
            f"- [ ] `{item['key']}`: {item['prompt']}",
            "  Evidence:",
            evidence,
            f"  Boundary: {item['boundary']}",
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA-Drive human review checklist.")
    parser.add_argument("--output-json", default=DEFAULT_REVIEW_CHECKLIST_JSON_PATH)
    parser.add_argument("--output-md", default=DEFAULT_REVIEW_CHECKLIST_MD_PATH)
    args = parser.parse_args(argv)
    write_review_checklist(output_json=args.output_json, output_md=args.output_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
