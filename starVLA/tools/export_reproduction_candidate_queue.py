"""Export the next-action queue for algorithm reproduction candidates."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.reproduction_plan import REPRODUCTION_PLAN, ReproductionPlanEntry
from starVLA.tools.audit_reproduction_fidelity import REQUIRED_ARTIFACT_FIELDS
from starVLA.tools.export_reproduction_artifact_registry import slugify_framework_name

FORMAT_VERSION = "starvla_reproduction_candidate_queue_v1"
VERIFIED_STATUSES = {"verified", "approved", "locked"}
APPROVED_REVIEW_STATUSES = {"approved", "locked"}


def build_reproduction_candidate_queue(
    *,
    sota_training_matrix: Mapping[str, Any],
    artifact_registry: Mapping[str, Any] | None = None,
    official_blockers: Mapping[str, Any] | None = None,
    candidate_root: str = "${STARVLA_REPRODUCTION_CANDIDATES}",
    repo_root: str = "${STARVLA_REPO}",
    readiness_artifact: str = "$STARVLA_DWC_SOTA_READINESS_JSON",
    launch_environment_artifact: str = "$STARVLA_DWC_LAUNCH_ENV_JSON",
    promotion_artifact: str = "$STARVLA_ALGORITHM_PROMOTION_JSON",
    official_gates_artifact: str = "$STARVLA_OFFICIAL_GATES_ARTIFACT",
    leaderboard_artifact: str = "$STARVLA_LEADERBOARD_ARTIFACT",
    goal_readiness_artifact: str = "$STARVLA_GOAL_READINESS_JSON",
    p2_pretraining_artifact: str = "$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY",
) -> dict[str, Any]:
    """Return one review queue row per planned framework."""

    matrix_rows = _rows_by_key(sota_training_matrix, "framework_rows", "framework")
    artifact_rows = _rows_by_key(artifact_registry, "framework_rows", "framework")
    blockers_by_dataset = _official_blockers_by_dataset(official_blockers)
    rows = [
        _framework_row(
            entry,
            matrix_row=matrix_rows.get(entry.framework_name, {}),
            artifact_row=artifact_rows.get(entry.framework_name, {}),
            dataset_blockers=blockers_by_dataset.get(entry.dataset, ()),
            candidate_root=candidate_root,
            repo_root=repo_root,
            readiness_artifact=readiness_artifact,
            launch_environment_artifact=launch_environment_artifact,
            promotion_artifact=promotion_artifact,
            official_gates_artifact=official_gates_artifact,
            leaderboard_artifact=leaderboard_artifact,
            goal_readiness_artifact=goal_readiness_artifact,
            p2_pretraining_artifact=p2_pretraining_artifact,
        )
        for entry in REPRODUCTION_PLAN
    ]
    counts = Counter(str(row["candidate_status"]) for row in rows)
    return {
        "format": FORMAT_VERSION,
        "summary": {
            "frameworks": len(rows),
            "already_verified": counts.get("already_verified", 0),
            "candidate_review_needed": counts.get("candidate_review_needed", 0),
            "official_metric_needed": counts.get("official_metric_needed", 0),
            "transfer_metric_needed": counts.get("transfer_metric_needed", 0),
            "launch_or_trainability_needed": counts.get("launch_or_trainability_needed", 0),
            "no_standard_sota_gate": counts.get("no_standard_sota_gate", 0),
            "blocked_or_unknown": counts.get("blocked_or_unknown", 0),
        },
        "framework_rows": rows,
        "claim_boundary": (
            "This queue is a planner for evidence collection. A row becomes a faithful "
            "reproduction only after build_reproduction_candidate_bundle creates verified "
            "artifacts and the strict matrix plus fidelity audit pass for that row."
        ),
    }


def render_markdown_queue(queue: Mapping[str, Any]) -> str:
    """Render the queue as Markdown."""

    summary = _mapping(queue.get("summary"))
    lines = [
        "# StarVLA-Drive Reproduction Candidate Queue",
        "",
        f"- Frameworks: {summary.get('frameworks', 0)}",
        f"- Already verified: {summary.get('already_verified', 0)}",
        f"- Candidate review needed: {summary.get('candidate_review_needed', 0)}",
        f"- Official metric needed: {summary.get('official_metric_needed', 0)}",
        f"- Transfer metric needed: {summary.get('transfer_metric_needed', 0)}",
        "",
        "| Framework | Dataset | Status | Next Action | Dataset Blockers |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in queue.get("framework_rows", ()):
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['candidate_status'])}` | "
            f"{_escape(row['next_action'])} | "
            f"{_inline_code_list(row['dataset_blockers'])} |"
        )
    lines.extend(("", "## Candidate Commands", ""))
    for row in queue.get("framework_rows", ()):
        if not isinstance(row, Mapping):
            continue
        command = str(row.get("candidate_command", ""))
        if not command:
            continue
        lines.extend((f"### `{row['framework']}`", "", "```bash", command, "```", ""))
    lines.extend(("## Claim Boundary", "", str(queue.get("claim_boundary", ""))))
    return "\n".join(lines)


def write_reproduction_candidate_queue(
    queue: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write queue JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(queue, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_queue(queue) + "\n", encoding="utf-8")


def _framework_row(
    entry: ReproductionPlanEntry,
    *,
    matrix_row: Mapping[str, Any],
    artifact_row: Mapping[str, Any],
    dataset_blockers: Sequence[str],
    candidate_root: str,
    repo_root: str,
    readiness_artifact: str,
    launch_environment_artifact: str,
    promotion_artifact: str,
    official_gates_artifact: str,
    leaderboard_artifact: str,
    goal_readiness_artifact: str,
    p2_pretraining_artifact: str,
) -> dict[str, Any]:
    comparison = str(matrix_row.get("comparison_status", "missing"))
    trainability = str(matrix_row.get("trainability_status", "missing"))
    launch = str(matrix_row.get("dwc_launch_status", "missing"))
    strict = str(matrix_row.get("standard_sota_training_status", "missing"))
    artifact_status = str(artifact_row.get("artifact_status", matrix_row.get("artifact_status", "missing")))
    claim_review = str(artifact_row.get("claim_review_status", matrix_row.get("claim_review_status", "missing")))
    approved_claim = str(artifact_row.get("approved_claim_level", matrix_row.get("claim_level", entry.claim_level)))
    missing_evidence = _missing_candidate_evidence(artifact_row)
    status = _candidate_status(
        comparison_status=comparison,
        trainability_status=trainability,
        launch_status=launch,
        strict_status=strict,
        artifact_status=artifact_status,
        claim_review_status=claim_review,
        approved_claim_level=approved_claim,
    )
    return {
        "framework": entry.framework_name,
        "family": entry.family,
        "dataset": entry.dataset,
        "adapter": entry.adapter,
        "candidate_status": status,
        "next_action": _next_action(status),
        "dwc_launch_status": launch,
        "trainability_status": trainability,
        "comparison_status": comparison,
        "standard_sota_training_status": strict,
        "artifact_status": artifact_status,
        "approved_claim_level": approved_claim,
        "claim_review_status": claim_review,
        "missing_candidate_evidence": missing_evidence,
        "matrix_blockers": _string_list(matrix_row.get("blockers", ())),
        "dataset_blockers": list(dataset_blockers),
        "candidate_command": _candidate_command(
            entry,
            artifact_row=artifact_row,
            candidate_root=candidate_root,
            repo_root=repo_root,
            readiness_artifact=readiness_artifact,
            launch_environment_artifact=launch_environment_artifact,
            promotion_artifact=promotion_artifact,
            official_gates_artifact=official_gates_artifact,
            leaderboard_artifact=leaderboard_artifact,
            goal_readiness_artifact=goal_readiness_artifact,
            p2_pretraining_artifact=p2_pretraining_artifact,
        )
        if status in {"candidate_review_needed", "already_verified"}
        else "",
    }


def _candidate_status(
    *,
    comparison_status: str,
    trainability_status: str,
    launch_status: str,
    strict_status: str,
    artifact_status: str,
    claim_review_status: str,
    approved_claim_level: str,
) -> str:
    if (
        strict_status == "sota_training_ready"
        and artifact_status in VERIFIED_STATUSES
        and claim_review_status in APPROVED_REVIEW_STATUSES
        and approved_claim_level == "official_reproduction"
    ):
        return "already_verified"
    if launch_status != "ready" or trainability_status != "real_trainable":
        return "launch_or_trainability_needed"
    if comparison_status == "official_metric_comparable":
        return "candidate_review_needed"
    if comparison_status == "schema_ready_metric_pending" or strict_status == "official_metric_pending":
        return "official_metric_needed"
    if comparison_status == "open_loop_debug_only" or strict_status == "transfer_to_official_metric_required":
        return "transfer_metric_needed"
    if comparison_status == "trainable_no_official_gate" or strict_status == "no_official_metric_gate":
        return "no_standard_sota_gate"
    return "blocked_or_unknown"


def _candidate_command(
    entry: ReproductionPlanEntry,
    *,
    artifact_row: Mapping[str, Any],
    candidate_root: str,
    repo_root: str,
    readiness_artifact: str,
    launch_environment_artifact: str,
    promotion_artifact: str,
    official_gates_artifact: str,
    leaderboard_artifact: str,
    goal_readiness_artifact: str,
    p2_pretraining_artifact: str,
) -> str:
    framework_env = _env_name(entry.framework_name)
    slug = slugify_framework_name(entry.framework_name)
    recipe_doc = str(artifact_row.get("recipe_doc") or f"docs/reproductions/{slug}.md")
    config = str(artifact_row.get("config_mapping") or entry.smoke_config)
    metric = str(artifact_row.get("official_metric_artifact") or f"${framework_env}_OFFICIAL_METRIC_ARTIFACT")
    return " \\\n  ".join(
        (
            "python3 -m starVLA.tools.build_reproduction_candidate_bundle",
            f"--framework {entry.framework_name}",
            f"--output-dir \"{candidate_root}/{slug}\"",
            f"--repo-root \"{repo_root}\"",
            f"--upstream-revision \"${framework_env}_UPSTREAM_REVISION\"",
            f"--recipe-doc \"{recipe_doc}\"",
            f"--official-metric-artifact \"{metric}\"",
            f"--license-note \"${framework_env}_LICENSE_NOTE\"",
            f"--config-mapping \"{config}\"",
            f"--sota-readiness \"{readiness_artifact}\"",
            f"--launch-environment \"{launch_environment_artifact}\"",
            f"--algorithm-promotion \"{promotion_artifact}\"",
            f"--official-gates \"{official_gates_artifact}\"",
            f"--leaderboard \"{leaderboard_artifact}\"",
            f"--goal-readiness \"{goal_readiness_artifact}\"",
            f"--p2-pretraining-trainability \"{p2_pretraining_artifact}\"",
        )
    )


def _next_action(status: str) -> str:
    if status == "already_verified":
        return "keep artifact frozen; rerun only if checkpoint/config changes"
    if status == "candidate_review_needed":
        return "attach framework-specific upstream recipe, official metric artifact, and license note"
    if status == "official_metric_needed":
        return "produce the dataset official metric artifact for this framework/config"
    if status == "transfer_metric_needed":
        return "transfer from debug/open-loop data to NAVSIM, Waymo, or Bench2Drive official metric gate"
    if status == "launch_or_trainability_needed":
        return "restore DWC launch readiness and real finite-loss trainability first"
    if status == "no_standard_sota_gate":
        return "keep as pretraining or compatibility row until a standard SOTA gate is defined"
    return "inspect matrix blockers and official blocker artifacts"


def _missing_candidate_evidence(row: Mapping[str, Any]) -> list[str]:
    missing: list[str] = []
    for field in REQUIRED_ARTIFACT_FIELDS:
        value = str(row.get(field, "")).strip()
        if not value or value.startswith("pending_") or value == "pending_license_review" or "$" in value:
            missing.append(field)
    if str(row.get("artifact_status", "missing")) not in VERIFIED_STATUSES:
        missing.append("artifact_status")
    if str(row.get("approved_claim_level", "")) != "official_reproduction":
        missing.append("approved_claim_level")
    if str(row.get("claim_review_status", "missing")) not in APPROVED_REVIEW_STATUSES:
        missing.append("claim_review_status")
    return _dedupe(missing)


def _official_blockers_by_dataset(payload: Mapping[str, Any] | None) -> dict[str, list[str]]:
    output: dict[str, list[str]] = {}
    if not isinstance(payload, Mapping):
        return output
    rows = payload.get("gates", ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return output
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        dataset = str(row.get("dataset", ""))
        if not dataset:
            continue
        blockers = [str(item) for item in row.get("blockers", ()) if item]
        status = str(row.get("status", ""))
        gate_id = str(row.get("gate_id", "official_gate"))
        if status and status != "ready":
            blockers.insert(0, f"{gate_id}:{status}")
        output.setdefault(dataset, []).extend(blockers)
    return {dataset: _dedupe(blockers) for dataset, blockers in output.items()}


def _rows_by_key(payload: Mapping[str, Any] | None, field: str, key: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        return {}
    rows = payload.get(field, ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return {}
    return {
        str(row.get(key, "")): row
        for row in rows
        if isinstance(row, Mapping) and str(row.get(key, "")).strip()
    }


def _env_name(value: str) -> str:
    output: list[str] = []
    for char in value:
        output.append(char.upper() if char.isalnum() else "_")
    return "".join(output).strip("_")


def _string_list(values: object) -> list[str]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return []
    return [str(value) for value in values if value]


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _inline_code_list(values: object) -> str:
    items = _string_list(values)
    if not items:
        return "none"
    return "<br>".join(f"`{_escape(item)}`" for item in items)


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _read_json_object(path: str | Path) -> Mapping[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def _read_optional_json_object(path: str | Path | None) -> Mapping[str, Any] | None:
    return _read_json_object(path) if path is not None else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA-Drive reproduction candidate queue.")
    parser.add_argument("--sota-training-matrix", required=True)
    parser.add_argument("--artifact-registry")
    parser.add_argument("--official-blockers")
    parser.add_argument("--candidate-root", default="${STARVLA_REPRODUCTION_CANDIDATES}")
    parser.add_argument("--repo-root", default="${STARVLA_REPO}")
    parser.add_argument("--readiness-artifact", default="$STARVLA_DWC_SOTA_READINESS_JSON")
    parser.add_argument("--launch-environment-artifact", default="$STARVLA_DWC_LAUNCH_ENV_JSON")
    parser.add_argument("--promotion-artifact", default="$STARVLA_ALGORITHM_PROMOTION_JSON")
    parser.add_argument("--official-gates-artifact", default="$STARVLA_OFFICIAL_GATES_ARTIFACT")
    parser.add_argument("--leaderboard-artifact", default="$STARVLA_LEADERBOARD_ARTIFACT")
    parser.add_argument("--goal-readiness-artifact", default="$STARVLA_GOAL_READINESS_JSON")
    parser.add_argument("--p2-pretraining-artifact", default="$STARVLA_DWC_P2_PRETRAINING_TRAINABILITY")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    queue = build_reproduction_candidate_queue(
        sota_training_matrix=_read_json_object(args.sota_training_matrix),
        artifact_registry=_read_optional_json_object(args.artifact_registry),
        official_blockers=_read_optional_json_object(args.official_blockers),
        candidate_root=args.candidate_root,
        repo_root=args.repo_root,
        readiness_artifact=args.readiness_artifact,
        launch_environment_artifact=args.launch_environment_artifact,
        promotion_artifact=args.promotion_artifact,
        official_gates_artifact=args.official_gates_artifact,
        leaderboard_artifact=args.leaderboard_artifact,
        goal_readiness_artifact=args.goal_readiness_artifact,
        p2_pretraining_artifact=args.p2_pretraining_artifact,
    )
    write_reproduction_candidate_queue(queue, output_json=args.output_json, output_md=args.output_md)
    if not args.output_json and not args.output_md:
        print(json.dumps(queue, indent=2, sort_keys=True))
    else:
        print(json.dumps(queue["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
