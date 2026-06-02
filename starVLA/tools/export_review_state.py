"""Export one reviewer-facing state from StarVLA-Drive evidence artifacts.

The review packet defines the plan. This module summarizes the current evidence
state for review: which datasets are launchable, which algorithms have
trainability rows, which official metrics are ready, and which blockers remain.
It intentionally does not promote trainability smoke into SOTA claims.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.dataset_plan import DATASET_PLAN, PRIVATE_GATED
from starVLA.reproduction_plan import REPRODUCTION_PLAN

FORMAT_VERSION = "starvla_drive_review_state_v1"


def build_review_state(
    *,
    sota_readiness: Mapping[str, Any] | None = None,
    launch_environment: Mapping[str, Any] | None = None,
    p2_remediation: Mapping[str, Any] | None = None,
    official_blockers: Mapping[str, Any] | None = None,
    p2_pretraining_trainability: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a consolidated state for human review."""

    public_datasets = [entry for entry in DATASET_PLAN if entry.priority != PRIVATE_GATED]
    sota_datasets = _rows_by_key(sota_readiness, "dataset_rows", "dataset")
    launch_datasets = _rows_by_key(launch_environment, "dataset_rows", "dataset")
    p2_datasets = _rows_by_key(p2_remediation, "dataset_rows", "dataset")
    p2_pretraining_datasets = _p2_pretraining_by_dataset(p2_pretraining_trainability)
    official_blockers_by_dataset = _official_blockers_by_dataset(official_blockers)
    dataset_rows = [
        _dataset_row(
            entry.dataset,
            priority=entry.priority,
            adapter=entry.adapter,
            metric_gate=entry.metric_gate,
            sota_row=sota_datasets.get(entry.dataset, {}),
            launch_row=launch_datasets.get(entry.dataset, {}),
            p2_row=p2_datasets.get(entry.dataset, {}),
            p2_pretraining_row=p2_pretraining_datasets.get(entry.dataset, {}),
            official_blockers=official_blockers_by_dataset.get(entry.dataset, ()),
        )
        for entry in public_datasets
    ]

    sota_frameworks = _rows_by_key(sota_readiness, "framework_rows", "framework")
    launch_frameworks = _rows_by_key(launch_environment, "algorithm_rows", "framework")
    framework_rows = [
        _framework_row(
            entry.framework_name,
            family=entry.family,
            dataset=entry.dataset,
            metric_gate=entry.public_metric_gate,
            claim_level=entry.claim_level,
            sota_row=sota_frameworks.get(entry.framework_name, {}),
            launch_row=launch_frameworks.get(entry.framework_name, {}),
        )
        for entry in REPRODUCTION_PLAN
    ]

    remaining_blockers = _remaining_blockers(dataset_rows=dataset_rows, framework_rows=framework_rows)
    summary = _summary(
        dataset_rows=dataset_rows,
        framework_rows=framework_rows,
        sota_readiness=sota_readiness,
        launch_environment=launch_environment,
        p2_remediation=p2_remediation,
        p2_pretraining_trainability=p2_pretraining_trainability,
    )
    return {
        "format": FORMAT_VERSION,
        "summary": summary,
        "dataset_rows": dataset_rows,
        "framework_rows": framework_rows,
        "remaining_blockers": remaining_blockers,
        "claim_boundaries": (
            "ready_for_review means the current evidence is organized enough for a user decision; "
            "it is not a SOTA claim. real_trainable means finite loss/backward/update evidence. "
            "official_metric_comparable requires a normalized official benchmark artifact. "
            "blocked_missing_real_data rows require a standard dataset root or external benchmark runtime. "
            "p2 pretraining-only evidence does not count as trajectory-action trainability."
        ),
    }


def render_markdown_review_state(state: Mapping[str, Any]) -> str:
    """Render the consolidated review state as Markdown."""

    summary = state["summary"]
    lines = [
        "# StarVLA-Drive Review State",
        "",
        f"- Review state: `{summary['review_state_status']}`",
        f"- All trainsets trainable: `{summary['all_trainsets_trainable_status']}`",
        f"- Horizontal comparison: `{summary['horizontal_comparison_status']}`",
        f"- Dataset launch ready: {summary['dataset_launch_ready']}/{summary['datasets']}",
        f"- Dataset launch blocked: {summary['dataset_launch_blocked']}",
        f"- Real trainable frameworks: {summary['real_trainable_frameworks']}/{summary['planned_frameworks']}",
        f"- Official metric comparable frameworks: {summary['official_metric_comparable_frameworks']}",
        f"- Schema-ready metric-pending frameworks: {summary['schema_ready_metric_pending_frameworks']}",
        f"- SOTA-claim-ready frameworks: {summary['sota_claim_ready_frameworks']}",
        "",
        "## Dataset Matrix",
        "",
        "| Dataset | Priority | Launch | Trainability | Pretraining | Official Gate | Review Status | Blockers |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in state.get("dataset_rows", ()):
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "| "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['priority'])}` | "
            f"`{_escape(row['launch_status'])}` | "
            f"`{_escape(row['trainability_status'])}` | "
            f"`{_escape(row['pretraining_status'])}` | "
            f"`{_escape(row['official_gate_status'])}` | "
            f"`{_escape(row['review_status'])}` | "
            f"{_inline_code_list((*row['blockers'], *row['comparison_blockers']))} |"
        )

    lines.extend(
        (
            "",
            "## Algorithm Matrix",
            "",
            "| Framework | Dataset | Trainability | Comparison | SOTA Claim | Launch | Blockers |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        )
    )
    for row in state.get("framework_rows", ()):
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "| "
            f"`{_escape(row['framework'])}` | "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['trainability_status'])}` | "
            f"`{_escape(row['comparison_status'])}` | "
            f"`{_escape(row['sota_claim_status'])}` | "
            f"`{_escape(row['launch_status'])}` | "
            f"{_inline_code_list(row['blockers'])} |"
        )

    blockers = state.get("remaining_blockers", {})
    data_root_blockers = _blocker_group(blockers, "data_root_blockers")
    official_metric_blockers = _blocker_group(blockers, "official_metric_blockers")
    reproduction_claim_blockers = _blocker_group(blockers, "reproduction_claim_blockers")
    lines.extend(
        (
            "",
            "## Remaining Blockers",
            "",
            f"- Data roots: {_inline_code_list(data_root_blockers)}",
            f"- Official metrics: {_inline_code_list(official_metric_blockers)}",
            f"- Reproduction claims: {_inline_code_list(reproduction_claim_blockers)}",
            "",
            "## Claim Boundary",
            "",
            str(state["claim_boundaries"]),
        )
    )
    return "\n".join(lines)


def write_review_state(
    state: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write JSON and/or Markdown review-state artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_review_state(state) + "\n", encoding="utf-8")


def _dataset_row(
    dataset: str,
    *,
    priority: str,
    adapter: str,
    metric_gate: str,
    sota_row: Mapping[str, Any],
    launch_row: Mapping[str, Any],
    p2_row: Mapping[str, Any],
    p2_pretraining_row: Mapping[str, Any],
    official_blockers: Sequence[str],
) -> dict[str, Any]:
    official_claim_ready = bool(sota_row.get("official_claim_ready", False))
    official_gate_status = str(sota_row.get("official_gate_status", "unverified"))
    active_official_blockers = (
        ()
        if _has_ready_official_gate(official_gate_status, official_claim_ready)
        else official_blockers
    )
    blockers = _dedupe(
        (
            *_string_list(sota_row.get("blockers", ())),
            *_launch_blockers(launch_row),
            *_string_list(active_official_blockers),
        )
    )
    comparison_blockers = _dedupe(_string_list(launch_row.get("comparison_blockers", ())))
    trainability_status = str(sota_row.get("dataset_trainability_status", "unverified"))
    launch_status = _launch_status(launch_row)
    return {
        "dataset": dataset,
        "priority": priority,
        "adapter": adapter,
        "metric_gate": metric_gate,
        "launch_status": launch_status,
        "trainability_status": trainability_status,
        "official_gate_status": official_gate_status,
        "official_claim_ready": official_claim_ready,
        "pretraining_status": _p2_pretraining_status(p2_pretraining_row),
        "pretraining_rows": int(p2_pretraining_row.get("rows", 0) or 0),
        "review_status": _dataset_review_status(
            launch_status=launch_status,
            trainability_status=trainability_status,
            official_gate_status=official_gate_status,
            blockers=blockers,
            comparison_blockers=comparison_blockers,
        ),
        "blockers": blockers,
        "comparison_blockers": comparison_blockers,
        "p2_remediation_status": str(p2_row.get("status", "not_applicable")),
        "p2_recommended_action": str(p2_row.get("recommended_action", "")),
    }


def _framework_row(
    framework: str,
    *,
    family: str,
    dataset: str,
    metric_gate: str,
    claim_level: str,
    sota_row: Mapping[str, Any],
    launch_row: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "framework": framework,
        "family": family,
        "dataset": dataset,
        "metric_gate": metric_gate,
        "claim_level": claim_level,
        "trainability_status": str(sota_row.get("trainability_status", "unverified")),
        "comparison_status": str(sota_row.get("comparison_status", "unverified")),
        "sota_claim_status": str(sota_row.get("sota_claim_status", "unverified")),
        "launch_status": str(launch_row.get("launch_status", "unverified")),
        "blockers": _dedupe(_string_list(sota_row.get("blockers", ()))),
    }


def _summary(
    *,
    dataset_rows: Sequence[Mapping[str, Any]],
    framework_rows: Sequence[Mapping[str, Any]],
    sota_readiness: Mapping[str, Any] | None,
    launch_environment: Mapping[str, Any] | None,
    p2_remediation: Mapping[str, Any] | None,
    p2_pretraining_trainability: Mapping[str, Any] | None,
) -> dict[str, Any]:
    sota_summary = sota_readiness.get("summary", {}) if isinstance(sota_readiness, Mapping) else {}
    launch_summary = launch_environment.get("summary", {}) if isinstance(launch_environment, Mapping) else {}
    p2_summary = p2_remediation.get("summary", {}) if isinstance(p2_remediation, Mapping) else {}
    dataset_launch_blocked = _summary_int(
        launch_summary,
        primary="blocked_datasets",
        fallback="dwc_trajectory_blocked_datasets",
    )
    dataset_launch_ready = _summary_int(
        launch_summary,
        primary="env_ready_datasets",
        fallback="dwc_trajectory_ready_datasets",
    )
    official_ready = int(sota_summary.get("official_ready_gates", 0) or 0)
    official_pending = int(sota_summary.get("official_pending_gates", 0) or 0)
    sota_ready = int(sota_summary.get("sota_claim_ready_frameworks", 0) or 0)
    p2_pretraining_summary = _p2_pretraining_summary(p2_pretraining_trainability)
    return {
        "review_state_status": _review_state_status(
            dataset_launch_blocked=dataset_launch_blocked,
            official_pending=official_pending,
            sota_ready=sota_ready,
        ),
        "datasets": len(dataset_rows),
        "dataset_launch_ready": dataset_launch_ready,
        "dataset_launch_blocked": dataset_launch_blocked,
        "p2_blocked": int(p2_summary.get("blocked", 0) or 0),
        "p2_pretraining_cases": int(p2_pretraining_summary.get("cases", 0) or 0),
        "p2_pretraining_passed": int(p2_pretraining_summary.get("passed", 0) or 0),
        "p2_pretraining_failed": int(p2_pretraining_summary.get("failed", 0) or 0),
        "p2_pretraining_scope": str(p2_pretraining_summary.get("scope", "unknown")),
        "planned_frameworks": len(framework_rows),
        "real_trainable_frameworks": int(sota_summary.get("real_trainable_frameworks", 0) or 0),
        "official_metric_comparable_frameworks": int(
            sota_summary.get("official_metric_comparable_frameworks", 0) or 0
        ),
        "schema_ready_metric_pending_frameworks": int(
            sota_summary.get("schema_ready_metric_pending_frameworks", 0) or 0
        ),
        "sota_claim_ready_frameworks": sota_ready,
        "all_trainsets_trainable_status": _all_trainsets_trainable_status(
            dataset_launch_blocked=dataset_launch_blocked,
            dataset_launch_ready=dataset_launch_ready,
        ),
        "horizontal_comparison_status": _horizontal_comparison_status(
            official_ready=official_ready,
            official_pending=official_pending,
        ),
    }


def _dataset_review_status(
    *,
    launch_status: str,
    trainability_status: str,
    official_gate_status: str,
    blockers: Sequence[str],
    comparison_blockers: Sequence[str],
) -> str:
    if launch_status.startswith("blocked") or trainability_status in {"missing", "unverified"}:
        return "blocked_missing_real_data"
    if any(_is_data_root_blocker(blocker) for blocker in blockers):
        return "blocked_missing_real_data"
    if (
        comparison_blockers
        or "pending" in official_gate_status
        or any(_is_official_metric_blocker(blocker) for blocker in blockers)
    ):
        return "trainable_metric_pending"
    return "ready_for_review"


def _review_state_status(*, dataset_launch_blocked: int, official_pending: int, sota_ready: int) -> str:
    if dataset_launch_blocked:
        return "review_ready_with_dataset_blockers"
    if official_pending or sota_ready == 0:
        return "review_ready_with_metric_or_claim_blockers"
    return "review_ready"


def _all_trainsets_trainable_status(*, dataset_launch_blocked: int, dataset_launch_ready: int) -> str:
    if dataset_launch_blocked:
        return "blocked_missing_real_data"
    if dataset_launch_ready:
        return "ready"
    return "unverified"


def _horizontal_comparison_status(*, official_ready: int, official_pending: int) -> str:
    if official_ready and official_pending:
        return "partial_official_ready"
    if official_ready:
        return "official_ready"
    if official_pending:
        return "metric_pending"
    return "unverified"


def _remaining_blockers(
    *,
    dataset_rows: Sequence[Mapping[str, Any]],
    framework_rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[str]]:
    data_root_blockers: list[str] = []
    official_metric_blockers: list[str] = []
    reproduction_claim_blockers: list[str] = []
    for row in dataset_rows:
        dataset = str(row.get("dataset", ""))
        for blocker in _string_list(row.get("blockers", ())):
            if _is_data_root_blocker(blocker):
                data_root_blockers.append(f"{dataset}:{blocker}")
            elif _is_official_metric_blocker(blocker):
                official_metric_blockers.append(f"{dataset}:{blocker}")
        for blocker in _string_list(row.get("comparison_blockers", ())):
            if _is_official_metric_blocker(blocker):
                official_metric_blockers.append(f"{dataset}:{blocker}")
    for row in framework_rows:
        framework = str(row.get("framework", ""))
        for blocker in _string_list(row.get("blockers", ())):
            if blocker == "faithful_reproduction_not_claimed":
                reproduction_claim_blockers.append(f"{framework}:{blocker}")
    return {
        "data_root_blockers": _dedupe(data_root_blockers),
        "official_metric_blockers": _dedupe(official_metric_blockers),
        "reproduction_claim_blockers": _dedupe(reproduction_claim_blockers),
    }


def _p2_pretraining_by_dataset(payload: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(payload, Mapping):
        return {}
    rows_by_dataset: dict[str, dict[str, Any]] = {}
    rows = payload.get("rows", ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return rows_by_dataset
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        dataset = _base_pretraining_dataset(str(row.get("dataset", "")))
        if not dataset:
            continue
        current = rows_by_dataset.setdefault(dataset, {"rows": 0, "passed": 0, "failed": 0, "scopes": set()})
        current["rows"] += 1
        if row.get("status") == "pass" and row.get("finite") and row.get("backward_ok"):
            current["passed"] += 1
        else:
            current["failed"] += 1
        current["scopes"].add(str(row.get("trainability_scope", "")))
    normalized: dict[str, dict[str, Any]] = {}
    for dataset, summary in rows_by_dataset.items():
        normalized[dataset] = {
            "rows": summary["rows"],
            "passed": summary["passed"],
            "failed": summary["failed"],
            "scopes": sorted(scope for scope in summary["scopes"] if scope),
        }
    return normalized


def _base_pretraining_dataset(dataset: str) -> str:
    aliases = {
        "Argoverse 2 pretraining-only": "Argoverse 2",
        "KITTI-360 pretraining-only": "KITTI-360",
    }
    return aliases.get(dataset, dataset.removesuffix(" pretraining-only"))


def _p2_pretraining_status(row: Mapping[str, Any]) -> str:
    if not row:
        return "not_applicable"
    failed = int(row.get("failed", 0) or 0)
    passed = int(row.get("passed", 0) or 0)
    scopes = set(_string_list(row.get("scopes", ())))
    if failed:
        return "failed_pretraining_only"
    if passed and scopes == {"pretraining_only"}:
        return "passed_pretraining_only"
    if passed:
        return "passed_nonstandard_scope"
    return "missing_pretraining_rows"


def _p2_pretraining_summary(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {"cases": 0, "passed": 0, "failed": 0, "scope": "unknown"}
    raw_summary = payload.get("summary", {})
    rows = payload.get("rows", ())
    summary = dict(raw_summary) if isinstance(raw_summary, Mapping) else {}
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        row_scopes = {
            str(row.get("trainability_scope", ""))
            for row in rows
            if isinstance(row, Mapping) and row.get("trainability_scope")
        }
        summary.setdefault("passed", sum(1 for row in rows if isinstance(row, Mapping) and row.get("status") == "pass"))
        summary.setdefault("failed", sum(1 for row in rows if isinstance(row, Mapping) and row.get("status") != "pass"))
        summary.setdefault("cases", len({row.get("case_id") for row in rows if isinstance(row, Mapping)}))
    else:
        row_scopes = set()
    summary["scope"] = "pretraining_only" if row_scopes == {"pretraining_only"} else ",".join(sorted(row_scopes))
    return summary


def _official_blockers_by_dataset(official_blockers: Mapping[str, Any] | None) -> dict[str, list[str]]:
    blockers: dict[str, list[str]] = {}
    if not isinstance(official_blockers, Mapping):
        return blockers
    for gate in official_blockers.get("gates", ()):
        if not isinstance(gate, Mapping):
            continue
        dataset = str(gate.get("dataset", ""))
        gate_id = str(gate.get("gate_id", "unknown"))
        status = str(gate.get("status", "unknown"))
        if not dataset or status == "ready":
            continue
        blockers.setdefault(dataset, []).append(f"official_blocker_status:{gate_id}:{status}")
        for blocker in gate.get("blockers", ()):
            if blocker:
                blockers.setdefault(dataset, []).append(f"official_blocker:{gate_id}:{blocker}")
    return {dataset: _dedupe(values) for dataset, values in blockers.items()}


def _has_ready_official_gate(official_gate_status: str, official_claim_ready: bool) -> bool:
    return official_claim_ready or official_gate_status == "official_metric_ready"


def _launch_status(launch_row: Mapping[str, Any]) -> str:
    status = str(launch_row.get("dwc_trajectory_gate_status") or "")
    if status:
        return status
    return str(launch_row.get("launch_status", launch_row.get("status", "unverified")))


def _launch_blockers(launch_row: Mapping[str, Any]) -> list[str]:
    blockers = _string_list(launch_row.get("blockers", ()))
    status = str(launch_row.get("dwc_trajectory_gate_status") or "")
    if status.startswith("blocked"):
        blockers.append(status)
    return blockers


def _summary_int(summary: Mapping[str, Any], *, primary: str, fallback: str) -> int:
    if primary in summary:
        return int(summary.get(primary, 0) or 0)
    return int(summary.get(fallback, 0) or 0)


def _blocker_group(blockers: object, key: str) -> object:
    if not isinstance(blockers, Mapping):
        return ()
    return blockers.get(key, ())


def _rows_by_key(payload: Mapping[str, Any] | None, field: str, key: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        return {}
    rows = payload.get(field, ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return {}
    return {
        str(row.get(key, "")): row
        for row in rows
        if isinstance(row, Mapping) and row.get(key)
    }


def _is_data_root_blocker(blocker: str) -> bool:
    markers = (
        "standard_root",
        "standard_raw_root",
        "standard_sensor_root",
        "standard_sensor_split",
        "dwc_audit_missing_dataset",
        "dwc_candidate_non_standard",
        "missing_real_trainability",
        "missing_real_trainability_rows",
    )
    return any(marker in blocker for marker in markers)


def _is_official_metric_blocker(blocker: str) -> bool:
    markers = (
        "official_blocker",
        "official_metric_pending",
        "waymo_rfs_pending",
        "closed_loop_score_pending",
        "missing_waymo",
        "missing_bench2drive",
    )
    return any(marker in blocker for marker in markers)


def _read_optional_json(path: str | Path | None) -> Mapping[str, Any] | None:
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"review-state artifact must be a JSON object: {path}")
    return payload


def _string_list(values: object) -> list[str]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return []
    return [str(value) for value in values if value]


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a consolidated StarVLA-Drive review state.")
    parser.add_argument("--sota-readiness")
    parser.add_argument("--launch-environment")
    parser.add_argument("--p2-remediation")
    parser.add_argument("--official-blockers")
    parser.add_argument("--p2-pretraining-trainability")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    state = build_review_state(
        sota_readiness=_read_optional_json(args.sota_readiness),
        launch_environment=_read_optional_json(args.launch_environment),
        p2_remediation=_read_optional_json(args.p2_remediation),
        official_blockers=_read_optional_json(args.official_blockers),
        p2_pretraining_trainability=_read_optional_json(args.p2_pretraining_trainability),
    )
    write_review_state(state, output_json=args.output_json, output_md=args.output_md)
    if not args.output_json and not args.output_md:
        print(json.dumps(state, indent=2, sort_keys=True))
    else:
        print(json.dumps(state["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
