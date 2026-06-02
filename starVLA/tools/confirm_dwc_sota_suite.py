"""Final DWC confirmation gate for standard SOTA training and comparison.

This module is intentionally stricter than smoke trainability. It answers one
question for release/review: can the current DWC evidence support the claim
that every planned standard SOTA training row runs and can be compared through
official benchmark metrics?
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_dwc_sota_suite_confirmation_v1"


def build_dwc_sota_suite_confirmation(
    *,
    sota_training_matrix: Mapping[str, Any],
    leaderboard: Sequence[Mapping[str, Any]],
    official_gates: Mapping[str, Any],
    reproduction_fidelity: Mapping[str, Any] | None = None,
    goal_readiness: Mapping[str, Any] | None = None,
    p2_pretraining_trainability: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the final confirmation verdict for the DWC SOTA suite."""

    framework_rows = _mapping_rows(sota_training_matrix, "framework_rows")
    gate_rows = _mapping_rows(official_gates, "gates")
    leaderboard_rows = [dict(row) for row in leaderboard if isinstance(row, Mapping)]
    framework_statuses = Counter(str(row.get("standard_sota_training_status", "missing")) for row in framework_rows)
    gate_statuses = Counter(str(row.get("status", "missing")) for row in gate_rows)
    leaderboard_statuses = Counter(str(row.get("status", "missing")) for row in leaderboard_rows)
    matrix_summary = _mapping(sota_training_matrix.get("summary"))
    official_summary = _mapping(official_gates.get("summary"))
    p2_summary = (
        _mapping(p2_pretraining_trainability.get("summary"))
        if isinstance(p2_pretraining_trainability, Mapping)
        else {}
    )
    fidelity_summary = (
        _mapping(reproduction_fidelity.get("summary"))
        if isinstance(reproduction_fidelity, Mapping)
        else {}
    )

    frameworks = int(matrix_summary.get("frameworks", len(framework_rows)) or 0)
    standard_ready = int(
        matrix_summary.get("sota_training_ready", framework_statuses.get("sota_training_ready", 0)) or 0
    )
    dwc_launch_ready = int(matrix_summary.get("dwc_launch_ready", 0) or 0)
    real_trainable = int(matrix_summary.get("real_trainable", 0) or 0)
    official_metric_comparable = int(matrix_summary.get("official_metric_comparable", 0) or 0)
    official_ready = int(official_summary.get("official_ready", _official_ready_count(gate_rows)) or 0)
    official_pending = int(official_summary.get("official_pending", max(len(gate_rows) - official_ready, 0)) or 0)
    invalid_official_artifacts = int(official_summary.get("invalid_artifacts", 0) or 0)
    p2_passed = int(p2_summary.get("passed", 0) or 0)
    p2_failed = int(p2_summary.get("failed", 0) or 0)
    fidelity_frameworks = int(fidelity_summary.get("frameworks", frameworks) or frameworks)
    faithful_ready = int(fidelity_summary.get("faithful_reproduction_ready", frameworks) or 0)

    blocking_items = _blocking_items(
        frameworks=frameworks,
        standard_ready=standard_ready,
        dwc_launch_ready=dwc_launch_ready,
        real_trainable=real_trainable,
        fidelity_frameworks=fidelity_frameworks,
        faithful_ready=faithful_ready,
        official_pending=official_pending,
        invalid_official_artifacts=invalid_official_artifacts,
        leaderboard_statuses=leaderboard_statuses,
        goal_readiness=goal_readiness,
        p2_failed=p2_failed,
    )
    training_claim = _training_claim(
        frameworks=frameworks,
        standard_ready=standard_ready,
        dwc_launch_ready=dwc_launch_ready,
        real_trainable=real_trainable,
    )
    horizontal_comparison = _horizontal_comparison(
        official_ready=official_ready,
        official_pending=official_pending,
        invalid_official_artifacts=invalid_official_artifacts,
        leaderboard_statuses=leaderboard_statuses,
    )
    sota_claim = "ready" if standard_ready == frameworks and frameworks > 0 else "blocked"
    status = (
        "confirmed"
        if not blocking_items
        and training_claim == "standard_sota_training_confirmed"
        and horizontal_comparison == "official_metrics_ready"
        else "blocked"
    )
    return {
        "format": FORMAT_VERSION,
        "status": status,
        "training_claim": training_claim,
        "horizontal_comparison": horizontal_comparison,
        "sota_claim": sota_claim,
        "summary": {
            "frameworks": frameworks,
            "dwc_launch_ready": dwc_launch_ready,
            "real_trainable": real_trainable,
            "official_metric_comparable_frameworks": official_metric_comparable,
            "standard_sota_training_ready": standard_ready,
            "official_ready_gates": official_ready,
            "official_pending_gates": official_pending,
            "invalid_official_artifacts": invalid_official_artifacts,
            "leaderboard_rows": len(leaderboard_rows),
            "leaderboard_pass": leaderboard_statuses.get("pass", 0),
            "leaderboard_pending": leaderboard_statuses.get("pending", 0),
            "leaderboard_fail": leaderboard_statuses.get("fail", 0),
            "fidelity_frameworks": fidelity_frameworks,
            "faithful_reproduction_ready": faithful_ready,
            "p2_pretraining_cases": int(p2_summary.get("cases", 0) or 0),
            "p2_pretraining_passed": p2_passed,
            "p2_pretraining_failed": p2_failed,
        },
        "framework_statuses": dict(sorted(framework_statuses.items())),
        "official_gate_statuses": dict(sorted(gate_statuses.items())),
        "leaderboard_statuses": dict(sorted(leaderboard_statuses.items())),
        "official_gate_rows": _official_gate_rows(gate_rows),
        "blocked_framework_rows": _blocked_framework_rows(framework_rows),
        "blocking_items": blocking_items,
        "claim_boundary": (
            "confirmed requires every planned framework to have standard_sota_training_status="
            "sota_training_ready, all official benchmark gates ready, no invalid official "
            "artifacts, no pending/failing unified leaderboard rows, and faithful reproduction "
            "audit readiness when that artifact is provided. "
            "p2_pretraining_only_does_not_count_as_trajectory_action_sota."
        ),
    }


def render_markdown_confirmation(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown confirmation artifact."""

    summary = _mapping(report.get("summary"))
    lines = [
        "# DWC SOTA Suite Confirmation",
        "",
        f"- Status: `{report['status']}`",
        f"- Training claim: `{report['training_claim']}`",
        f"- Horizontal comparison: `{report['horizontal_comparison']}`",
        f"- SOTA claim: `{report['sota_claim']}`",
        f"- Standard SOTA ready: {summary.get('standard_sota_training_ready', 0)}/{summary.get('frameworks', 0)}",
        f"- Official gates ready: {summary.get('official_ready_gates', 0)}",
        f"- Official gates pending: {summary.get('official_pending_gates', 0)}",
        "",
        "## Blocking Items",
        "",
        _inline_code_list(report.get("blocking_items", ())),
        "",
        "## Official Gates",
        "",
        "| Dataset | Benchmark | Ready | Status | Primary Metric |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in _mapping_rows(report, "official_gate_rows"):
        lines.append(
            "| "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['benchmark'])}` | "
            f"{'yes' if row['official_claim_ready'] else 'no'} | "
            f"`{_escape(row['status'])}` | "
            f"`{_escape(row['primary_metric_name'])}`={_escape(row['primary_metric'])} |"
        )

    lines.extend(
        (
            "",
            "## Blocked Frameworks",
            "",
            "| Framework | Dataset | Status | Blockers |",
            "| --- | --- | --- | --- |",
        )
    )
    blocked_rows = _mapping_rows(report, "blocked_framework_rows")
    if blocked_rows:
        for row in blocked_rows:
            lines.append(
                "| "
                f"`{_escape(row['framework'])}` | "
                f"{_escape(row['dataset'])} | "
                f"`{_escape(row['standard_sota_training_status'])}` | "
                f"{_inline_code_list(row.get('blockers', ()))} |"
            )
    else:
        lines.append("| none | none | `ready` | none |")
    lines.extend(("", "## Claim Boundary", "", str(report["claim_boundary"])))
    return "\n".join(lines)


def write_dwc_sota_suite_confirmation(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write the confirmation report as JSON and/or Markdown."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_confirmation(report) + "\n", encoding="utf-8")


def _blocking_items(
    *,
    frameworks: int,
    standard_ready: int,
    dwc_launch_ready: int,
    real_trainable: int,
    fidelity_frameworks: int,
    faithful_ready: int,
    official_pending: int,
    invalid_official_artifacts: int,
    leaderboard_statuses: Counter[str],
    goal_readiness: Mapping[str, Any] | None,
    p2_failed: int,
) -> list[str]:
    blockers: list[str] = []
    if frameworks <= 0:
        blockers.append("no_framework_rows")
    if standard_ready != frameworks:
        blockers.append(f"standard_sota_training_ready:{standard_ready}/{frameworks}")
    if dwc_launch_ready != frameworks:
        blockers.append(f"dwc_launch_ready:{dwc_launch_ready}/{frameworks}")
    if real_trainable != frameworks:
        blockers.append(f"real_trainable:{real_trainable}/{frameworks}")
    if faithful_ready != fidelity_frameworks:
        blockers.append(f"faithful_reproduction_ready:{faithful_ready}/{fidelity_frameworks}")
    if official_pending:
        blockers.append(f"official_pending_gates:{official_pending}")
    if invalid_official_artifacts:
        blockers.append(f"invalid_official_artifacts:{invalid_official_artifacts}")
    if leaderboard_statuses.get("pending", 0):
        blockers.append(f"leaderboard_pending:{leaderboard_statuses['pending']}")
    if leaderboard_statuses.get("fail", 0):
        blockers.append(f"leaderboard_fail:{leaderboard_statuses['fail']}")
    if p2_failed:
        blockers.append(f"p2_pretraining_failed:{p2_failed}")
    if isinstance(goal_readiness, Mapping):
        for item in goal_readiness.get("blocking_items", ()):
            blockers.append(f"goal_readiness:{item}")
    return _dedupe(blockers)


def _training_claim(*, frameworks: int, standard_ready: int, dwc_launch_ready: int, real_trainable: int) -> str:
    if frameworks > 0 and standard_ready == frameworks:
        return "standard_sota_training_confirmed"
    if frameworks > 0 and dwc_launch_ready == frameworks and real_trainable == frameworks:
        return "dwc_trainability_confirmed_standard_sota_pending"
    if real_trainable:
        return "partial_trainability_confirmed"
    return "sota_training_incomplete"


def _horizontal_comparison(
    *,
    official_ready: int,
    official_pending: int,
    invalid_official_artifacts: int,
    leaderboard_statuses: Counter[str],
) -> str:
    if invalid_official_artifacts:
        return "invalid_official_artifacts"
    if official_ready and not official_pending and not leaderboard_statuses.get("pending", 0):
        return "official_metrics_ready"
    if official_ready:
        return "partial_official_metrics"
    return "official_metrics_missing"


def _official_gate_rows(gates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for gate in gates:
        rows.append(
            {
                "dataset": str(gate.get("dataset", "")),
                "benchmark": str(gate.get("benchmark", "")),
                "status": str(gate.get("status", "")),
                "official_claim_ready": bool(gate.get("official_claim_ready")),
                "primary_metric_name": str(gate.get("primary_metric_name", "")),
                "primary_metric": gate.get("primary_metric"),
            }
        )
    return rows


def _blocked_framework_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    blocked: list[dict[str, Any]] = []
    for row in rows:
        status = str(row.get("standard_sota_training_status", "missing"))
        if status == "sota_training_ready":
            continue
        blocked.append(
            {
                "framework": str(row.get("framework", "")),
                "dataset": str(row.get("dataset", "")),
                "standard_sota_training_status": status,
                "blockers": _string_list(row.get("blockers", ())),
            }
        )
    return blocked


def _mapping_rows(payload: Mapping[str, Any], field: str) -> list[Mapping[str, Any]]:
    rows = payload.get(field, ())
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return []
    return [row for row in rows if isinstance(row, Mapping)]


def _official_ready_count(gates: Sequence[Mapping[str, Any]]) -> int:
    return sum(bool(gate.get("official_claim_ready")) for gate in gates)


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _string_list(value: object) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [str(item) for item in value if item]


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


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _read_json_object(path: str | Path) -> Mapping[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def _read_leaderboard(path: str | Path) -> Sequence[Mapping[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes)):
        raise ValueError(f"expected JSON array in {path}")
    return [row for row in payload if isinstance(row, Mapping)]


def _read_optional_json_object(path: str | Path | None) -> Mapping[str, Any] | None:
    return _read_json_object(path) if path is not None else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Confirm DWC standard-SOTA training and unified comparison readiness.")
    parser.add_argument("--sota-training-matrix", required=True)
    parser.add_argument("--leaderboard", required=True)
    parser.add_argument("--official-gates", required=True)
    parser.add_argument("--reproduction-fidelity")
    parser.add_argument("--goal-readiness")
    parser.add_argument("--p2-pretraining-trainability")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    report = build_dwc_sota_suite_confirmation(
        sota_training_matrix=_read_json_object(args.sota_training_matrix),
        leaderboard=_read_leaderboard(args.leaderboard),
        official_gates=_read_json_object(args.official_gates),
        reproduction_fidelity=_read_optional_json_object(args.reproduction_fidelity),
        goal_readiness=_read_optional_json_object(args.goal_readiness),
        p2_pretraining_trainability=_read_optional_json_object(args.p2_pretraining_trainability),
    )
    write_dwc_sota_suite_confirmation(report, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps({"status": report["status"], **report["summary"]}, sort_keys=True))
    return 0 if report["status"] == "confirmed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
