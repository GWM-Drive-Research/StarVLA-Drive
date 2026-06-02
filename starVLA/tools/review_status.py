"""Report StarVLA-Drive review readiness and lock status."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from starVLA.roadmap_plan import decision_lock_keys, review_decision_impacts
from starVLA.tools.validate_review_plan import (
    DEFAULT_BRIEF_PATH,
    DEFAULT_DECISION_PATH,
    DEFAULT_MASTER_PLAN_PATH,
    DEFAULT_PACKET_PATH,
    DEFAULT_README_PATH,
    UNFILLED_DECISION_VALUES,
    validate_review_plan,
)


def build_review_status(
    *,
    packet_path: Path | str = DEFAULT_PACKET_PATH,
    decision_path: Path | str = DEFAULT_DECISION_PATH,
    master_plan_path: Path | str = DEFAULT_MASTER_PLAN_PATH,
    brief_path: Path | str = DEFAULT_BRIEF_PATH,
    readme_path: Path | str = DEFAULT_README_PATH,
) -> dict[str, Any]:
    issues = validate_review_plan(
        packet_path=packet_path,
        decision_path=decision_path,
        master_plan_path=master_plan_path,
        brief_path=brief_path,
        readme_path=readme_path,
        include_current_review_state=False,
        require_lock=False,
    )
    lock_values = _parse_lock_values(Path(decision_path))
    missing_lock_keys = [key for key in decision_lock_keys() if key not in lock_values]
    unfilled_lock_keys = [
        key
        for key in decision_lock_keys()
        if key in lock_values and lock_values[key].strip().lower() in UNFILLED_DECISION_VALUES
    ]
    allowed_values = _allowed_decision_lock_values()
    invalid_lock_values = {
        key: value
        for key, value in lock_values.items()
        if key in allowed_values
        and value.strip().lower() not in UNFILLED_DECISION_VALUES
        and value not in allowed_values[key]
    }
    review_ready = not issues
    implementation_locked = (
        review_ready
        and not missing_lock_keys
        and not unfilled_lock_keys
        and not invalid_lock_values
    )
    return {
        "review_ready": review_ready,
        "implementation_locked": implementation_locked,
        "issues": issues,
        "lock_values": lock_values,
        "missing_lock_keys": missing_lock_keys,
        "unfilled_lock_keys": unfilled_lock_keys,
        "invalid_lock_values": invalid_lock_values,
        "allowed_lock_values": allowed_values,
        "next_action": _next_action(
            review_ready=review_ready,
            missing_lock_keys=missing_lock_keys,
            unfilled_lock_keys=unfilled_lock_keys,
            invalid_lock_values=invalid_lock_values,
        ),
    }


def _parse_lock_values(decision_path: Path) -> dict[str, str]:
    if not decision_path.exists():
        return {}
    lock_values: dict[str, str] = {}
    valid_keys = set(decision_lock_keys())
    for raw_line in decision_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if "=" not in line:
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        if key in valid_keys:
            lock_values[key] = value
    return lock_values


def _allowed_decision_lock_values() -> dict[str, tuple[str, ...]]:
    return {
        impact.key: (impact.recommended_value, *impact.alternatives)
        for impact in review_decision_impacts()
    }


def _next_action(
    *,
    review_ready: bool,
    missing_lock_keys: list[str],
    unfilled_lock_keys: list[str],
    invalid_lock_values: dict[str, str],
) -> str:
    if not review_ready:
        return "fix_review_packet"
    if missing_lock_keys or invalid_lock_values:
        return "fix_implementation_lock"
    if unfilled_lock_keys:
        return "fill_implementation_lock"
    return "start_locked_implementation"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report StarVLA-Drive review readiness and lock status.")
    parser.add_argument("--packet", default=str(DEFAULT_PACKET_PATH), help="Path to the static review packet.")
    parser.add_argument("--decisions", default=str(DEFAULT_DECISION_PATH), help="Path to the review decision template.")
    parser.add_argument("--master-plan", default=str(DEFAULT_MASTER_PLAN_PATH), help="Path to the review master plan.")
    parser.add_argument("--brief", default=str(DEFAULT_BRIEF_PATH), help="Path to the concise review brief.")
    parser.add_argument("--readme", default=str(DEFAULT_README_PATH), help="Path to the repository README.")
    parser.add_argument("--output", help="Optional JSON output path.")
    args = parser.parse_args(argv)

    status = build_review_status(
        packet_path=args.packet,
        decision_path=args.decisions,
        master_plan_path=args.master_plan,
        brief_path=args.brief,
        readme_path=args.readme,
    )
    rendered = json.dumps(status, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
