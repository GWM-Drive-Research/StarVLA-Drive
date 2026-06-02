"""Probe known DWC candidate roots for standard AV2 and KITTI-360 layouts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_dwc_known_candidate_structure_probe_v1"
KITTI360_REQUIRED_DIRS = ("data_2d_raw", "data_3d_raw", "data_poses", "calibration")
SPLIT_DIRS = ("train", "val", "test")


def probe_known_candidate_roots(
    *,
    av2_roots: Sequence[str | Path] = (),
    kitti360_roots: Sequence[str | Path] = (),
    max_depth: int = 4,
    public_safe: bool = False,
) -> dict[str, Any]:
    """Return a bounded structure probe for explicitly supplied candidate roots."""

    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    av2_rows = [
        _probe_candidate_root("argoverse2", root, max_depth=max_depth, public_safe=public_safe, index=index)
        for index, root in enumerate(av2_roots, start=1)
    ]
    kitti_rows = [
        _probe_candidate_root("kitti360", root, max_depth=max_depth, public_safe=public_safe, index=index)
        for index, root in enumerate(kitti360_roots, start=1)
    ]
    rows = av2_rows + kitti_rows
    summary = _summary(rows)
    return {
        "format": FORMAT_VERSION,
        "public_safe": public_safe,
        "max_depth": max_depth,
        "summary": summary,
        "rows": rows,
        "datasets": {
            "argoverse2": av2_rows,
            "kitti360": kitti_rows,
        },
        "claim_boundary": (
            "This probe only checks whether known candidate roots expose standard raw layouts. "
            "A dataset still needs canonical manifest conversion and run_trainability_smoke before "
            "it can count as trajectory-action trainability evidence."
        ),
    }


def render_markdown_probe(payload: Mapping[str, Any]) -> str:
    """Render a probe payload as Markdown."""

    summary = payload["summary"]
    lines = [
        "# DWC Known Candidate Structure Probe",
        "",
        f"- Candidate roots: {summary['candidate_roots']}",
        f"- Existing roots: {summary['existing_roots']}",
        f"- AV2 standard sensor roots: {summary['av2_standard_sensor_roots']}",
        f"- KITTI-360 standard raw roots: {summary['kitti360_standard_roots']}",
        f"- KITTI-360 partial raw roots: {summary['kitti360_partial_roots']}",
        f"- Trajectory-action ready roots: {summary['trajectory_action_ready_roots']}",
        f"- Blocked reason: `{summary['blocked_reason']}`",
        "",
        "| Dataset | Candidate | Exists | Sample Entries | AV2 Standard Roots | "
        "KITTI-360 Standard Roots | KITTI-360 Partial Roots |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["rows"]:
        lines.append(
            "| "
            f"{row['dataset']} | "
            f"`{_escape(row['path'])}` | "
            f"`{row['exists']}` | "
            f"{_inline(row['sample_entries'])} | "
            f"{len(row['av2_standard_sensor_roots'])} | "
            f"{len(row['kitti360_standard_roots'])} | "
            f"{len(row['kitti360_partial_roots'])} |"
        )
    lines.extend(("", "## Claim Boundary", "", str(payload["claim_boundary"])))
    return "\n".join(lines)


def write_known_candidate_probe(
    payload: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write JSON and/or Markdown probe artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_probe(payload) + "\n", encoding="utf-8")


def _probe_candidate_root(
    dataset: str,
    root: str | Path,
    *,
    max_depth: int,
    public_safe: bool,
    index: int,
) -> dict[str, Any]:
    root_path = Path(root)
    display_path = f"<{dataset}-candidate-{index}>" if public_safe else str(root_path)
    exists = root_path.exists()
    row = {
        "dataset": dataset,
        "path": display_path,
        "path_redacted": public_safe,
        "exists": exists,
        "sample_entries": _sample_entries(root_path) if exists else [],
        "av2_standard_sensor_roots": [],
        "kitti360_standard_roots": [],
        "kitti360_partial_roots": [],
    }
    if exists:
        for candidate in _walk_dirs(root_path, max_depth=max_depth):
            children = _child_dir_names(candidate)
            if dataset == "argoverse2":
                av2_root = _av2_standard_root(candidate, children, public_safe=public_safe, index=index)
                if av2_root is not None:
                    row["av2_standard_sensor_roots"].append(av2_root)
            if dataset == "kitti360":
                kitti_root = _kitti360_standard_root(candidate, children, public_safe=public_safe, index=index)
                if kitti_root is not None:
                    row["kitti360_standard_roots"].append(kitti_root)
                partial = _kitti360_partial_root(candidate, children, public_safe=public_safe, index=index)
                if partial is not None:
                    row["kitti360_partial_roots"].append(partial)
    row["trajectory_action_ready"] = bool(row["av2_standard_sensor_roots"] or row["kitti360_standard_roots"])
    return row


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    existing = [row for row in rows if row.get("exists")]
    av2_standard = sum(len(row.get("av2_standard_sensor_roots", ())) for row in rows)
    kitti_standard = sum(len(row.get("kitti360_standard_roots", ())) for row in rows)
    kitti_partial = sum(len(row.get("kitti360_partial_roots", ())) for row in rows)
    ready = sum(1 for row in rows if row.get("trajectory_action_ready"))
    if ready:
        blocked_reason = "standard_layout_found"
    elif existing:
        blocked_reason = "known_candidates_not_standard_raw_layout"
    else:
        blocked_reason = "no_candidate_roots_exist"
    return {
        "candidate_roots": len(rows),
        "existing_roots": len(existing),
        "av2_standard_sensor_roots": av2_standard,
        "kitti360_standard_roots": kitti_standard,
        "kitti360_partial_roots": kitti_partial,
        "trajectory_action_ready_roots": ready,
        "blocked_reason": blocked_reason,
    }


def _walk_dirs(root: Path, *, max_depth: int) -> list[Path]:
    output: list[Path] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        path, depth = stack.pop()
        if not path.is_dir():
            continue
        output.append(path)
        if depth >= max_depth:
            continue
        try:
            children = sorted(
                (child for child in path.iterdir() if child.is_dir() and not child.name.startswith(".")),
                key=lambda child: child.name,
            )
        except OSError:
            children = []
        stack.extend((child, depth + 1) for child in reversed(children))
    return output


def _sample_entries(root: Path) -> list[str]:
    try:
        return sorted(child.name for child in root.iterdir() if not child.name.startswith("."))[:20]
    except OSError:
        return []


def _child_dir_names(path: Path) -> set[str]:
    try:
        return {child.name for child in path.iterdir() if child.is_dir()}
    except OSError:
        return set()


def _av2_standard_root(path: Path, children: set[str], *, public_safe: bool, index: int) -> dict[str, Any] | None:
    split_dirs = sorted(children & set(SPLIT_DIRS))
    if path.name != "sensor" or not split_dirs:
        return None
    return {
        "root": f"<argoverse2-candidate-{index}>" if public_safe else str(path.parent),
        "sensor_dir": f"<argoverse2-candidate-{index}>/sensor" if public_safe else str(path),
        "splits": split_dirs,
    }


def _kitti360_standard_root(
    path: Path,
    children: set[str],
    *,
    public_safe: bool,
    index: int,
) -> dict[str, Any] | None:
    required = set(KITTI360_REQUIRED_DIRS)
    if not required <= children:
        return None
    return {
        "root": f"<kitti360-candidate-{index}>" if public_safe else str(path),
        "required_dirs": list(KITTI360_REQUIRED_DIRS),
    }


def _kitti360_partial_root(
    path: Path,
    children: set[str],
    *,
    public_safe: bool,
    index: int,
) -> dict[str, Any] | None:
    required = set(KITTI360_REQUIRED_DIRS)
    present = sorted(required & children)
    if not present or required <= children:
        return None
    return {
        "root": f"<kitti360-candidate-{index}>" if public_safe else str(path),
        "present": present,
        "missing": [name for name in KITTI360_REQUIRED_DIRS if name not in children],
    }


def _inline(values: object) -> str:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe known DWC AV2/KITTI-360 candidate root layouts.")
    parser.add_argument("--av2-root", action="append", default=[])
    parser.add_argument("--kitti360-root", action="append", default=[])
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--public-safe", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    payload = probe_known_candidate_roots(
        av2_roots=args.av2_root,
        kitti360_roots=args.kitti360_root,
        max_depth=args.max_depth,
        public_safe=args.public_safe,
    )
    write_known_candidate_probe(payload, output_json=args.output_json, output_md=args.output_md)
    if not args.output_json and not args.output_md:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(json.dumps(payload["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
