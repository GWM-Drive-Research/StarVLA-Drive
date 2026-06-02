"""Export P2 dataset-root remediation steps for py123d-backed datasets."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_p2_dataset_remediation_plan_v1"

P2_REQUIREMENTS = {
    "argoverse2": {
        "dataset": "Argoverse 2",
        "root_env": "DWC_AV2_ROOT",
        "search_env": "DWC_AV2_SEARCH_ROOT",
        "pretraining_root_env": "DWC_AV2_PRETRAINING_CANDIDATE_ROOT",
        "manifest_env": "STARVLA_DWC_ARGOVERSE2_MANIFEST",
        "window_root_env": "STARVLA_DWC_ARGOVERSE2_WINDOW_ROOT",
        "required_layout": "standard AV2 sensor root with sensor/train, sensor/val, or split dirs train/val/test",
    },
    "kitti360": {
        "dataset": "KITTI-360",
        "root_env": "DWC_KITTI360_ROOT",
        "search_env": "DWC_KITTI360_SEARCH_ROOT",
        "pretraining_root_env": "DWC_KITTI360_PRETRAINING_CANDIDATE_ROOT",
        "manifest_env": "STARVLA_DWC_KITTI360_MANIFEST",
        "window_root_env": "STARVLA_DWC_KITTI360_WINDOW_ROOT",
        "required_layout": "standard KITTI-360 raw root with data_2d_raw, data_3d_raw, data_poses, and calibration",
    },
}


def build_p2_dataset_remediation_plan(
    dwc_audit: Mapping[str, Any],
    *,
    public_safe: bool = False,
) -> dict[str, Any]:
    """Return a review-ready remediation plan for AV2/KITTI-360 raw roots."""

    p2 = _p2_payload(dwc_audit)
    rows = [_dataset_row(slug, p2, public_safe=public_safe) for slug in ("argoverse2", "kitti360")]
    return {
        "format": FORMAT_VERSION,
        "public_safe": public_safe,
        "summary": {
            "datasets": len(rows),
            "ready": sum(row["status"] == "ready" for row in rows),
            "standard_candidate_found": sum(row["status"] == "standard_candidate_found" for row in rows),
            "blocked": sum(row["status"].startswith("blocked") for row in rows),
            "blocked_by_candidate_summary": sum(
                row["audit_blocked_reason"] not in {"none", "unknown"} for row in rows
            ),
            "non_standard_candidates": sum(row["non_standard_candidate_count"] for row in rows),
            "pretraining_only_candidates": sum(row["pretraining_only_candidate_count"] for row in rows),
        },
        "rows": rows,
        "dataset_rows": rows,
        "claim_boundary": (
            "This plan only resolves P2 raw-root availability. Fixture trainability remains separate, "
            "and no AV2/KITTI-360 real trainability claim is allowed until a standard root is converted "
            "to a canonical manifest and passes run_trainability_smoke."
        ),
    }


def render_markdown_plan(payload: Mapping[str, Any]) -> str:
    """Render the P2 remediation plan as Markdown."""

    summary = payload["summary"]
    lines = [
        "# StarVLA-Drive P2 Dataset Remediation Plan",
        "",
        f"- Datasets: {summary['datasets']}",
        f"- Ready: {summary['ready']}",
        f"- Standard candidates found: {summary['standard_candidate_found']}",
        f"- Blocked: {summary['blocked']}",
        f"- Blocked by candidate summary: {summary['blocked_by_candidate_summary']}",
        f"- Pretraining-only candidates: {summary['pretraining_only_candidates']}",
        "",
        "| Dataset | Status | Required Layout | Standard Candidates | Non-standard Candidates | "
        "Pretraining-only | Audit Reason | Next Step |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["rows"]:
        lines.append(
            "| "
            f"{_escape(row['dataset'])} | "
            f"`{_escape(row['status'])}` | "
            f"{_escape(row['required_layout'])} | "
            f"{row['standard_candidate_count']} | "
            f"{row['non_standard_candidate_count']} | "
            f"{row['pretraining_only_candidate_count']} | "
            f"`{_escape(row['audit_blocked_reason'])}` | "
            f"{_escape(row['next_step'])} |"
        )
    lines.extend(("", "## Dataset Details", ""))
    for row in payload["rows"]:
        lines.extend(
            (
                f"### {row['dataset']}",
                "",
                f"- Root env: `{row['root_env']}`",
                f"- Search env: `{row['search_env']}`",
                f"- Manifest env: `{row['manifest_env']}`",
                f"- Window root env: `{row['window_root_env']}`",
                f"- Blockers: {_inline_code_list(row['blockers'])}",
                f"- Candidate kinds: {_inline_code_list(row['candidate_kinds'])}",
                f"- Audit candidate summary: `{row['audit_candidate_count']}` candidates, "
                f"`{row['audit_trajectory_action_ready_candidates']}` trajectory-action ready, "
                f"standard root found `{row['audit_standard_root_found']}`, "
                f"blocked reason `{row['audit_blocked_reason']}`",
                "",
                "Commands:",
                "",
                "```bash",
                "\n".join(str(command) for command in row["commands"]),
                "```",
                "",
                "Candidate evidence:",
                "",
                _candidate_lines(row["candidates"]),
                "",
            )
        )
    lines.extend(("## Claim Boundary", "", str(payload["claim_boundary"])))
    return "\n".join(lines)


def write_p2_dataset_remediation_plan(
    payload: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write P2 remediation JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_plan(payload) + "\n", encoding="utf-8")


def _dataset_row(slug: str, p2: Mapping[str, Any], *, public_safe: bool) -> dict[str, Any]:
    spec = P2_REQUIREMENTS[slug]
    candidates = _candidate_rows(slug, p2, public_safe=public_safe)
    summary = _candidate_summary_row(slug, p2)
    standard = [row for row in candidates if row["status"] == "standard_root"]
    non_standard = [row for row in candidates if row["status"] != "standard_root"]
    pretraining_only = [row for row in candidates if bool(row.get("pretraining_only"))]
    missing = {str(value) for value in p2.get("missing_datasets", ())}
    ready = {str(value) for value in p2.get("ready_datasets", ())}
    summary_standard_found = bool(summary.get("standard_root_found"))
    summary_blocked_reason = str(summary.get("blocked_reason", "unknown"))
    if slug in ready:
        status = "ready"
        next_step = "rerun manifest conversion and trainability on the standard root"
    elif standard or summary_standard_found:
        status = "standard_candidate_found"
        next_step = f"export {spec['root_env']} to the first standard candidate and build a manifest"
    elif candidates:
        status = "blocked_non_standard_candidates"
        next_step = f"replace {spec['root_env']} with a standard raw root; current candidates are not trainable"
    elif slug in missing:
        status = "blocked_missing_candidates"
        next_step = f"mount or extract a standard raw root and set {spec['root_env']}"
    else:
        status = "blocked_unverified"
        next_step = "rerun DWC audit with candidate-search-root"
    blockers = _blockers(slug, p2, candidates=candidates)
    return {
        "slug": slug,
        "dataset": spec["dataset"],
        "status": status,
        "root_env": spec["root_env"],
        "search_env": spec["search_env"],
        "manifest_env": spec["manifest_env"],
        "window_root_env": spec["window_root_env"],
        "required_layout": spec["required_layout"],
        "standard_candidate_count": len(standard),
        "non_standard_candidate_count": len(non_standard),
        "pretraining_only_candidate_count": len(pretraining_only),
        "candidate_kinds": _dedupe(
            [str(row.get("candidate_kind")) for row in candidates if row.get("candidate_kind")]
        ),
        "audit_candidate_count": int(summary.get("candidate_count", len(candidates))),
        "audit_standard_root_found": summary_standard_found,
        "audit_trajectory_action_ready_candidates": int(
            summary.get("trajectory_action_ready_candidates", len(standard))
        ),
        "audit_pretraining_only_candidates": int(
            summary.get("pretraining_only_candidates", len(pretraining_only))
        ),
        "audit_non_standard_candidates": int(summary.get("non_standard_candidates", len(non_standard))),
        "audit_candidate_kinds": [str(kind) for kind in summary.get("candidate_kinds", ())],
        "audit_blocked_reason": summary_blocked_reason,
        "candidates": candidates,
        "blockers": blockers,
        "recommended_action": next_step,
        "blocking_evidence": _blocking_evidence(candidates, blockers),
        "next_step": next_step,
        "commands": _commands(slug, status=status, candidates=candidates, public_safe=public_safe),
    }


def _candidate_rows(slug: str, p2: Mapping[str, Any], *, public_safe: bool) -> list[dict[str, Any]]:
    candidates = p2.get("candidate_roots", {})
    rows = candidates.get(slug, ()) if isinstance(candidates, Mapping) else ()
    normalized = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            continue
        raw_path = str(row.get("path", ""))
        path = f"<{slug}-candidate-{index}>" if public_safe and raw_path else raw_path
        trainability_scope = str(row.get("trainability_scope", "unknown"))
        normalized.append(
            {
                "path": path,
                "path_redacted": bool(public_safe and raw_path),
                "status": str(row.get("status", "unknown")),
                "candidate_kind": str(row.get("candidate_kind", "unknown")),
                "trainability_scope": trainability_scope,
                "trajectory_action_ready": bool(
                    row.get("trajectory_action_ready", row.get("status") == "standard_root")
                ),
                "pretraining_only": bool(
                    row.get("pretraining_only", trainability_scope == "pretraining_only")
                ),
                "issues": [str(issue) for issue in row.get("issues", ()) if issue],
                "sample_entries": [str(entry) for entry in row.get("sample_entries", ())],
                "probe_commands": _probe_commands(path, row.get("sample_entries", ())),
            }
        )
    return normalized


def _candidate_summary_row(slug: str, p2: Mapping[str, Any]) -> Mapping[str, Any]:
    summary = p2.get("candidate_summary", {})
    if not isinstance(summary, Mapping):
        return {}
    row = summary.get(slug, {})
    return row if isinstance(row, Mapping) else {}


def _commands(
    slug: str,
    *,
    status: str,
    candidates: Sequence[Mapping[str, Any]],
    public_safe: bool,
) -> list[str]:
    spec = P2_REQUIREMENTS[slug]
    commands = [
        f"python3 -m starVLA.tools.audit_dwc_gate_inputs "
        f"--{_cli_root_arg(slug)} \"${spec['root_env']}\" "
        f"--candidate-search-root \"${spec['search_env']}\" "
        "--py123d-python \"$PY123D_PYTHON\" "
        "--output \"$STARVLA_DWC_WORKDIR/audits/dwc_gate_inputs_p2_latest.json\"",
    ]
    commands.extend(command for row in candidates for command in row.get("probe_commands", ()))
    if slug == "argoverse2":
        commands.extend(
            (
                "PYTHONPATH=\"$STARVLA_REPO\" \"$PY123D_PYTHON\" -m starVLA.tools.build_py123d_manifest "
                "--dataset argoverse2 --data-root \"$DWC_AV2_ROOT\" "
                "--output-dir \"$STARVLA_DWC_WORKDIR/argoverse2-py123d\" "
                "--split train --action-horizon 3 --action-dim 6 --limit 2 --overwrite",
                "python3 -m starVLA.tools.run_trainability_smoke --include-p2 "
                "--case argoverse2_fixture --framework DriveWorldVLACompat --device auto "
                "--argoverse2-manifest \"$STARVLA_DWC_WORKDIR/argoverse2-py123d/manifest.jsonl\" "
                "--argoverse2-root \"$STARVLA_DWC_WORKDIR/argoverse2-py123d\" "
                "--output \"$STARVLA_DWC_WORKDIR/argoverse2-py123d/trainability.json\"",
            )
        )
    else:
        commands.extend(
            (
                "# Export KITTI-360 py123d rows to $STARVLA_DWC_WORKDIR/kitti360-py123d/records.jsonl "
                "using a py123d KITTI-360 parser in $PY123D_PYTHON.",
                "python3 -m starVLA.tools.build_manifest_from_records "
                "--dataset kitti360 --input-jsonl \"$STARVLA_DWC_WORKDIR/kitti360-py123d/records.jsonl\" "
                "--output-dir \"$STARVLA_DWC_WORKDIR/kitti360-py123d\" "
                "--split train --action-horizon 3 --action-dim 6 --limit 2 --overwrite",
                "python3 -m starVLA.tools.run_trainability_smoke --include-p2 "
                "--case kitti360_fixture --framework DriveWorldVLACompat --device auto "
                "--kitti360-manifest \"$STARVLA_DWC_WORKDIR/kitti360-py123d/manifest.jsonl\" "
                "--kitti360-root \"$STARVLA_DWC_WORKDIR/kitti360-py123d\" "
                "--output \"$STARVLA_DWC_WORKDIR/kitti360-py123d/trainability.json\"",
            )
        )
    if any(row.get("pretraining_only") for row in candidates):
        output_name = "argoverse2-vqa" if slug == "argoverse2" else "kitti360-world-features"
        pretraining_candidate = next(row for row in candidates if row.get("pretraining_only"))
        candidate_root = (
            f"${{{spec['pretraining_root_env']}}}"
            if public_safe
            else str(pretraining_candidate.get("path", ""))
        )
        commands.extend(
            (
                "python3 -m starVLA.tools.build_p2_pretraining_manifest "
                f"--dataset {slug} "
                f"--candidate-root \"{candidate_root}\" "
                f"--candidate-kind \"{pretraining_candidate.get('candidate_kind')}\" "
                f"--output-dir \"$STARVLA_DWC_WORKDIR/p2-pretraining/{output_name}\" "
                "--limit 1 --overwrite",
                "python3 -m starVLA.tools.run_trainability_smoke "
                "--include-p2-pretraining "
                f"--case {slug}_pretraining "
                "--framework DrivingPretrainingSmoke --device auto "
                f"--{slug}-pretraining-manifest "
                f"\"$STARVLA_DWC_WORKDIR/p2-pretraining/{output_name}/manifest.jsonl\" "
                f"--{slug}-pretraining-root \"$STARVLA_DWC_WORKDIR/p2-pretraining/{output_name}\" "
                f"--output \"$STARVLA_DWC_WORKDIR/p2-pretraining/{output_name}/trainability.json\"",
            )
        )
        commands.append("# Current pretraining-only candidates must not be counted as trajectory-action trainability.")
    if status.startswith("blocked"):
        commands.append("# Do not run conversion commands until the root audit reports a standard_root candidate.")
    return commands


def _blockers(slug: str, p2: Mapping[str, Any], *, candidates: Sequence[Mapping[str, Any]]) -> list[str]:
    blockers: list[str] = []
    missing = {str(value) for value in p2.get("missing_datasets", ())}
    if slug in missing:
        blockers.append(f"dwc_audit_missing_dataset:{slug}")
    summary = _candidate_summary_row(slug, p2)
    blocked_reason = str(summary.get("blocked_reason", ""))
    if blocked_reason and blocked_reason != "none":
        blockers.append(f"candidate_summary_blocked_reason:{blocked_reason}")
    if candidates and not any(row.get("status") == "standard_root" for row in candidates):
        blockers.append(f"no_standard_candidate:{slug}")
    for row in candidates:
        for issue in row.get("issues", ()):
            blockers.append(str(issue))
    return _dedupe(blockers)


def _blocking_evidence(candidates: Sequence[Mapping[str, Any]], blockers: Sequence[str]) -> list[str]:
    evidence = list(blockers)
    for row in candidates:
        kind = str(row.get("candidate_kind", "unknown"))
        scope = str(row.get("trainability_scope", "unknown"))
        path = str(row.get("path", ""))
        if kind and kind != "unknown":
            evidence.append(f"{kind}:{scope}:{path}")
    return _dedupe(evidence)


def _probe_commands(path: str, sample_entries: object) -> list[str]:
    if not path or not isinstance(sample_entries, Sequence) or isinstance(sample_entries, (str, bytes)):
        return []
    commands = []
    for entry in sample_entries:
        name = str(entry)
        if name.endswith((".tar", ".tar.gz", ".tgz")):
            commands.append(f'python3 -m starVLA.tools.probe_archive "{path}/{name}" --limit 80')
    return commands[:2]


def _p2_payload(dwc_audit: Mapping[str, Any]) -> Mapping[str, Any]:
    gates = dwc_audit.get("gates")
    if not isinstance(gates, Mapping):
        return {}
    p2 = gates.get("p2_py123d")
    return p2 if isinstance(p2, Mapping) else {}


def _cli_root_arg(slug: str) -> str:
    return "av2-root" if slug == "argoverse2" else "kitti360-root"


def _candidate_lines(candidates: object) -> str:
    if not isinstance(candidates, list) or not candidates:
        return "- none"
    lines = []
    for row in candidates:
        issues = _inline_code_list(row.get("issues", ()))
        probes = _inline_code_list(row.get("probe_commands", ()))
        lines.append(
            f"- `{row.get('status')}` `{row.get('path')}` "
            f"kind=`{row.get('candidate_kind')}` scope=`{row.get('trainability_scope')}` "
            f"issues={issues} probes={probes}"
        )
    return "\n".join(lines)


def _inline_code_list(values: object) -> str:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def _load_json(path: str | Path) -> Mapping[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"DWC audit artifact must be a JSON object: {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export P2 dataset-root remediation plan.")
    parser.add_argument("--dwc-audit", required=True)
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    parser.add_argument(
        "--public-safe",
        action="store_true",
        help="Redact concrete DWC candidate paths from JSON and Markdown outputs.",
    )
    args = parser.parse_args(argv)

    payload = build_p2_dataset_remediation_plan(_load_json(args.dwc_audit), public_safe=args.public_safe)
    write_p2_dataset_remediation_plan(payload, output_json=args.output_json, output_md=args.output_md)
    if not args.output_json and not args.output_md:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(json.dumps(payload["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
