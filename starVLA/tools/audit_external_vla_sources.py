"""Audit local third-party VLA/WMA source checkouts."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from starVLA.external_vla_sources import (
    OPEN_SOURCE_VLA_SOURCES,
    PENDING_VLA_SOURCES,
    ExternalVLASource,
    markdown_table,
)


def build_external_vla_source_audit(
    *,
    repo_root: str | Path = ".",
    require_clones: bool = False,
    check_remote: bool = False,
    require_fresh: bool = False,
    remote_timeout: float = 8.0,
    sources: Sequence[ExternalVLASource] = OPEN_SOURCE_VLA_SOURCES,
    pending_sources: Sequence[ExternalVLASource] = PENDING_VLA_SOURCES,
) -> dict[str, Any]:
    """Return a deterministic audit of public and pending upstream sources."""

    root = Path(repo_root)
    effective_check_remote = check_remote or require_fresh
    rows = [
        _source_row(
            source,
            repo_root=root,
            require_clone=require_clones,
            check_remote=effective_check_remote,
            remote_timeout=remote_timeout,
        )
        for source in sources
    ]
    pending_rows = [_pending_row(source) for source in pending_sources]
    missing = [row["clone_path"] for row in rows if row["clone_required"] and not row["clone_present"]]
    not_fresh = [
        row["clone_path"]
        for row in rows
        if row["clone_present"]
        and (
            row["remote_status"] in {"stale", "unknown"}
            or (require_fresh and row["remote_status"] != "up_to_date")
        )
    ]
    return {
        "format": "starvla_external_vla_source_audit_v1",
        "status": "fail" if missing or (require_fresh and not_fresh) else "pass",
        "summary": {
            "open_source_sources": len(rows),
            "pending_sources": len(pending_rows),
            "registered_frameworks": sum(1 for row in rows if row["framework_name"]),
            "clones_present": sum(1 for row in rows if row["clone_present"]),
            "clones_missing": len(missing),
            "pending_public_code": len(pending_rows),
            "remote_checked": sum(1 for row in rows if row["remote_status"] != "not_checked"),
            "remote_up_to_date": sum(1 for row in rows if row["remote_status"] == "up_to_date"),
            "remote_stale": sum(1 for row in rows if row["remote_status"] == "stale"),
            "remote_unknown": sum(1 for row in rows if row["remote_status"] == "unknown"),
            "remote_not_fresh": len(not_fresh),
            "freshness_required": require_fresh,
        },
        "source_rows": rows,
        "pending_rows": pending_rows,
        "claim_boundary": (
            "A cloned upstream repository is source evidence only. StarVLA compatibility means the method "
            "has a canonical-manifest smoke framework; faithful SOTA reproduction still requires upstream "
            "recipe conversion plus official benchmark artifacts. Remote freshness checks are advisory unless "
            "--require-fresh is enabled; remote_unknown is not proof that a clone is current."
        ),
    }


def render_markdown_audit(audit: Mapping[str, Any]) -> str:
    lines = [
        "# External Autonomous-Driving VLA/WMA Source Audit",
        "",
        f"- Status: `{audit['status']}`",
        f"- Open-source sources: {audit['summary']['open_source_sources']}",
        f"- Pending sources: {audit['summary']['pending_sources']}",
        f"- Registered StarVLA frameworks: {audit['summary']['registered_frameworks']}",
        f"- Clones present: {audit['summary']['clones_present']}",
        f"- Clones missing: {audit['summary']['clones_missing']}",
        f"- Remote checked: {audit['summary'].get('remote_checked', 0)}",
        f"- Remote up-to-date: {audit['summary'].get('remote_up_to_date', 0)}",
        f"- Remote stale: {audit['summary'].get('remote_stale', 0)}",
        f"- Remote unknown: {audit['summary'].get('remote_unknown', 0)}",
        f"- Remote not fresh: {audit['summary'].get('remote_not_fresh', 0)}",
        "",
        "## Source Mapping",
        "",
        markdown_table(),
        "",
        "## Local Clone Audit",
        "",
        "| Source | Clone Path | Present | HEAD | Remote | License Files | Framework |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in audit.get("source_rows", ()):
        head = row["head_revision"]
        if row.get("upstream_revision"):
            head = f"{head}<br>upstream:{row['upstream_revision'][:12]}"
        if row.get("mirror_mode"):
            head = f"{head}<br>mirror:{row['mirror_mode']}"
        remote = row.get("remote_status", "not_checked")
        if row.get("remote_head_revision"):
            remote = f"{remote}<br>{row['remote_head_revision'][:12]}"
        if row.get("remote_branch"):
            remote = f"{remote}<br>{row['remote_branch']}"
        lines.append(
            "| "
            f"{row['name']} | "
            f"`{row['clone_path']}` | "
            f"`{row['clone_present']}` | "
            f"{head} | "
            f"{remote} | "
            f"{'<br>'.join(row['license_files']) or 'none'} | "
            f"`{row['framework_name'] or 'not_registered'}` |"
        )
    lines.extend(
        (
            "",
            "## Pending Public Code",
            "",
            "| Source | Organization | Status | Upstream |",
            "| --- | --- | --- | --- |",
        )
    )
    for row in audit.get("pending_rows", ()):
        lines.append(
            "| "
            f"{row['name']} | "
            f"{row['organization']} | "
            f"`{row['source_status']}` | "
            f"{row['upstream_url']} |"
        )
    lines.extend(("", "## Claim Boundary", "", str(audit["claim_boundary"])))
    return "\n".join(lines)


def write_external_vla_source_audit(
    audit: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_audit(audit) + "\n", encoding="utf-8")


def _source_row(
    source: ExternalVLASource,
    *,
    repo_root: Path,
    require_clone: bool,
    check_remote: bool,
    remote_timeout: float,
) -> dict[str, Any]:
    clone_path = source.clone_path or ""
    local_path = repo_root / clone_path if clone_path else None
    clone_present = bool(local_path and (local_path / ".git").exists())
    head_revision = _git_head(local_path) if clone_present and local_path is not None else "not_cloned"
    full_head_revision = _git_head_full(local_path) if clone_present and local_path is not None else ""
    upstream_revision = _git_config(local_path, "starvla.upstreamRevision") if clone_present else ""
    mirror_mode = _git_config(local_path, "starvla.mirrorMode") if clone_present else ""
    license_files = _license_files(local_path) if clone_present and local_path is not None else []
    remote = (
        _remote_head_status(
            local_path,
            local_revision=full_head_revision,
            upstream_revision=upstream_revision,
            timeout=remote_timeout,
        )
        if clone_present and check_remote and local_path is not None
        else {"remote_status": "not_checked", "remote_head_revision": "", "remote_branch": ""}
    )
    return {
        **asdict(source),
        "clone_required": require_clone,
        "clone_present": clone_present,
        "head_revision": head_revision,
        "full_head_revision": full_head_revision,
        "upstream_revision": upstream_revision,
        "mirror_mode": mirror_mode,
        **remote,
        "license_files": license_files,
    }


def _pending_row(source: ExternalVLASource) -> dict[str, Any]:
    return asdict(source)


def _git_head(path: Path | None) -> str:
    if path is None:
        return "not_cloned"
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short=12", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _git_head_full(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()


def _git_config(path: Path | None, key: str) -> str:
    if path is None:
        return ""
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "config", "--get", key],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return ""
    return result.stdout.strip()


def _remote_head_status(
    path: Path | None,
    *,
    local_revision: str,
    upstream_revision: str,
    timeout: float,
) -> dict[str, str]:
    if path is None:
        return {"remote_status": "unknown", "remote_head_revision": "", "remote_branch": ""}
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "ls-remote", "--symref", "origin", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"remote_status": "unknown", "remote_head_revision": "", "remote_branch": ""}
    if result.returncode != 0:
        return {"remote_status": "unknown", "remote_head_revision": "", "remote_branch": ""}
    remote_branch, remote_revision = _parse_ls_remote_head(result.stdout)
    if not remote_revision:
        return {"remote_status": "unknown", "remote_head_revision": "", "remote_branch": remote_branch}
    accepted_revisions = {value for value in (local_revision, upstream_revision) if value}
    status = "up_to_date" if remote_revision in accepted_revisions else "stale"
    return {
        "remote_status": status,
        "remote_head_revision": remote_revision,
        "remote_branch": remote_branch,
    }


def _parse_ls_remote_head(output: str) -> tuple[str, str]:
    branch = ""
    revision = ""
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("ref: ") and "\tHEAD" in line:
            branch = line.split(None, 2)[1]
        elif line.endswith("\tHEAD"):
            revision = line.split("\t", 1)[0]
    return branch, revision


def _license_files(path: Path) -> list[str]:
    return sorted(
        item.name
        for item in path.iterdir()
        if item.is_file() and item.name.lower().startswith("license")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit local third-party autonomous-driving VLA sources.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--require-clones", action="store_true")
    parser.add_argument("--check-remote", action="store_true")
    parser.add_argument("--require-fresh", action="store_true")
    parser.add_argument("--remote-timeout", type=float, default=8.0)
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    audit = build_external_vla_source_audit(
        repo_root=args.repo_root,
        require_clones=args.require_clones,
        check_remote=args.check_remote,
        require_fresh=args.require_fresh,
        remote_timeout=args.remote_timeout,
    )
    write_external_vla_source_audit(audit, output_json=args.output_json, output_md=args.output_md)
    if not args.output_json and not args.output_md:
        print(json.dumps(audit, indent=2, sort_keys=True))
    else:
        print(json.dumps(audit["summary"], sort_keys=True))
    return 0 if audit["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
