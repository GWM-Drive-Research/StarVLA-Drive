"""Export the latest autonomous-driving VLA/WMA source discovery audit."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from starVLA.external_vla_sources import OPEN_SOURCE_VLA_SOURCES, PENDING_VLA_SOURCES, ExternalVLASource
from starVLA.latest_public_source_gate_plan import LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS
from starVLA.latest_source_discovery_plan import (
    DISCOVERY_METHODS,
    LAST_REVIEWED_ON,
    SOURCE_DISCOVERY_BUCKETS,
    SourceDiscoveryBucket,
    bucket_pending_names,
    bucket_source_names,
)

FORMAT_VERSION = "starvla_latest_autodrive_vla_source_discovery_v1"
DEFAULT_LATEST_SOURCE_DISCOVERY_JSON_PATH = "docs/latest_autodrive_vla_source_discovery.json"
DEFAULT_LATEST_SOURCE_DISCOVERY_MD_PATH = "docs/latest_autodrive_vla_source_discovery.md"


def build_latest_source_discovery() -> dict[str, Any]:
    """Return a source discovery audit grouped by company/university bucket."""

    open_by_name = {source.name: source for source in OPEN_SOURCE_VLA_SOURCES}
    pending_by_name = {source.name: source for source in PENDING_VLA_SOURCES}
    bucket_rows = [
        _bucket_row(bucket, open_by_name=open_by_name, pending_by_name=pending_by_name)
        for bucket in SOURCE_DISCOVERY_BUCKETS
    ]
    tracked_source_names = set(bucket_source_names())
    tracked_pending_names = set(bucket_pending_names())
    unmapped_open_sources = sorted(set(open_by_name) - tracked_source_names)
    unmapped_pending_sources = sorted(set(pending_by_name) - tracked_pending_names)
    missing_expected_sources = sorted(
        (tracked_source_names - set(open_by_name)) | (tracked_pending_names - set(pending_by_name))
    )
    status = "pass" if not missing_expected_sources and not unmapped_pending_sources else "needs_attention"
    return {
        "format": FORMAT_VERSION,
        "status": status,
        "last_reviewed_on": LAST_REVIEWED_ON,
        "discovery_methods": list(DISCOVERY_METHODS),
        "counts": {
            "open_source_sources": len(OPEN_SOURCE_VLA_SOURCES),
            "pending_no_public_code_sources": len(PENDING_VLA_SOURCES),
            "starvla_mapped_frameworks": sum(1 for source in OPEN_SOURCE_VLA_SOURCES if source.framework_name),
            "source_buckets": len(SOURCE_DISCOVERY_BUCKETS),
            "dwc_real_data_pending_frameworks": len(LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS),
        },
        "buckets": bucket_rows,
        "unmapped_open_sources": unmapped_open_sources,
        "unmapped_pending_sources": unmapped_pending_sources,
        "missing_expected_sources": missing_expected_sources,
        "dwc_real_data_pending_frameworks": list(LATEST_PUBLIC_SOURCE_PENDING_FRAMEWORKS),
        "claim_boundary": (
            "Discovery means a public source was found and cloned or mirrored when possible. It does not "
            "mean faithful SOTA reproduction, official benchmark comparability, or DWC real-data trainability."
        ),
    }


def render_latest_source_discovery_json() -> str:
    return json.dumps(build_latest_source_discovery(), indent=2, sort_keys=True)


def render_latest_source_discovery_markdown() -> str:
    payload = build_latest_source_discovery()
    counts = payload["counts"]
    methods = "\n".join(f"- {method}" for method in payload["discovery_methods"])
    bucket_rows = "\n".join(_bucket_markdown_row(row) for row in payload["buckets"])
    pending_frameworks = "\n".join(f"- `{name}`" for name in payload["dwc_real_data_pending_frameworks"])
    if not pending_frameworks:
        pending_frameworks = "- none"
    return "\n\n".join(
        (
            "# Latest Autonomous-Driving VLA/WMA Source Discovery",
            f"Last reviewed: `{payload['last_reviewed_on']}`",
            f"Status: `{payload['status']}`",
            "## Counts\n\n"
            f"- Open-source sources: `{counts['open_source_sources']}`\n"
            f"- Pending no-public-code sources: `{counts['pending_no_public_code_sources']}`\n"
            f"- StarVLA mapped frameworks: `{counts['starvla_mapped_frameworks']}`\n"
            f"- Source buckets: `{counts['source_buckets']}`\n"
            f"- DWC real-data pending frameworks: `{counts['dwc_real_data_pending_frameworks']}`",
            "## Discovery Methods\n\n" + methods,
            "## Company And University Buckets\n\n"
            + "\n".join(
                (
                    "| Bucket | Public Sources | Pending Sources | Frameworks | Notes |",
                    "| --- | --- | --- | --- | --- |",
                    bucket_rows,
                )
            ),
            "## DWC Real-Data Rows Still Required\n\n" + pending_frameworks,
            "## Claim Boundary\n\n" + str(payload["claim_boundary"]),
        )
    )


def write_latest_source_discovery(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_latest_source_discovery_markdown() + "\n", encoding="utf-8")


def _bucket_row(
    bucket: SourceDiscoveryBucket,
    *,
    open_by_name: Mapping[str, ExternalVLASource],
    pending_by_name: Mapping[str, ExternalVLASource],
) -> dict[str, Any]:
    open_sources = [open_by_name[name] for name in bucket.source_names if name in open_by_name]
    pending_sources = [pending_by_name[name] for name in bucket.pending_names if name in pending_by_name]
    missing = [
        name for name in (*bucket.source_names, *bucket.pending_names)
        if name not in open_by_name and name not in pending_by_name
    ]
    return {
        **asdict(bucket),
        "open_source_rows": [asdict(source) for source in open_sources],
        "pending_rows": [asdict(source) for source in pending_sources],
        "framework_names": [source.framework_name for source in open_sources if source.framework_name],
        "source_only_names": [source.name for source in open_sources if not source.framework_name],
        "missing_expected_sources": missing,
    }


def _bucket_markdown_row(row: Mapping[str, Any]) -> str:
    public_sources = "<br>".join(str(source["name"]) for source in row["open_source_rows"]) or "none"
    pending_sources = "<br>".join(str(source["name"]) for source in row["pending_rows"]) or "none"
    frameworks = "<br>".join(f"`{name}`" for name in row["framework_names"]) or "none"
    return (
        "| "
        f"{row['label']} | "
        f"{public_sources} | "
        f"{pending_sources} | "
        f"{frameworks} | "
        f"{row['notes']} |"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export latest autonomous-driving VLA/WMA source discovery.")
    parser.add_argument("--output-json", default=DEFAULT_LATEST_SOURCE_DISCOVERY_JSON_PATH)
    parser.add_argument("--output-md", default=DEFAULT_LATEST_SOURCE_DISCOVERY_MD_PATH)
    args = parser.parse_args(argv)

    report = build_latest_source_discovery()
    write_latest_source_discovery(report, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps({"status": report["status"], **report["counts"]}, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
