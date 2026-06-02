"""Prepare an official NAVSIM/OpenScene directory layout from extracted data."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_navsim_openscene_layout_v1"


@dataclass(frozen=True)
class LayoutLinkSpec:
    """A symlink needed by the official NAVSIM devkit."""

    name: str
    relative_output: str
    source_candidates: tuple[str, ...]
    required: bool = True


@dataclass(frozen=True)
class NavsimOpenSceneLayoutConfig:
    """Input and output roots for preparing the OpenScene layout shim."""

    source_root: str | Path
    output_root: str | Path
    overwrite: bool = False


LINK_SPECS: tuple[LayoutLinkSpec, ...] = (
    LayoutLinkSpec("test_logs", "navsim_logs/test", ("navsim_logs/test", "test_navsim_logs/test")),
    LayoutLinkSpec("test_sensors", "sensor_blobs/test", ("sensor_blobs/test", "test_sensor_blobs/test")),
    LayoutLinkSpec("navhard_two_stage", "navhard_two_stage", ("navhard_two_stage",)),
    LayoutLinkSpec(
        "trainval_logs",
        "navsim_logs/trainval",
        ("navsim_logs/trainval", "trainval_navsim_logs/trainval"),
        required=False,
    ),
    LayoutLinkSpec(
        "trainval_sensors",
        "sensor_blobs/trainval",
        ("sensor_blobs/trainval", "trainval_sensor_blobs/trainval"),
        required=False,
    ),
    LayoutLinkSpec(
        "private_test_hard_logs",
        "navsim_logs/private_test_hard",
        ("navsim_logs/private_test_hard", "private_test_hard_navsim_log/private_test_hard"),
        required=False,
    ),
    LayoutLinkSpec(
        "private_test_hard_sensors",
        "sensor_blobs/private_test_hard",
        ("sensor_blobs/private_test_hard", "private_test_hard_navsim_sensor/private_test_hard"),
        required=False,
    ),
    LayoutLinkSpec(
        "private_test_hard_two_stage",
        "private_test_hard_two_stage",
        ("private_test_hard_two_stage",),
        required=False,
    ),
    LayoutLinkSpec("warmup_two_stage", "warmup_two_stage", ("warmup_two_stage",), required=False),
)


def prepare_navsim_openscene_layout(config: NavsimOpenSceneLayoutConfig) -> dict[str, Any]:
    """Create a symlink layout accepted by the official NAVSIM devkit."""

    source_root = Path(config.source_root)
    output_root = Path(config.output_root)
    links: list[dict[str, object]] = []
    issues: list[str] = []

    if not source_root.exists():
        issues.append(f"missing_source_root:{source_root}")

    for spec in LINK_SPECS:
        source = _resolve_source(source_root, spec)
        destination = output_root / spec.relative_output
        link_report = _link_report(spec, source, destination)
        if source is None:
            if spec.required:
                issues.append(f"missing_required_source:{spec.name}")
            links.append(link_report)
            continue
        link_issue = _ensure_symlink(source, destination, overwrite=config.overwrite)
        if link_issue is not None:
            issues.append(link_issue)
            link_report = {**link_report, "status": "blocked", "issue": link_issue}
        else:
            link_report = {**link_report, "status": "ready"}
        links.append(link_report)

    return {
        "format": FORMAT_VERSION,
        "status": "ready" if not issues else "blocked",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "issues": issues,
        "links": links,
        "environment": {
            "OPENSCENE_DATA_ROOT": str(output_root),
        },
        "notes": [
            "This tool creates symlinks only; it does not copy dataset files.",
            "Use the output root as OPENSCENE_DATA_ROOT for official NAVSIM scripts.",
        ],
    }


def _resolve_source(source_root: Path, spec: LayoutLinkSpec) -> Path | None:
    for relative_path in spec.source_candidates:
        candidate = source_root / relative_path
        if candidate.exists():
            return candidate
    return None


def _link_report(spec: LayoutLinkSpec, source: Path | None, destination: Path) -> dict[str, object]:
    return {
        "name": spec.name,
        "required": spec.required,
        "source": str(source) if source is not None else None,
        "destination": str(destination),
        "status": "missing_source" if source is None else "pending",
    }


def _ensure_symlink(source: Path, destination: Path, *, overwrite: bool) -> str | None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() == source.resolve():
            return None
        if overwrite:
            destination.unlink()
        else:
            return f"output_symlink_points_elsewhere:{destination}"
    elif destination.exists():
        return f"output_path_exists_not_symlink:{destination}"
    destination.symlink_to(source, target_is_directory=source.is_dir())
    return None


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create an official NAVSIM/OpenScene symlink layout.")
    parser.add_argument("--source-root", required=True, help="Extracted NAVSIM/OpenScene source root.")
    parser.add_argument("--output-root", required=True, help="Output root for the official layout shim.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing symlinks that point elsewhere.")
    parser.add_argument("--output", help="Optional JSON report path.")
    args = parser.parse_args(argv)

    report = prepare_navsim_openscene_layout(
        NavsimOpenSceneLayoutConfig(
            source_root=args.source_root,
            output_root=args.output_root,
            overwrite=args.overwrite,
        )
    )
    if args.output:
        _write_json(args.output, report)
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
